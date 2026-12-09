"""Use cases 01-02 pipeline: upload -> safety -> classify -> extract -> rules -> operator -> certificate."""
from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from datetime import date
from pathlib import Path

from . import certificate, config, extract, intake, integrity, llm, registry, rules

ALLOWED = {".pdf", ".jpg", ".jpeg", ".png"}
MAX_BYTES = 15 * 1024 * 1024
STAGING = config.UPLOADS_DIR / "staging"


def policy() -> dict:
    return rules.load_policy(config.POLICIES_DIR / "motor-certificate-v1.json")


def case_dirs() -> dict[str, Path]:
    out = {}
    if config.PRELOAD_SAMPLES:
        out = {p.name.split("-", 1)[1]: p for p in sorted(config.SAMPLES_DIR.glob("case-*")) if p.is_dir()}
    if config.UPLOADS_DIR.exists():
        out.update({p.name.split("-", 1)[1]: p for p in sorted(config.UPLOADS_DIR.glob("app-*")) if p.is_dir()})
    return out


def versions(pol: dict) -> dict:
    info = llm.provider_info()
    return {"analyzer": config.ANALYZER_VERSION, "policy": pol["version"],
            "model": f"{info['provider']}:{info['model']}"}


def _read(path: Path, slot: str) -> dict:
    safety = intake.safety_check(path)
    doc = intake.load(path) if not any("not a real" in s or "not accepted" in s for s in safety) else \
        intake.Document(name=path.name, path=path, sha256="", size=path.stat().st_size,
                        processing_errors=["not opened: failed the upload safety check"])
    try:
        ext = extract.extract(doc)
    except llm.LLMError as e:
        doc.processing_errors.append(f"model call failed: {e}")
        ext = {"doc_type": doc.doc_type, "trust": doc.trust, "fields": {}, "mrz": None, "calls": []}
    integ = integrity.analyse(doc) if doc.pages else {}
    return {"slot": slot, "doc": doc, "extraction": ext, "integrity": integ, "safety": safety}


def _doc_payload(d: dict) -> dict:
    doc = d["doc"]
    return {"slot": d["slot"], "name": doc.name, "doc_type": doc.doc_type, "trust": doc.trust,
            "has_text_layer": doc.has_text_layer, "sha256": doc.sha256, "pages": len(doc.pages),
            "errors": doc.processing_errors, "safety": d["safety"], "fields": d["extraction"].get("fields", {}),
            "mrz": d["extraction"].get("mrz"), "cached": d["extraction"].get("cached", False),
            "integrity": {k: v for k, v in d["integrity"].items() if k not in ("amount_fonts",)}}


def process_case(case_id: str, actor: str = "system") -> dict:
    t0 = time.monotonic()
    folder = case_dirs()[case_id]
    application = json.loads((folder / "application.json").read_text(encoding="utf-8"))
    pol = policy()
    ver = versions(pol)

    docs = [_read(folder / name, slot) for slot, name in application["documents"].items()]
    p = pol["parameters"]
    seen = {d["doc"].name: registry.seen_elsewhere(case_id, application["submitted_at"], d["doc"],
                                                   p["phash_max_distance"]) for d in docs if d["doc"].pages}
    result = rules.evaluate(pol, application, docs, seen)

    registry.save_documents(case_id, application["submitted_at"], [d["doc"] for d in docs if d["doc"].pages])
    stats = registry.upsert_findings(case_id, result["findings"], policy=pol, versions=ver)
    calls = [c for d in docs for c in d["extraction"].get("calls", [])]
    payload = {
        "application": application,
        "documents": [_doc_payload(d) for d in docs],
        "checks": result["checks"],
        "decision": result["decision"],
        "llm_calls": calls,
        "versions": ver,
        "duration_ms": int((time.monotonic() - t0) * 1000),
        "registry_update": stats,
    }
    registry.save_case(case_id, "motor-certificate", application["title"], result["decision"]["outcome"],
                       payload, ver)
    registry.drop_certificate(case_id)   # a re-run invalidates an earlier certificate
    with registry.db() as con:
        registry.audit(con, case_id, actor, "application:processed", {
            "outcome": result["decision"]["outcome"], "findings": len(result["findings"]), **stats,
            "llm_calls": len(calls), "versions": ver})
    if result["decision"]["outcome"] == "ACCEPTED":
        payload["certificate"] = certificate.issue(case_id, "system", "straight-through: every check passed",
                                                   mode="automatic")
    return payload


# ---------------------------------------------------------------- uploads (new application from the UI)
def save_upload(filename: str, data: bytes) -> dict:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._") or "upload"
    if Path(name).suffix.lower() not in ALLOWED:
        raise ValueError("only PDF, JPG and PNG files are accepted")
    if not data:
        raise ValueError("empty file")
    if len(data) > MAX_BYTES:
        raise ValueError("file is larger than 15 MB")
    STAGING.mkdir(parents=True, exist_ok=True)
    token = f"{uuid.uuid4().hex[:10]}_{name}"
    (STAGING / token).write_bytes(data)
    return {"token": token, "name": name, "size": len(data)}


EXAMPLES = {
    "A": "Everything matches",
    "B": "A typo in the plate number",
    "C": "The wrong document",
}


def examples() -> list[dict]:
    out = []
    for cid, label in EXAMPLES.items():
        f = config.SAMPLES_DIR / f"case-{cid}" / "application.json"
        if f.exists():
            out.append({"id": cid, "label": label, "name": json.loads(f.read_text(encoding="utf-8"))["form"]["policyholder_name"]})
    return out


def stage_example(cid: str) -> dict:
    """One-click example: stage the sample documents as if the applicant had uploaded them, and return what the
    applicant 'typed' in the form (for B that includes the plate typo)."""
    if cid not in EXAMPLES:
        raise KeyError(cid)
    folder = config.SAMPLES_DIR / f"case-{cid}"
    app = json.loads((folder / "application.json").read_text(encoding="utf-8"))
    files, names = {}, {}
    for slot, fname in app["documents"].items():
        r = save_upload(fname, (folder / fname).read_bytes())
        files[slot], names[slot] = r["token"], r["name"]
    return {"files": files, "names": names, "form": app["form"], "policy_start": app["policy_start"]}


def _staged(token: str) -> Path:
    path = (STAGING / token).resolve()
    if path.parent != STAGING.resolve() or not path.is_file():
        raise FileNotFoundError(token)
    return path


def prefill(files: dict[str, str]) -> dict:
    """UC1: read the uploaded documents and fill the form for the applicant to confirm."""
    pol = policy()
    docs = {slot: _read(_staged(tok), slot) for slot, tok in files.items() if tok}
    f = {slot: d["extraction"].get("fields", {}) for slot, d in docs.items() if d["doc"].doc_type == slot}

    def pick(slot, field):
        e = f.get(slot, {}).get(field)
        return {"value": e.get("value"), "status": e.get("status"), "source": slot} if e else None

    idc, lic = pick("id_card", "surname") and "id_card", pick("driving_licence", "surname") and "driving_licence"
    who = idc or lic
    name = None
    if who:
        g, s = pick(who, "given_names"), pick(who, "surname")
        if g and s and g["value"] and s["value"]:
            worst = s["status"] if s["status"] not in extract.RELIABLE else g["status"]
            name = {"value": f"{g['value']} {s['value']}", "status": worst, "source": who}
    form = {
        "policyholder_name": name,
        "personal_number": pick("id_card", "personal_number"),
        "date_of_birth": pick(who, "date_of_birth") if who else None,
        "plate_number": pick("vehicle_registration", "plate_number"),
        "registration_number": pick("vehicle_registration", "certificate_number"),
        "licence_number": pick("driving_licence", "licence_number"),
    }
    return {"form": form,
            "documents": [{**_doc_payload(d), "requested": pol["requested_documents"].get(slot),
                           "recognised": pol["requested_documents"].get(d["doc"].doc_type)}
                          for slot, d in docs.items()]}


def create_application(files: dict[str, str], form: dict, policy_start: str, actor: str) -> dict:
    existing = [int(k[1:]) for k in case_dirs() if re.fullmatch(r"U\d+", k)]
    cid = f"U{max(existing, default=0) + 1}"
    folder = config.UPLOADS_DIR / f"app-{cid}"
    folder.mkdir(parents=True)
    documents = {}
    for slot, tok in files.items():
        if tok:
            src = _staged(tok)
            dst = folder / f"{slot}{src.suffix.lower()}"
            shutil.copy(src, dst)
            documents[slot] = dst.name
    date.fromisoformat(policy_start)
    app = {"case_id": cid, "title": f"Uploaded application {cid}", "submitted_at": date.today().isoformat(),
           "policy_start": policy_start, "story": "Uploaded in the demo by " + actor,
           "form": {k: (form.get(k) or "").strip() for k in
                    ("policyholder_name", "personal_number", "date_of_birth", "plate_number",
                     "registration_number", "licence_number")},
           "documents": documents}
    (folder / "application.json").write_text(json.dumps(app, indent=2, ensure_ascii=False), encoding="utf-8")
    return process_case(cid, actor)
