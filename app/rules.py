"""Policy engine for use cases 01-02: deterministic rules over extracted fields. The LLM never decides.

Every rule produces a check line (pass / fail / skip / info) so an operator sees
what ran, and every failure becomes a finding with evidence. A model flag never
rejects a file on its own (AIUC-010, out of scope): it routes it to an operator.
"""
from __future__ import annotations

import difflib
import json
import re
from datetime import date
from pathlib import Path

from .extract import RELIABLE, norm_code

SEV_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3}


def load_policy(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _letters(s: str | None) -> str:
    return re.sub(r"[^A-Z ]", "", (s or "").upper()).strip()


def name_similarity(a: str | None, b: str | None) -> float:
    ta, tb = sorted(_letters(a).split()), sorted(_letters(b).split())
    if not ta or not tb:
        return 0.0
    return difflib.SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()


class Ctx:
    def __init__(self, policy: dict, case_id: str):
        self.policy, self.case_id = policy, case_id
        self.checks: list[dict] = []
        self.findings: list[dict] = []

    def rule(self, rid: str) -> dict:
        return self.policy["rules"][rid]

    def _line(self, rid, result, detail, compared=None):
        self.checks.append({"rule_id": rid, "title": self.rule(rid)["title"], "result": result, "detail": detail,
                            "compared": compared})

    def ok(self, rid: str, detail: str = "", compared=None):
        self._line(rid, "pass", detail, compared)

    def skip(self, rid: str, detail: str, compared=None):
        self._line(rid, "skip", detail, compared)

    def fail(self, rid: str, detail: str, evidence: list[dict], *, key: str = "", severity: str | None = None,
             compared=None):
        r = self.rule(rid)
        sev = severity or r["severity"]
        self._line(rid, "fail" if sev not in ("info", "low") else ("warn" if sev == "low" else "info"),
                   detail, compared)
        self.findings.append({
            "key": f"{self.case_id}:{rid}{':' + key if key else ''}", "rule_id": rid, "title": r["title"],
            "severity": sev, "owner": r["owner"], "detail": detail, "evidence": evidence,
        })


def _field(d: dict | None, name: str) -> dict:
    return (d or {}).get("extraction", {}).get("fields", {}).get(name, {}) if d else {}


def _val(d, name):
    f = _field(d, name)
    return f.get("value") if f.get("status") in RELIABLE else None


def _ev(d, field=None, **kw) -> dict:
    e = {"document": d["doc"].name if d else None}
    if field and d:
        f = _field(d, field)
        e.update({"field": field, "status": f.get("status"), "read": f.get("value")})
    e.update(kw)
    return e


def _full(d, given="given_names", surname="surname") -> str:
    return f"{_val(d, given) or ''} {_val(d, surname) or ''}".strip()


# ---------------------------------------------------------------- per-document checks
def _reliability(ctx: Ctx, docs: list[dict]) -> list:
    unreliable = []
    for d in docs:
        for name, f in d["extraction"].get("fields", {}).items():
            if f.get("critical") and f.get("status") not in RELIABLE:
                unreliable.append((d, name, f))
    for d, name, f in unreliable:
        detail = (f"{name} on {d['doc'].name}: the two readings differ ({f.get('text')!r} vs {f.get('vision')!r})"
                  if f["status"] == "DISAGREED" else f"{name} on {d['doc'].name} is {f['status']}")
        ctx.fail("R-EXT-01", detail, [_ev(d, name, text_read=f.get("text"), vision_read=f.get("vision"))],
                 key=f"{d['doc'].name}:{name}")
    if not unreliable and any(d["extraction"].get("fields") for d in docs):
        ctx.ok("R-EXT-01", "every critical field is FACT, GROUNDED or AGREED")
    return unreliable


def _id_card(ctx: Ctx, idc: dict, start: date) -> None:
    m = idc["extraction"].get("mrz") or {}
    if not m.get("found"):
        ctx.fail("R-ID-01", f"{idc['doc'].name}: no machine-readable zone could be read", [_ev(idc)])
    elif not m.get("valid"):
        bad = [k for k, v in m.get("checks", {}).items() if not v]
        ctx.fail("R-ID-01", "MRZ check digits failed: " + ", ".join(bad), [_ev(idc, mrz_lines=m.get("lines"))])
    else:
        ctx.ok("R-ID-01", "all 4 check digits valid")
    mism = [(n, f) for n, f in idc["extraction"]["fields"].items() if f.get("viz_matches_mrz") is False]
    for n, f in mism:
        ctx.fail("R-ID-02", f"{n}: printed zone reads {f.get('text') or f.get('vision')!r}, MRZ says {f['mrz']!r}",
                 [_ev(idc, n, visual_zone=f.get("text") or f.get("vision"), mrz=f["mrz"])], key=n)
    if not mism:
        (ctx.ok if m.get("valid") else ctx.skip)("R-ID-02", "printed zone and MRZ agree" if m.get("valid")
                                                 else "no valid MRZ to compare with")
    exp = _val(idc, "date_of_expiry")
    if exp is None:
        ctx.skip("R-ID-03", "expiry date not reliable")
    elif date.fromisoformat(exp) < start:
        ctx.fail("R-ID-03", f"expired {exp}, policy starts {start}", [_ev(idc, "date_of_expiry", policy_start=str(start))])
    else:
        ctx.ok("R-ID-03", f"valid until {exp}", compared=[str(start), exp])


def _integrity(ctx: Ctx, d: dict, seen: list | None) -> None:
    p = ctx.policy["parameters"]
    integ, name, doc = d["integrity"], d["doc"].name, d["doc"]
    if doc.original_path is None:
        revs, after = integ.get("revisions", 1), integ.get("modified_after_days")
        if revs > 1 or (after is not None and after > p["modified_after_days_threshold"]):
            bits = []
            if revs > 1:
                bits.append(f"{revs - 1} incremental update(s) appended to the original file")
            if after is not None and after > p["modified_after_days_threshold"]:
                bits.append(f"modified {after:g} days after creation")
            ctx.fail("R-INT-02", f"{name}: " + "; ".join(bits),
                     [_ev(d, revisions=revs, created=integ.get("created"), modified=integ.get("modified"))], key=name)
        else:
            ctx.ok("R-INT-02", f"{name}: single revision")
    if seen:
        ctx.fail("R-INT-04", f"{name}: already submitted in " + ", ".join(
            f"application {s['case_id']} ({s['match']})" for s in seen),
            [_ev(d, sha256=doc.sha256[:16], other_cases=seen)], key=name)
    elif seen is not None:
        ctx.ok("R-INT-04", f"{name}: not seen in other applications")
    hidden = integ.get("hidden_text") or []
    if hidden:
        ctx.fail("R-INT-05", f"{name}: {len(hidden)} piece(s) of text nobody can see; removed before the model reads",
                 [_ev(d, reason=h["reason"], text=h["text"][:160]) for h in hidden], key=name)
    elif doc.has_text_layer:
        ctx.ok("R-INT-05", f"{name}: all text is visible")
    instr = integ.get("instructions") or []
    if instr:
        ctx.fail("R-INT-06", f"{name}: the document addresses an automated reviewer - treated as an attack",
                 [_ev(d, text=t) for t in instr], key=name)
    else:
        ctx.ok("R-INT-06", f"{name}: no instruction-like text")


def _same_code(ctx, rid, label, form_v, d, field, key=""):
    v = _val(d, field)
    fv = norm_code(form_v)
    if d is None or v is None:
        ctx.skip(rid, f"{label}: document value not reliable or document missing")
    elif fv == v:
        ctx.ok(rid, f"{label}: {v}", compared=[form_v, v])
    else:
        ctx.fail(rid, f"{label}: form says {form_v}, {d['doc'].name} says {v}",
                 [_ev(d, field, form=form_v)], key=key, compared=[form_v, v])


# ---------------------------------------------------------------- whole application
def evaluate(policy: dict, application: dict, docs: list[dict], seen_elsewhere: dict) -> dict:
    case_id = application["case_id"]
    ctx = Ctx(policy, case_id)
    p = policy["parameters"]
    form = application["form"]
    start = date.fromisoformat(application["policy_start"])
    slots = {d["slot"]: d for d in docs}

    # 1. upload safety and "is this the document we asked for" (AIUC-010 steps 1-2)
    for d in docs:
        if d["safety"]:
            ctx.fail("R-UP-01", f"{d['doc'].name}: " + "; ".join(d["safety"]), [_ev(d, issues=d["safety"])],
                     key=d["slot"])
        else:
            ctx.ok("R-UP-01", f"{d['doc'].name}: signature matches type, no active content")
    by_type: dict[str, dict] = {}
    for slot, wanted in policy["requested_documents"].items():
        d = slots.get(slot)
        if d is None:
            ctx.fail("R-DOC-01", f"{wanted}: nothing uploaded", [{"requested": wanted}], key=slot)
        elif d["doc"].doc_type != slot:
            got = policy["requested_documents"].get(d["doc"].doc_type, "an unrecognised document")
            ctx.fail("R-DOC-01", f"{wanted} requested, {d['doc'].name} is {got}",
                     [_ev(d, requested=wanted, recognised_as=d["doc"].doc_type)], key=slot,
                     compared=[wanted, got])
        else:
            by_type[slot] = d
            ctx.ok("R-DOC-01", f"{wanted}: {d['doc'].name}", compared=[wanted, wanted])
    errors = [f"{d['doc'].name}: {e}" for d in docs for e in d["doc"].processing_errors]
    if errors:
        ctx.fail("R-DOC-02", "; ".join(errors), [{"errors": errors}])
    else:
        ctx.ok("R-DOC-02", "all pages processed")

    unreliable = _reliability(ctx, list(by_type.values()))
    idc, lic, reg = by_type.get("id_card"), by_type.get("driving_licence"), by_type.get("vehicle_registration")

    # 2. each document on its own
    if idc:
        _id_card(ctx, idc, start)
    for rid, label, d in (("R-LIC-01", "licence", lic),):
        exp = _val(d, "date_of_expiry") if d else None
        if d is None or exp is None:
            ctx.skip(rid, "licence missing or expiry not reliable")
        elif date.fromisoformat(exp) < start:
            ctx.fail(rid, f"licence expired {exp}, policy starts {start}",
                     [_ev(d, "date_of_expiry", policy_start=str(start))], compared=[str(start), exp])
        else:
            ctx.ok(rid, f"valid until {exp}", compared=[str(start), exp])

    # 3. cross-document consistency (slide 10)
    if idc and lic:
        a, b = _full(idc), _full(lic)
        sim = name_similarity(a, b)
        if not a or not b:
            ctx.skip("R-X-01", "names not reliable")
        elif sim >= p["name_similarity_threshold"]:
            ctx.ok("R-X-01", f"{a} / {b}", compared=[a, b])
        else:
            ctx.fail("R-X-01", f"ID card {a!r}, licence {b!r} (similarity {sim:.2f})",
                     [_ev(idc, "surname"), _ev(lic, "surname", similarity=round(sim, 2))], compared=[a, b])
        da, db_ = _val(idc, "date_of_birth"), _val(lic, "date_of_birth")
        if da is None or db_ is None:
            ctx.skip("R-X-02", "dates of birth not reliable")
        elif da == db_:
            ctx.ok("R-X-02", da, compared=[da, db_])
        else:
            ctx.fail("R-X-02", f"ID card {da}, licence {db_}", [_ev(idc, "date_of_birth"), _ev(lic, "date_of_birth")],
                     compared=[da, db_])
    else:
        ctx.skip("R-X-01", "needs both ID card and licence")
        ctx.skip("R-X-02", "needs both ID card and licence")

    if lic and reg:
        cats, vcat = _val(lic, "categories") or [], _val(reg, "vehicle_category")
        allowed = p["licence_covers"].get(vcat or "", [vcat])
        if not cats or not vcat:
            ctx.skip("R-LIC-02", "categories not reliable")
        elif any(c in allowed for c in cats):
            ctx.ok("R-LIC-02", f"vehicle category {vcat}; licence {', '.join(cats)}", compared=[vcat, ", ".join(cats)])
        else:
            ctx.fail("R-LIC-02", f"vehicle needs category {vcat}, licence covers {', '.join(cats)}",
                     [_ev(reg, "vehicle_category"), _ev(lic, "categories", needs_one_of=allowed)],
                     compared=[vcat, ", ".join(cats)])
    else:
        ctx.skip("R-LIC-02", "needs licence and registration")

    # 4. the form against the documents (UC1 "today": typed by hand)
    holder = idc or lic
    if holder:
        doc_name = _full(holder)
        sim = name_similarity(form["policyholder_name"], doc_name)
        if not doc_name:
            ctx.skip("R-FORM-01", "name not reliable")
        elif _letters(" ".join(sorted(form["policyholder_name"].split()))) == _letters(" ".join(sorted(doc_name.split()))):
            ctx.ok("R-FORM-01", doc_name, compared=[form["policyholder_name"], doc_name])
        elif sim >= p["name_similarity_threshold"]:
            ctx.fail("R-FORM-01", f"spelling variant: form {form['policyholder_name']!r}, document {doc_name!r}",
                     [_ev(holder, "surname", form=form["policyholder_name"], similarity=round(sim, 2))],
                     severity="info", compared=[form["policyholder_name"], doc_name])
        else:
            ctx.fail("R-FORM-01", f"form {form['policyholder_name']!r}, document {doc_name!r}",
                     [_ev(holder, "surname", form=form["policyholder_name"], similarity=round(sim, 2))],
                     compared=[form["policyholder_name"], doc_name])
    else:
        ctx.skip("R-FORM-01", "no identity document")
    _same_code(ctx, "R-FORM-02", "personal number", form.get("personal_number"), idc, "personal_number")
    _same_code(ctx, "R-FORM-03", "plate", form.get("plate_number"), reg, "plate_number")
    _same_code(ctx, "R-FORM-04", "registration certificate", form.get("registration_number"), reg, "certificate_number")
    _same_code(ctx, "R-FORM-05", "licence number", form.get("licence_number"), lic, "licence_number")

    if reg:
        owner, owner_pin = _val(reg, "owner_name"), _val(reg, "owner_personal_number")
        holder_pin = _val(idc, "personal_number") if idc else norm_code(form.get("personal_number"))
        if owner is None:
            ctx.skip("R-VEH-01", "owner not reliable")
        elif (owner_pin and holder_pin and owner_pin == holder_pin) or \
                name_similarity(owner, form["policyholder_name"]) >= p["name_similarity_threshold"]:
            ctx.ok("R-VEH-01", f"owner {owner}", compared=[form["policyholder_name"], owner])
        else:
            ctx.fail("R-VEH-01", f"vehicle registered to {owner} ({owner_pin or 'no PIN'}), policyholder is "
                     f"{form['policyholder_name']} - check the right to insure (power of attorney, family)",
                     [_ev(reg, "owner_name", policyholder=form["policyholder_name"], owner_pin=owner_pin)],
                     compared=[form["policyholder_name"], owner])

    # 5. formats - the cheap arithmetic that catches typos before any person looks
    fmt = p["formats"]
    bad = []
    for label, v, rx in (("plate", _val(reg, "plate_number") if reg else None, fmt["plate_number"]),
                         ("VIN", _val(reg, "vin") if reg else None, fmt["vin"]),
                         ("PIN", _val(idc, "personal_number") if idc else None, fmt["personal_number"]),
                         ("form plate", norm_code(form.get("plate_number")), fmt["plate_number"]),
                         ("form PIN", norm_code(form.get("personal_number")), fmt["personal_number"])):
        if v is not None and not re.match(rx, v):
            bad.append(f"{label} {v!r}")
    if bad:
        ctx.fail("R-FMT-01", "invalid format: " + ", ".join(bad), [{"invalid": bad}])
    else:
        ctx.ok("R-FMT-01", "plate NN-LL-NNN, VIN 17 characters without I/O/Q, PIN 7 characters")

    for d in docs:
        _integrity(ctx, d, seen_elsewhere.get(d["doc"].name) or [])

    return {"checks": ctx.checks, "findings": ctx.findings,
            "decision": decide(policy, ctx.findings, unreliable)}


def decide(policy: dict, findings: list[dict], unreliable: list) -> dict:
    r = policy["routing"]
    routed = [f for f in findings if f["severity"] in r["route_severities"]]
    reasons = []
    mism = sum(SEV_ORDER[f["severity"]] >= 2 for f in routed)
    warn = sum(f["severity"] == "low" for f in routed)
    if mism:
        reasons.append(f"{mism} mismatch(es)")
    if warn:
        reasons.append(f"{warn} warning(s)")
    if unreliable and r["require_reliable_critical_fields"]:
        reasons.append(f"{len(unreliable)} critical field(s) not read reliably")
    if not reasons:
        return {"outcome": "ACCEPTED", "queue": None,
                "reasons": ["every check passed and every critical field verified - certificate issued without an operator"]}
    fraud = any(f["owner"] == "Fraud" and SEV_ORDER[f["severity"]] >= 2 for f in findings)
    return {"outcome": "OPERATOR_REVIEW", "queue": "Fraud" if fraud else "Operator",
            "reasons": reasons, "mismatches": mism, "warnings": warn}
