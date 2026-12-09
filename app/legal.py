"""UC 07 · Legal act analysis: clause-level search against earlier acts, conflicts found by rule, suggested wording.

The model only writes the chat answer. Clause matching, number extraction, conflicts and the suggested
replacement are computed by code, and every source the model cites must be one it was given.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from . import config, llm, registry

ROOT = config.SAMPLES_DIR / "acts"
DRAFTS = ROOT / "drafts"
UPLOADS = config.UPLOADS_DIR / "acts"

SQL = "CREATE TABLE IF NOT EXISTS legal_reviews (draft_id TEXT PRIMARY KEY, result TEXT, analysed_at TEXT);"


def init() -> None:
    with registry.db() as con:
        con.executescript(SQL)


def policy() -> dict:
    return json.loads((config.POLICIES_DIR / "legal-v1.json").read_text(encoding="utf-8"))


def corpus() -> list[dict]:
    return json.loads((ROOT / "corpus.json").read_text(encoding="utf-8"))


def act_name(a: dict) -> str:
    num = a["number"] if not a["number"].isdigit() else f"No. {int(a['number']):02d}" if a["type"] == "Board Resolution" \
        else f"No. {int(a['number'])}"
    return f"{a['type']} {num} ({a['year']})"


def ref(a: dict, no: str) -> str:
    return f"{a['id']} §{no}"


# ---------------------------------------------------------------- drafts
def parse_draft(text: str, fallback_title: str = "Draft") -> dict:
    lines = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
    head, clauses, date = [], [], None
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+(.+)$", s)
        if m:
            clauses.append({"no": m.group(1), "text": m.group(2).strip()})
        elif clauses:
            clauses[-1]["text"] += " " + s
        elif re.match(r"^date\s*:", s, re.I):
            date = s.split(":", 1)[1].strip()
        else:
            head.append(s)
    return {"title": head[0] if head else fallback_title, "subtitle": " · ".join(head[1:]), "date": date,
            "clauses": clauses}


def _draft_files() -> list[tuple[str, Path, str]]:
    out = [(p.stem, p, "sample") for p in sorted(DRAFTS.glob("*.txt"))] if config.PRELOAD_SAMPLES else []
    if UPLOADS.exists():
        out += [(p.stem, p, "upload") for p in sorted(UPLOADS.glob("*.txt"))]
    return out


def _path(did: str) -> tuple[Path, str]:
    for d, p, src in _draft_files():
        if d == did:
            return p, src
    raise KeyError(did)


def list_drafts() -> list[dict]:
    init()
    with registry.db() as con:
        done = {r["draft_id"]: json.loads(r["result"]) for r in con.execute("SELECT * FROM legal_reviews")}
    out = []
    for did, p, src in _draft_files():
        d = parse_draft(p.read_text(encoding="utf-8", errors="replace"), p.stem)
        r = done.get(did)
        out.append({"id": did, "title": d["title"], "subtitle": d["subtitle"], "source": src, "clauses": len(d["clauses"]),
                    "analysed": r is not None, "conflicts": len(r["findings"]) if r else None})
    return out


def save_draft(text: str) -> dict:
    text = (text or "").strip()
    if not text or len(text) > 100_000:
        raise ValueError("paste the draft text (up to 100,000 characters)")
    d = parse_draft(text)
    if not d["clauses"]:
        raise ValueError("no numbered clauses found: number each clause, e.g. '3.2. Compensation shall be paid ...'")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    did = f"paste-{len(list(UPLOADS.glob('*.txt'))) + 1:03d}"
    (UPLOADS / f"{did}.txt").write_text(text, encoding="utf-8")
    return {"id": did}


# ---------------------------------------------------------------- clause search (TF-IDF, offline)
STOP = set("""a an the of to in on for by and or at as is are be been shall may must with within after before from this
that these those which who where when any all its it their his her not no than per under into through about only each
such other""".split())
SYN = {"paid": "pay", "payment": "pay", "payments": "pay", "uploads": "submit", "upload": "submit", "uploaded": "submit",
       "submits": "submit", "submitted": "submit", "notified": "notify", "notifies": "notify", "refusal": "refuse",
       "refused": "refuse", "compensation": "pay", "settled": "settle", "settlement": "settle", "commission": "commission"}


def _stem(w: str) -> str:
    w = SYN.get(w, w)
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokens(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 1]


class Index:
    def __init__(self, acts: list[dict]):
        self.items = [(a, c) for a in acts for c in a["clauses"]]
        docs = [Counter(tokens(c["text"])) for _, c in self.items]
        n = len(docs)
        df = Counter(t for d in docs for t in d)
        self.idf = {t: math.log((1 + n) / (1 + k)) + 1 for t, k in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, tf: Counter) -> dict:
        v = {t: (1 + math.log(k)) * self.idf.get(t, math.log(1 + len(self.items)) + 1) for t, k in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {t: x / norm for t, x in v.items()}

    def search(self, text: str, k: int = 5) -> list[dict]:
        q = self._vec(Counter(tokens(text)))
        scored = [(sum(q.get(t, 0) * x for t, x in v.items()), a, c) for v, (a, c) in zip(self.vecs, self.items)]
        scored.sort(key=lambda x: -x[0])
        return [{"score": round(s, 3), "act": a, "clause": c} for s, a, c in scored[:k] if s > 0]


# ---------------------------------------------------------------- numbers: terms, amounts, rates
QTY = re.compile(r"(?P<money>AZN\s?(?P<amt>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?))"
                 r"|(?P<pct>(?P<p>\d+(?:\.\d+)?)\s?%)"
                 r"|(?P<dur>(?P<n>\d+)\s+(?:(?P<basis>working|business|calendar)\s+)?(?P<unit>days?|months?|years?|hours?)\b)",
                 re.I)
CAP = re.compile(r"(not exceed|up to|at most|no more than|maximum of|not more than)\s*$", re.I)


def quantities(text: str) -> list[dict]:
    out = []
    for m in QTY.finditer(text):
        before = text[max(0, m.start() - 40): m.start()]
        ctx = set(tokens(" ".join(re.findall(r"[A-Za-z]+", before)[-4:])))
        if m.group("money"):
            q = {"kind": "money", "value": float(m.group("amt").replace(",", "")), "unit": "AZN"}
        elif m.group("pct"):
            q = {"kind": "rate", "value": float(m.group("p")), "unit": "%"}
        else:
            unit = m.group("unit").lower().rstrip("s")
            basis = (m.group("basis") or "").lower().replace("business", "working") or ("calendar" if unit == "day" else "")
            q = {"kind": f"term:{unit}", "value": float(m.group("n")), "unit": f"{basis} {unit}s".strip(), "basis": basis}
        q.update(text=m.group(0), start=m.start(), end=m.end(), ctx=sorted(ctx), cap=bool(CAP.search(before)))
        out.append(q)
    return out


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if v == int(v) else f"{v:g}"


def _pair(dq: dict, rqs: list[dict]) -> dict | None:
    """The reference quantity of the same kind whose leading words overlap most ('answered within' vs 'answered within')."""
    same = [r for r in rqs if r["kind"] == dq["kind"]]
    if not same:
        return None
    return max(same, key=lambda r: (len(set(r["ctx"]) & set(dq["ctx"])), -abs(r["value"] - dq["value"])))


def compare(dq: dict, rq: dict, wd_ratio: float) -> dict | None:
    """None when consistent; otherwise the rule, the reason and the replacement text."""
    if dq["kind"].startswith("term:day") and dq.get("basis") != rq.get("basis"):
        to_working = lambda q: q["value"] * (wd_ratio if q.get("basis") == "calendar" else 1)
        a, b = to_working(dq), to_working(rq)
        new = rq["text"]
        if abs(a - b) < 1:
            return {"rule": "L-CONF-02", "new": new,
                    "why": f"{dq['text']} vs {rq['text']}: about the same length, counted differently"}
        return {"rule": "L-CONF-01", "new": new,
                "why": f"{dq['text']} (≈{a:.0f} working days) vs {rq['text']} in force"}
    if dq["value"] == rq["value"]:
        return None
    if rq["cap"] and dq["value"] > rq["value"]:
        return {"rule": "L-CONF-01", "new": rq["text"],
                "why": f"{dq['text']} exceeds the cap of {rq['text']}"}
    return {"rule": "L-CONF-01", "new": rq["text"], "why": f"{dq['text']} in the draft vs {rq['text']} in force"}


# ---------------------------------------------------------------- references to other acts
REF = re.compile(r"\b(Decision|Board Resolution|Internal Rule)\s+(?:No\.\s*)?([A-Z]{2}-\d+|\d+)(?:\s*\((\d{4})\))?")


def _find_act(acts, typ, num):
    k = num.lstrip("0") if num.isdigit() else num
    for a in acts:
        an = a["number"].lstrip("0") if a["number"].isdigit() else a["number"]
        if a["type"] == typ and an == k:
            return a
    return None


# ---------------------------------------------------------------- the analysis
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "3-6 sentences for the lawyer: similar acts found, conflicts, what to change"},
        "citations": {"type": "array", "items": {"type": "string"}, "description": "source ids exactly as given, e.g. 'D-12 §4.1'"},
    },
    "required": ["answer", "citations"],
}
SYSTEM = ("You assist an insurance lawyer reviewing a draft act. You are given the draft clauses, the most similar clauses "
          "from earlier acts with their source ids, and conflicts already found by rule. Explain briefly what is similar, "
          "which conflicts matter and what should change. Cite sources only by the ids given. Do not invent acts, clauses or "
          "numbers. This is not a formal legal opinion.")


def _mock_answer(draft, similar, repealed, conflicts):
    acts = ", ".join(s["name"] for s in similar) or "none"
    parts = [f"Found {len(similar)} similar act(s) in force: {acts}."]
    if repealed:
        parts.append("Also similar, but repealed: " + ", ".join(s["name"] for s in repealed) + ".")
    if conflicts:
        parts.append(f"{len(conflicts)} point(s) need attention: " + "; ".join(
            f"clause {c['clause']} — {c['why']}" + (f" ({c['source_name']})" if c.get("source") else "") for c in conflicts)
            + ". Suggested wording with its source is below; you decide what goes into the final text.")
    else:
        parts.append("No conflicts with acts in force were found.")
    return {"answer": " ".join(parts), "citations": sorted({c["source"] for c in conflicts if c.get("source")})}


def analyse(did: str, actor: str) -> dict:
    t0 = time.monotonic()
    path, _ = _path(did)
    draft = parse_draft(path.read_text(encoding="utf-8", errors="replace"), path.stem)
    acts = corpus()
    pol = policy()
    par = pol["parameters"]
    idx = Index(acts)
    clauses, conflicts, act_hits = [], [], {}
    for c in draft["clauses"]:
        hits = idx.search(c["text"], 5)
        matches = [{"ref": ref(h["act"], h["clause"]["no"]), "act_id": h["act"]["id"], "act": act_name(h["act"]),
                    "status": h["act"]["status"], "no": h["clause"]["no"], "text": h["clause"]["text"], "score": h["score"]}
                   for h in hits if h["score"] >= par["match_threshold"]]
        for m in matches:
            act_hits.setdefault(m["act_id"], []).append(m["score"])
        row = {"no": c["no"], "text": c["text"], "matches": matches, "quantities": [q["text"] for q in quantities(c["text"])],
               "status": "new" if not matches else "consistent"}
        # numbers: only against the single best clause of an act in force
        best = next((m for m in matches if m["status"] == "in force"), None)
        if best and best["score"] >= par["compare_threshold"]:
            rqs = quantities(best["text"])
            for dq in quantities(c["text"]):
                rq = _pair(dq, rqs)
                if not rq:
                    continue
                res = compare(dq, rq, par["working_days_per_calendar_day"])
                if res:
                    new_text = c["text"][:dq["start"]] + res["new"] + c["text"][dq["end"]:]
                    conflicts.append({"rule": res["rule"], "clause": c["no"], "why": res["why"], "old": dq["text"],
                                      "new": res["new"], "new_text": new_text, "source": best["ref"],
                                      "source_name": f"{best['act']} §{best['no']}", "source_text": best["text"],
                                      "similarity": best["score"]})
                    row["status"] = "conflict"
        # references to other acts
        for m in REF.finditer(c["text"]):
            a = _find_act(acts, m.group(1), m.group(2))
            if a is None:
                conflicts.append({"rule": "L-REF-02", "clause": c["no"], "why": f"{m.group(0)} is not in the register of acts",
                                  "old": m.group(0), "new": None, "new_text": None, "source": None, "source_name": "register"})
                row["status"] = "conflict"
            elif a["status"] == "repealed":
                by = next(x for x in acts if x["id"] == a.get("repealed_by"))
                conflicts.append({"rule": "L-REF-01", "clause": c["no"],
                                  "why": f"{act_name(a)} was repealed by {act_name(by)}",
                                  "old": m.group(0), "new": act_name(by),
                                  "new_text": c["text"].replace(m.group(0), act_name(by)), "source": by["id"],
                                  "source_name": act_name(by), "source_text": f"{by['title']} (in force since {by['date']})"})
                row["status"] = "conflict"
        clauses.append(row)

    n = max(1, len(draft["clauses"]))
    similar = []
    for aid, scores in act_hits.items():
        a = next(x for x in acts if x["id"] == aid)
        similar.append({"id": aid, "name": act_name(a), "title": a["title"], "topic": a["topic"], "year": a["year"],
                        "status": a["status"], "score": round(0.7 * max(scores) + 0.3 * min(1, len(scores) / n), 3),
                        "clauses": len(scores)})
    similar.sort(key=lambda x: -x["score"])
    in_force = [s for s in similar if s["status"] == "in force" and s["score"] >= par["act_threshold"]][: par["similar_acts"]]
    repealed = [s for s in similar if s["status"] != "in force" and s["score"] >= par["act_threshold"]]

    # the model writes the answer; code checks that each citation is a source it was given
    given = sorted({m["ref"] for r in clauses for m in r["matches"]} | {c["source"] for c in conflicts if c.get("source")})
    prompt = (f"<document name=\"{did}\" source=\"draft act\">\n{draft['title']}\n"
              + "\n".join(f"{c['no']}. {c['text']}" for c in draft["clauses"]) + "\n</document>\n<sources>\n"
              + "\n".join(f"[{m['ref']}] {m['act']} §{m['no']} ({m['status']}): {m['text']}"
                          for r in clauses for m in r["matches"]) + "\n</sources>\n<conflicts_found_by_rule>\n"
              + "\n".join(f"clause {c['clause']}: {c['why']} -> suggested: {c['new_text'] or 'check manually'}" for c in conflicts)
              + "\n</conflicts_found_by_rule>")
    out, call = llm.structured("legal_answer", SYSTEM, prompt, ANSWER_SCHEMA,
                               mock=lambda: _mock_answer(draft, in_force, repealed, conflicts))
    cited = [c for c in out.get("citations") or [] if c]
    unknown = [c for c in cited if c not in given and c not in {a["id"] for a in acts if a["status"] == "in force"}]

    findings = []
    for c in conflicts:
        r = pol["rules"][c["rule"]]
        findings.append({"key": f"{did}:{c['rule']}:{c['clause']}:{c['old']}", "rule_id": c["rule"], "title": r["title"],
                         "severity": r["severity"], "owner": r["owner"],
                         "detail": f"Clause {c['clause']}: {c['why']}" + (f" — {c['source_name']}" if c.get("source") else ""),
                         "evidence": [{"clause": c["clause"], "draft": c["old"], "suggested": c["new"],
                                       "source": c["source_name"]}]})
    for u in unknown:
        r = pol["rules"]["L-SRC-01"]
        findings.append({"key": f"{did}:L-SRC-01:{u}", "rule_id": "L-SRC-01", "title": r["title"], "severity": r["severity"],
                         "owner": r["owner"], "detail": f"The answer cites {u}, which was not among the retrieved sources",
                         "evidence": [{"citation": u}]})
    info = llm.provider_info()
    ver = {"analyzer": config.ANALYZER_VERSION, "policy": pol["version"], "model": f"{info['provider']}:{info['model']}"}
    stats = registry.upsert_findings(did, findings, policy=pol, versions=ver)
    result = {"draft": draft, "clauses": clauses, "similar": in_force, "repealed_similar": repealed, "conflicts": conflicts,
              "answer": out.get("answer", ""), "citations": cited, "unknown_citations": unknown, "findings": findings,
              "stats": {"seconds": round(time.monotonic() - t0, 2), "clauses": len(draft["clauses"]),
                        "compared": len(draft["clauses"]) * len(idx.items), "acts": len(acts),
                        "latency_ms": call.latency_ms}, "versions": ver, "analysed_at": registry.now().isoformat()}
    init()
    with registry.db() as con:
        con.execute("INSERT OR REPLACE INTO legal_reviews VALUES (?,?,?)",
                    (did, json.dumps(result, ensure_ascii=False), result["analysed_at"]))
        registry.audit(con, did, actor, "legal:analysed", {"conflicts": len(conflicts), "similar": [s["id"] for s in in_force],
                                                           **stats, "versions": ver})
    return get(did)


def get(did: str) -> dict:
    path, src = _path(did)
    text = path.read_text(encoding="utf-8", errors="replace")
    init()
    with registry.db() as con:
        r = con.execute("SELECT result FROM legal_reviews WHERE draft_id=?", (did,)).fetchone()
    result = json.loads(r["result"]) if r else None
    fs = registry.findings(did)
    return {"id": did, "source": src, "draft": parse_draft(text, path.stem), "result": result, "findings": fs,
            "revised": revised(did, result, fs) if result else None}


def revised(did: str, result: dict, fs: list[dict]) -> dict:
    """Draft with the suggestions the lawyer accepted (verdict 'Confirmed') applied; the rest stays as drafted."""
    status = {f["key"]: f["status"] for f in fs}
    accepted = {}
    for c in result["conflicts"]:
        key = f"{did}:{c['rule']}:{c['clause']}:{c['old']}"
        if c.get("new") and status.get(key) == "CONFIRMED":
            accepted.setdefault(c["clause"], []).append(c)
    clauses, changes = [], []
    for c in result["draft"]["clauses"]:
        text = c["text"]
        for s in accepted.get(c["no"], []):
            if s["old"] in text:
                text = text.replace(s["old"], s["new"], 1)
                changes.append({"clause": c["no"], "old": s["old"], "new": s["new"], "source": s["source_name"]})
        clauses.append({"no": c["no"], "text": text, "changed": text != c["text"], "original": c["text"]})
    pending = sum(1 for f in fs if f["status"] == "PROPOSED")
    return {"clauses": clauses, "changes": changes, "pending": pending}


def export_markdown(did: str) -> str:
    d = get(did)
    if not d["result"]:
        raise PermissionError("analyse the draft first")
    rv, dr = d["revised"], d["draft"]
    lines = [f"# {dr['title']}", f"_{dr['subtitle']}_" if dr["subtitle"] else "", ""]
    lines += [f"{c['no']}. {c['text']}" for c in rv["clauses"]]
    lines += ["", "---", "## Changes accepted by the lawyer"]
    lines += [f"- {c['clause']}: “{c['old']}” → “{c['new']}” (source: {c['source']})" for c in rv["changes"]] or ["- none"]
    lines += ["", f"_{rv['pending']} finding(s) still awaiting the lawyer. Prepared with an AI assistant; "
                  "not a formal legal opinion._"]
    return "\n".join(lines) + "\n"
