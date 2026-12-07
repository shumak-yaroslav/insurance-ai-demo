"""Findings registry and audit trail (SQLite).

Patterns from finops' incident registry:
- one row per cause: `key` dedups, a repeat bumps `occurrences` instead of adding a row;
- owner and due time come from the policy, not from code;
- every row stores analyzer, policy and model versions;
- a model's finding starts as PROPOSED (a draft) until a person reviews it;
- a re-run that no longer sees the cause closes the row itself, and the row says
  it was closed by a rule - never passed off as a human review.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  id TEXT PRIMARY KEY, kind TEXT, title TEXT, outcome TEXT, payload TEXT,
  policy_version TEXT, model TEXT, analyzer_version TEXT, processed_at TEXT, runs INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS documents (
  case_id TEXT, name TEXT, doc_type TEXT, trust TEXT, sha256 TEXT, text_hash TEXT, phash TEXT,
  submitted_at TEXT, PRIMARY KEY (case_id, name));
CREATE TABLE IF NOT EXISTS findings (
  id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT UNIQUE, case_id TEXT, rule_id TEXT, title TEXT,
  severity TEXT, owner TEXT, detail TEXT, evidence TEXT, status TEXT, occurrences INTEGER,
  first_seen TEXT, last_seen TEXT, due_at TEXT, analyzer_version TEXT, policy_version TEXT, model TEXT,
  reviewed_by TEXT, reviewed_at TEXT, review_comment TEXT, closed_by TEXT, resolution TEXT,
  reopened INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS certificates (
  case_id TEXT PRIMARY KEY, number TEXT UNIQUE, issued_at TEXT, payload TEXT, revoked INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, case_id TEXT, actor TEXT, action TEXT, detail TEXT);
"""

OPEN = ("PROPOSED", "CONFIRMED", "PARTLY")
VERDICTS = {"confirmed": "CONFIRMED", "partly": "PARTLY", "not_confirmed": "NOT_CONFIRMED",
            "calibration": "CALIBRATION"}


def now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


@contextmanager
def db():
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init(reset: bool = False) -> None:
    if reset and config.DB_PATH.exists():
        config.DB_PATH.unlink()
    with db() as con:
        con.executescript(SCHEMA)


def audit(con, case_id: str | None, actor: str, action: str, detail: dict | None = None) -> None:
    con.execute("INSERT INTO audit(ts, case_id, actor, action, detail) VALUES (?,?,?,?,?)",
                (now().isoformat(), case_id, actor, action, json.dumps(detail or {}, ensure_ascii=False)))


def seen_elsewhere(case_id: str, submitted_at: str, doc, max_dist: int) -> list[dict]:
    """Was this document already submitted in another application?

    Born-digital files: identical bytes, or identical text layer (re-saved / re-exported copy).
    Scans and photos: perceptual hash, compared only with other scans of the same type -
    templated PDFs look alike as pictures, so a picture hash on them would flag every
    certificate from the same employer.
    Only earlier applications count: the first submission is not flagged when a later one copies it.
    """
    from .intake import hamming

    phash = doc.pages[0].phash if doc.pages else ""
    out = []
    with db() as con:
        rows = con.execute("""SELECT * FROM documents WHERE case_id != ? AND doc_type = ?
                              AND (submitted_at < ? OR (submitted_at = ? AND case_id < ?))""",
                           (case_id, doc.doc_type, submitted_at, submitted_at, case_id)).fetchall()
    for r in rows:
        if r["sha256"] == doc.sha256:
            out.append({"case_id": r["case_id"], "document": r["name"], "match": "identical file"})
        elif doc.text_hash and r["text_hash"] == doc.text_hash:
            out.append({"case_id": r["case_id"], "document": r["name"], "match": "identical text layer"})
        elif doc.trust == "SCAN" and r["trust"] == "SCAN" and phash and r["phash"]:
            dist = hamming(phash, r["phash"])
            if dist <= max_dist:
                out.append({"case_id": r["case_id"], "document": r["name"],
                            "match": f"visually identical scan (dHash distance {dist}/256)"})
    return out


def save_documents(case_id: str, submitted_at: str, docs: list) -> None:
    with db() as con:
        for d in docs:
            con.execute("INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?)",
                        (case_id, d.name, d.doc_type, d.trust, d.sha256, d.text_hash,
                         d.pages[0].phash if d.pages else "", submitted_at))


def upsert_findings(case_id: str, findings: list[dict], *, policy: dict, versions: dict) -> dict:
    """Write this run's findings; close what disappeared. Returns counts for the audit line."""
    t = now()
    stats = {"new": 0, "repeated": 0, "reopened": 0, "auto_closed": 0}
    keys = {f["key"] for f in findings}
    with db() as con:
        for f in findings:
            row = con.execute("SELECT * FROM findings WHERE key = ?", (f["key"],)).fetchone()
            due_h = policy["owners"].get(f["owner"], {}).get("due_hours", {}).get(f["severity"], 72)
            if row is None:
                con.execute(
                    """INSERT INTO findings(key, case_id, rule_id, title, severity, owner, detail, evidence, status,
                       occurrences, first_seen, last_seen, due_at, analyzer_version, policy_version, model)
                       VALUES (?,?,?,?,?,?,?,?, 'PROPOSED', 1, ?,?,?,?,?,?)""",
                    (f["key"], case_id, f["rule_id"], f["title"], f["severity"], f["owner"], f["detail"],
                     json.dumps(f["evidence"], ensure_ascii=False), t.isoformat(), t.isoformat(),
                     (t + timedelta(hours=due_h)).isoformat(), versions["analyzer"], versions["policy"],
                     versions["model"]))
                stats["new"] += 1
            else:
                reopen = row["status"] == "RESOLVED" and row["closed_by"] == "rule"
                con.execute(
                    """UPDATE findings SET occurrences = occurrences + 1, last_seen = ?, detail = ?, evidence = ?,
                       severity = ?, analyzer_version = ?, policy_version = ?, model = ?,
                       status = CASE WHEN ? THEN 'PROPOSED' ELSE status END,
                       closed_by = CASE WHEN ? THEN NULL ELSE closed_by END,
                       resolution = CASE WHEN ? THEN NULL ELSE resolution END,
                       reopened = reopened + ? WHERE key = ?""",
                    (t.isoformat(), f["detail"], json.dumps(f["evidence"], ensure_ascii=False), f["severity"],
                     versions["analyzer"], versions["policy"], versions["model"], reopen, reopen, reopen,
                     int(reopen), f["key"]))
                stats["reopened" if reopen else "repeated"] += 1
        for row in con.execute("SELECT key FROM findings WHERE case_id = ? AND status = 'PROPOSED'", (case_id,)):
            if row["key"] not in keys:
                con.execute("""UPDATE findings SET status='RESOLVED', closed_by='rule', resolution=?
                               WHERE key = ?""",
                            (f"rule: cause no longer observed on re-run ({versions['analyzer']}, "
                             f"{versions['policy']})", row["key"]))
                stats["auto_closed"] += 1
    return stats


def review(finding_id: int, verdict: str, comment: str, reviewer: str) -> dict:
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {list(VERDICTS)}")
    if not comment.strip():
        raise ValueError("a comment is required: what was checked and what the verdict rests on")
    with db() as con:
        row = con.execute("SELECT * FROM findings WHERE id = ?", (finding_id,)).fetchone()
        if row is None:
            raise KeyError(finding_id)
        status = VERDICTS[verdict]
        closed = status in ("NOT_CONFIRMED", "CALIBRATION")
        con.execute("""UPDATE findings SET status=?, reviewed_by=?, reviewed_at=?, review_comment=?,
                       closed_by=?, resolution=? WHERE id=?""",
                    (status, reviewer, now().isoformat(), comment, "human" if closed else None,
                     comment if closed else None, finding_id))
        audit(con, row["case_id"], reviewer, f"review:{verdict}",
              {"finding": row["key"], "previous_status": row["status"], "comment": comment})
        return dict(con.execute("SELECT * FROM findings WHERE id = ?", (finding_id,)).fetchone())


def _row(r) -> dict:
    d = dict(r)
    if "evidence" in d and d["evidence"]:
        d["evidence"] = json.loads(d["evidence"])
    if d.get("due_at"):
        d["overdue"] = d["status"] == "PROPOSED" and d["due_at"] < now().isoformat()
    return d


def findings(case_id: str | None = None) -> list[dict]:
    with db() as con:
        q = "SELECT * FROM findings" + (" WHERE case_id = ?" if case_id else "") + \
            " ORDER BY CASE status WHEN 'PROPOSED' THEN 0 WHEN 'CONFIRMED' THEN 1 WHEN 'PARTLY' THEN 1 ELSE 2 END," \
            " CASE severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 WHEN 'low' THEN 2 ELSE 3 END, due_at"
        return [_row(r) for r in con.execute(q, (case_id,) if case_id else ())]


def finding_by_key(key: str) -> list[dict]:
    with db() as con:
        return [_row(r) for r in con.execute("SELECT * FROM findings WHERE key = ?", (key,))]


def queue_summary() -> dict:
    rows = findings()
    open_rows = [r for r in rows if r["status"] in OPEN]
    by = lambda k: {v: sum(1 for r in open_rows if r[k] == v) for v in sorted({r[k] for r in open_rows})}  # noqa: E731
    return {"open": len(open_rows), "proposed": sum(r["status"] == "PROPOSED" for r in rows),
            "overdue": sum(bool(r.get("overdue")) for r in rows),
            "closed_by_rule": sum(r["closed_by"] == "rule" for r in rows),
            "closed_by_human": sum(r["closed_by"] == "human" for r in rows),
            "reviewed": sum(bool(r["reviewed_by"]) for r in rows),
            "by_owner": by("owner"), "by_severity": by("severity")}


def rule_quality() -> list[dict]:
    """Per-rule precision from operator verdicts: the AIUC-010 KPIs (precision, false rejection rate)."""
    with db() as con:
        rows = con.execute("""SELECT rule_id, title, COUNT(*) n,
             SUM(status='CONFIRMED') confirmed, SUM(status='PARTLY') partly,
             SUM(status='NOT_CONFIRMED') not_confirmed, SUM(status='CALIBRATION') calibration,
             SUM(status='PROPOSED') pending FROM findings GROUP BY rule_id, title ORDER BY rule_id""").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        judged = d["confirmed"] + d["partly"] + d["not_confirmed"] + d["calibration"]
        d["precision"] = round((d["confirmed"] + 0.5 * d["partly"]) / judged, 2) if judged else None
        out.append(d)
    return out


def save_case(case_id: str, kind: str, title: str, outcome: str, payload: dict, versions: dict) -> None:
    with db() as con:
        con.execute("""INSERT INTO cases(id, kind, title, outcome, payload, policy_version, model, analyzer_version,
                       processed_at, runs) VALUES (?,?,?,?,?,?,?,?,?,1)
                       ON CONFLICT(id) DO UPDATE SET outcome=excluded.outcome, payload=excluded.payload,
                       policy_version=excluded.policy_version, model=excluded.model,
                       analyzer_version=excluded.analyzer_version, processed_at=excluded.processed_at,
                       runs=runs+1""",
                    (case_id, kind, title, outcome, json.dumps(payload, ensure_ascii=False), versions["policy"],
                     versions["model"], versions["analyzer"], now().isoformat()))


def get_case(case_id: str) -> dict | None:
    with db() as con:
        r = con.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
    if not r:
        return None
    d = dict(r)
    d["payload"] = json.loads(d["payload"])
    return d


def list_cases() -> list[dict]:
    with db() as con:
        return [dict(r) for r in con.execute(
            "SELECT id, kind, title, outcome, processed_at, runs, model, policy_version FROM cases")]


def audit_log(case_id: str | None = None, limit: int = 200) -> list[dict]:
    with db() as con:
        q = "SELECT * FROM audit" + (" WHERE case_id = ?" if case_id else "") + " ORDER BY id DESC LIMIT ?"
        rows = con.execute(q, ((case_id, limit) if case_id else (limit,))).fetchall()
    return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]


# ---------------------------------------------------------------- certificates (UC1)
def next_certificate_number() -> str:
    with db() as con:
        n = con.execute("SELECT MAX(CAST(substr(number, -6) AS INTEGER)) FROM certificates").fetchone()[0]
    return f"UTO-{now().year}-{(n or 4811) + 1:06d}"


def save_certificate(case_id: str, cert: dict) -> None:
    with db() as con:
        con.execute("INSERT OR REPLACE INTO certificates(case_id, number, issued_at, payload, revoked) "
                    "VALUES (?,?,?,?,0)", (case_id, cert["number"], now().isoformat(),
                                           json.dumps(cert, ensure_ascii=False)))


def get_certificate(case_id: str) -> dict | None:
    with db() as con:
        r = con.execute("SELECT * FROM certificates WHERE case_id = ? AND revoked = 0", (case_id,)).fetchone()
    return {**json.loads(r["payload"]), "issued_at": r["issued_at"]} if r else None


def drop_certificate(case_id: str) -> None:
    """A re-run of the checks replaces the decision, so an earlier certificate no longer stands."""
    with db() as con:
        con.execute("UPDATE certificates SET revoked = 1 WHERE case_id = ?", (case_id,))
