"""Use case 06 · MeetLog (AIUC-002): meeting transcript -> draft protocol -> owner approval -> archive.

The model drafts; code checks the draft against the transcript; the meeting owner
approves before anything is shared. Every decision and action must point at the
transcript line it comes from - an item the transcript does not support is flagged,
the same way an extracted field must be GROUNDED in its document.
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
from datetime import date, datetime
from pathlib import Path

from . import config, llm, registry

SAMPLES = config.SAMPLES_DIR / "meetings"
UPLOADS = config.UPLOADS_DIR / "meetings"
ALLOWED = {".vtt", ".txt"}
MAX_BYTES = 2 * 1024 * 1024

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meetings (
  id TEXT PRIMARY KEY, status TEXT, draft TEXT, final TEXT, checks TEXT, versions TEXT,
  drafted_at TEXT, drafted_by TEXT, approved_at TEXT, approved_by TEXT, approval_comment TEXT, edits INTEGER);
"""

_ITEM = {"type": "object", "properties": {"text": {"type": "string"},
                                          "source_ts": {"type": "string", "description": "HH:MM:SS of the line it comes from"}},
         "required": ["text", "source_ts"]}
SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        "summary": {"type": "string", "description": "two or three sentences"},
        "participants": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "role": {"type": ["string", "null"]}}, "required": ["name", "role"]}},
        "discussed": {"type": "array", "items": _ITEM},
        "decisions": {"type": "array", "items": _ITEM},
        "actions": {"type": "array", "items": {"type": "object", "properties": {
            "task": {"type": "string"}, "owner": {"type": "string", "description": "full name as in the transcript"},
            "due": {"type": ["string", "null"], "description": "YYYY-MM-DD, null if no deadline was said"},
            "source_ts": {"type": "string"}}, "required": ["task", "owner", "due", "source_ts"]}},
        "open_questions": {"type": "array", "items": _ITEM},
    },
    "required": ["title", "date", "summary", "participants", "discussed", "decisions", "actions", "open_questions"],
}
SYSTEM = ("You draft meeting minutes for the meeting owner to review. Use only what was said in the transcript; never "
          "add decisions, owners or deadlines that nobody stated. A decision is something the meeting agreed; an action "
          "has one owner who was asked to do it. For every item give source_ts, the HH:MM:SS of the transcript line it "
          "comes from. Resolve relative or partial dates against the meeting date. Write in the transcript's language.")


# ---------------------------------------------------------------- transcripts
def _ts(s: str) -> str:
    m = re.match(r"(\d{1,2}):(\d{2}):(\d{2})", s.strip())
    return f"{int(m.group(1)):02d}:{m.group(2)}:{m.group(3)}" if m else s.strip()[:8]


def parse(text: str) -> dict:
    """Teams VTT (<v Speaker>), Zoom VTT (Speaker: text) or plain 'HH:MM:SS Speaker: text' lines."""
    notes, segs = {}, []
    lines = text.replace("\r", "").split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("NOTE"):
            body = ln[4:].strip()
            k, _, v = body.partition(":")
            if v and k.strip().lower() in ("meeting", "date", "participants"):
                notes[k.strip().lower()] = v.strip()
            else:
                notes.setdefault("notes", []).append(body)
        elif "-->" in ln:
            ts = _ts(ln.split("-->")[0])
            cue = []
            i += 1
            while i < len(lines) and lines[i].strip():
                cue.append(lines[i].strip())
                i += 1
            raw = " ".join(cue)
            m = re.match(r"<v\s+([^>]+)>(.*?)(</v>)?$", raw)
            speaker, said = (m.group(1).strip(), m.group(2)) if m else (None, raw)
            if speaker is None and ":" in said[:40]:
                speaker, said = [x.strip() for x in said.split(":", 1)]
            segs.append({"ts": ts, "speaker": speaker or "Unknown", "text": re.sub(r"<[^>]+>", "", said).strip()})
            continue
        else:
            m = re.match(r"^\[?(\d{1,2}:\d{2}:\d{2})\]?\s+([^:]{2,40}):\s*(.+)$", ln)
            if m:
                segs.append({"ts": _ts(m.group(1)), "speaker": m.group(2).strip(), "text": m.group(3).strip()})
        i += 1
    consent = any(re.search(r"recording|transcription|consent", n, re.I) for n in notes.get("notes", []))
    speakers = list(dict.fromkeys(s["speaker"] for s in segs))
    roles = {}
    for part in re.split(r";", notes.get("participants", "")):
        m = re.match(r"\s*(.+?)\s*\((.+)\)\s*$", part)
        if m:
            roles[m.group(1)] = m.group(2)
    mdate = re.search(r"\d{4}-\d{2}-\d{2}", notes.get("date", ""))
    return {"title": notes.get("meeting"), "date": mdate.group(0) if mdate else None,
            "when": notes.get("date"), "consent_notice": consent, "segments": segs,
            "speakers": speakers, "roles": roles, "words": sum(len(s["text"].split()) for s in segs),
            "duration": segs[-1]["ts"] if segs else None}


def list_meetings() -> list[dict]:
    rows = {r["id"]: r for r in _rows()}
    out = []
    for src, folder in (("sample", SAMPLES), ("upload", UPLOADS)):
        if not folder.exists() or (src == "sample" and not config.PRELOAD_SAMPLES):
            continue
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in ALLOWED:
                mid = f"{src}:{f.name}"
                t = parse(f.read_text(encoding="utf-8", errors="replace"))
                r = rows.get(mid)
                out.append({"id": mid, "file": f.name, "source": src, "title": t["title"] or f.stem,
                            "when": t["when"], "speakers": len(t["speakers"]), "status": r["status"] if r else None})
    return out


def _path(mid: str) -> Path:
    src, _, name = mid.partition(":")
    folder = {"sample": SAMPLES, "upload": UPLOADS}.get(src)
    if folder is None:
        raise KeyError(mid)
    p = (folder / name).resolve()
    if p.parent != folder.resolve() or not p.is_file():
        raise KeyError(mid)
    return p


def save_upload(filename: str, data: bytes) -> dict:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._") or "transcript.vtt"
    if Path(name).suffix.lower() not in ALLOWED:
        raise ValueError("upload a .vtt or .txt transcript (Teams or Zoom export)")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("transcript is empty or larger than 2 MB")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("transcript must be UTF-8 text")
    if not parse(text)["segments"]:
        raise ValueError("no timestamped lines found: expected a Teams/Zoom .vtt or 'HH:MM:SS Name: text' lines")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    (UPLOADS / name).write_text(text, encoding="utf-8")
    return {"id": f"upload:{name}"}


# ---------------------------------------------------------------- draft (model) and mock
_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}


def _due(s: str | None, meeting_date: str | None) -> str | None:
    if not s:
        return None
    m = re.match(r"(\d{1,2})\s+([A-Za-z]+)", s)
    if not m or m.group(2).lower() not in _MONTHS:
        return None
    year = int(meeting_date[:4]) if meeting_date else date.today().year
    d = date(year, _MONTHS[m.group(2).lower()], int(m.group(1)))
    if meeting_date and d < date.fromisoformat(meeting_date):
        d = d.replace(year=year + 1)
    return d.isoformat()


def mock_draft(t: dict) -> dict:
    """Offline stand-in: keyword rules over the transcript. Good enough to rehearse; the model does it properly."""
    first = {s.split()[0]: s for s in t["speakers"]}
    out = {"title": t["title"] or "Meeting", "date": t["date"], "participants": [], "discussed": [], "decisions": [],
           "actions": [], "open_questions": []}
    out["participants"] = [{"name": s, "role": t["roles"].get(s)} for s in t["speakers"]]
    for s in t["segments"]:
        txt = s["text"]
        m = re.match(r"^(?:Agreed\.|Decision:)\s*(.+)$", txt)
        if m:
            out["decisions"].append({"text": m.group(1).rstrip(".").capitalize(), "source_ts": s["ts"]})
            continue
        m = re.match(r"^([A-Z][a-z]+), please (.+?)(?: by (\d{1,2} [A-Z][a-z]+))?\.$", txt)
        if m:
            out["actions"].append({"task": m.group(2)[0].upper() + m.group(2)[1:], "owner": first.get(m.group(1), m.group(1)),
                                   "due": _due(m.group(3), t["date"]), "source_ts": s["ts"]})
            continue
        m = re.search(r"Open question:\s*(.+)$", txt)
        if m:
            q = m.group(1)
            out["open_questions"].append({"text": q[0].upper() + q[1:], "source_ts": s["ts"]})
            continue
        if re.search(r"\d", txt) and not txt.startswith("Let's"):
            out["discussed"].append({"text": txt.split(". ")[0].rstrip("."), "source_ts": s["ts"]})
    out["summary"] = (f"{len(out['participants'])} participants; {len(out['decisions'])} decision(s), "
                      f"{len(out['actions'])} action(s), {len(out['open_questions'])} open question(s).")
    return out


def _transcript_for_model(t: dict) -> str:
    head = [f"Meeting: {t['title'] or 'unknown'}", f"Date: {t['when'] or 'unknown'}"]
    if t["roles"]:
        head.append("Participants: " + "; ".join(f"{k} ({v})" for k, v in t["roles"].items()))
    return "\n".join(head) + "\n\n" + "\n".join(f"[{s['ts']}] {s['speaker']}: {s['text']}" for s in t["segments"])


# ---------------------------------------------------------------- checks: the draft against the transcript
_STOP = set("the a an of to for and or in on at by is are was were be we our it this that with from as please".split())


def _words(s: str) -> set:
    return {w for w in re.findall(r"[a-zA-Zа-яА-ЯəğıöşüçƏĞIÖŞÜÇ0-9]+", s.lower()) if w not in _STOP and len(w) > 2}


def _support(item_text: str, ts: str, segs: list[dict]) -> float:
    """Share of the item's words found in the cited line and its neighbours."""
    idx = next((i for i, s in enumerate(segs) if s["ts"] == _ts(ts or "")), None)
    if idx is None:
        return -1.0
    window = " ".join(s["text"] for s in segs[max(0, idx - 1): idx + 2])
    w = _words(item_text)
    return len(w & _words(window)) / len(w) if w else 0.0


def check(draft: dict, t: dict) -> list[dict]:
    out = []

    def add(rid, title, result, detail, ref=None):
        out.append({"rule_id": rid, "title": title, "result": result, "detail": detail, "ref": ref})

    if t["consent_notice"]:
        add("M-01", "Recording notice shown to participants", "pass", "notice found in the transcript header")
    else:
        add("M-01", "Recording notice shown to participants", "warn",
            "the transcript has no recording or consent notice - confirm consent before sharing")
    people = [set(p.lower().split()) for p in t["speakers"]]

    def took_part(owner: str) -> bool:   # "Tural" or "Tural Mammadli" both name a participant
        o = set((owner or "").lower().replace(".", " ").split())
        return bool(o) and any(o <= p or (len(o) == 1 and o & p) for p in people)

    for kind, items, key in (("decision", draft.get("decisions", []), "text"), ("action", draft.get("actions", []), "task"),
                             ("open question", draft.get("open_questions", []), "text")):
        for i, it in enumerate(items):
            ref = f"{kind}:{i}"
            sup = _support(it.get(key, ""), it.get("source_ts"), t["segments"])
            if sup < 0:
                add("M-02", "Item cites a real transcript line", "fail",
                    f"{kind} “{it.get(key)}” cites {it.get('source_ts')!r}, which is not in the transcript", ref)
            elif sup < 0.4:
                add("M-02", "Item cites a real transcript line", "fail",
                    f"{kind} “{it.get(key)}”: only {sup:.0%} of its words are in the line it cites", ref)
            else:
                add("M-02", "Item cites a real transcript line", "pass", f"{kind} at {it['source_ts']} ({sup:.0%} support)", ref)
    for i, a in enumerate(draft.get("actions", [])):
        ref = f"action:{i}"
        if not took_part(a.get("owner")):
            add("M-03", "Action owner took part in the meeting", "fail",
                f"“{a.get('task')}” is assigned to {a.get('owner') or 'nobody'}, who did not speak in this meeting - "
                "they will not know about it unless someone tells them", ref)
        else:
            add("M-03", "Action owner took part in the meeting", "pass", f"{a['owner']}", ref)
        if not a.get("due"):
            add("M-04", "Action has a deadline", "warn", f"“{a.get('task')}” has no deadline", ref)
        elif t["date"] and a["due"] < t["date"]:
            add("M-04", "Action has a deadline", "fail", f"“{a.get('task')}” is due {a['due']}, before the meeting", ref)
        else:
            add("M-04", "Action has a deadline", "pass", a["due"], ref)
    return out


# ---------------------------------------------------------------- storage
def init() -> None:
    with registry.db() as con:
        con.executescript(SCHEMA_SQL)


def _rows() -> list:
    init()
    with registry.db() as con:
        return [dict(r) for r in con.execute("SELECT id, status FROM meetings")]


def _get_row(mid: str) -> dict | None:
    init()
    with registry.db() as con:
        r = con.execute("SELECT * FROM meetings WHERE id = ?", (mid,)).fetchone()
    if not r:
        return None
    d = dict(r)
    for k in ("draft", "final", "checks", "versions"):
        d[k] = json.loads(d[k]) if d[k] else None
    return d


def get(mid: str) -> dict:
    t = parse(_path(mid).read_text(encoding="utf-8", errors="replace"))
    return {"id": mid, "transcript": t, "meeting": _get_row(mid)}


def draft(mid: str, actor: str) -> dict:
    path = _path(mid)
    t = parse(path.read_text(encoding="utf-8", errors="replace"))
    t["title"] = t["title"] or re.sub(r"[-_]+", " ", path.stem).strip().capitalize()
    t0 = time.monotonic()
    out, call = llm.structured("draft_protocol", SYSTEM, f"<document name=\"{mid}\" source=\"meeting transcript\">\n"
                               f"{_transcript_for_model(t)}\n</document>", SCHEMA, mock=lambda: mock_draft(t))
    for a in out.get("actions", []):
        if a.get("due") and not re.match(r"\d{4}-\d{2}-\d{2}$", str(a["due"])):
            a["due"] = _due(a["due"], t["date"])
    checks = check(out, t)
    info = llm.provider_info()
    versions = {"analyzer": config.ANALYZER_VERSION, "model": f"{info['provider']}:{info['model']}",
                "latency_ms": call.latency_ms, "input_tokens": call.input_tokens, "output_tokens": call.output_tokens,
                "draft_seconds": round(time.monotonic() - t0, 1)}
    init()
    with registry.db() as con:
        con.execute("""INSERT OR REPLACE INTO meetings(id, status, draft, final, checks, versions, drafted_at, drafted_by,
                       approved_at, approved_by, approval_comment, edits) VALUES (?, 'DRAFT', ?, NULL, ?, ?, ?, ?, NULL, NULL, NULL, 0)""",
                    (mid, json.dumps(out, ensure_ascii=False), json.dumps(checks, ensure_ascii=False),
                     json.dumps(versions), registry.now().isoformat(), actor))
        registry.audit(con, mid, actor, "meeting:drafted", {"decisions": len(out.get("decisions", [])),
                                                            "actions": len(out.get("actions", [])),
                                                            "flags": sum(c["result"] != "pass" for c in checks),
                                                            "model": versions["model"]})
    return get(mid)


def _count_edits(a: dict, b: dict) -> int:
    n = 0
    for k in ("title", "summary"):
        n += (a.get(k) or "") != (b.get(k) or "")
    for k in ("discussed", "decisions", "open_questions", "actions"):
        x = {json.dumps(i, sort_keys=True) for i in a.get(k) or []}
        y = {json.dumps(i, sort_keys=True) for i in b.get(k) or []}
        n += max(len(x - y), len(y - x))   # removed, added or changed items; a changed item counts once
    return n


def approve(mid: str, final: dict, comment: str, actor: str) -> dict:
    row = _get_row(mid)
    if not row or not row["draft"]:
        raise ValueError("draft the protocol first")
    if not comment.strip():
        raise ValueError("a comment is required: what the owner checked before approving")
    t = parse(_path(mid).read_text(encoding="utf-8", errors="replace"))
    final = {**row["draft"], **{k: v for k, v in final.items() if k in SCHEMA["properties"]}}
    checks = check(final, t)
    # The owner may reword an item (their call, recorded as an open flag); an item pointing at no line at all may not pass.
    blocking = [c for c in checks if c["result"] == "fail" and c["rule_id"] == "M-02" and "not in the transcript" in c["detail"]]
    if blocking:
        raise ValueError("an item still cites no transcript line: " + blocking[0]["detail"])
    edits = _count_edits(row["draft"], final)
    with registry.db() as con:
        con.execute("""UPDATE meetings SET status='APPROVED', final=?, checks=?, approved_at=?, approved_by=?,
                       approval_comment=?, edits=? WHERE id=?""",
                    (json.dumps(final, ensure_ascii=False), json.dumps(checks, ensure_ascii=False),
                     registry.now().isoformat(), actor, comment, edits, mid))
        registry.audit(con, mid, actor, "meeting:approved", {"edits_by_owner": edits, "comment": comment,
                                                             "open_flags": sum(c["result"] != "pass" for c in checks)})
    return get(mid)


# ---------------------------------------------------------------- export
def _final(mid: str) -> tuple[dict, dict]:
    row = _get_row(mid)
    if not row or row["status"] != "APPROVED":
        raise PermissionError("only an approved protocol is shared")
    return row["final"], row


def export_markdown(mid: str) -> str:
    p, row = _final(mid)
    out = [f"# {p['title']}", "", f"{p.get('date') or ''} · approved by {row['approved_by']}", "", p.get("summary", ""), "",
           "## Participants", *[f"- {x['name']}" + (f" — {x['role']}" if x.get("role") else "") for x in p["participants"]],
           "", "## Discussed", *[f"- {x['text']}" for x in p["discussed"]],
           "", "## Decisions", *[f"- {x['text']}" for x in p["decisions"]],
           "", "## Actions", "| Task | Owner | Due |", "|---|---|---|",
           *[f"| {a['task']} | {a['owner']} | {a.get('due') or '—'} |" for a in p["actions"]]]
    if p.get("open_questions"):
        out += ["", "## Open questions", *[f"- {x['text']}" for x in p["open_questions"]]]
    return "\n".join(out) + "\n"


def export_actions_csv(mid: str) -> str:
    p, _ = _final(mid)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["task", "owner", "due", "source_ts", "meeting"])
    for a in p["actions"]:
        w.writerow([a["task"], a["owner"], a.get("due") or "", a.get("source_ts") or "", p["title"]])
    return buf.getvalue()


_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",                 # Docker image (fonts-dejavu-core)
          "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",             # macOS
          "/Library/Fonts/Arial Unicode.ttf"]


def _unicode_font() -> str | None:
    """Helvetica has no ə, ğ or Cyrillic: use a Unicode TTF when the machine has one."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "UniSans" in pdfmetrics.getRegisteredFontNames():
        return "UniSans"
    for f in _FONTS:
        if Path(f).exists():
            try:
                pdfmetrics.registerFont(TTFont("UniSans", f))
                return "UniSans"
            except Exception:
                continue
    return None


def export_pdf(mid: str) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.lib import colors

    p, row = _final(mid)
    st = getSampleStyleSheet()
    font = _unicode_font()
    if font:
        for name in ("Title", "Normal", "Heading3", "Italic"):
            st[name].fontName = font
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=p["title"], leftMargin=48, rightMargin=48, topMargin=48)
    e = lambda s: (s or "").replace("&", "&amp;").replace("<", "&lt;")  # noqa: E731
    flow = [Paragraph(e(p["title"]), st["Title"]),
            Paragraph(f"{e(p.get('date') or '')} · approved by {e(row['approved_by'])} on "
                      f"{datetime.fromisoformat(row['approved_at']).strftime('%d.%m.%Y')}", st["Normal"]),
            Spacer(1, 8), Paragraph(e(p.get("summary")), st["Normal"])]

    def section(title, items):
        flow.extend([Spacer(1, 10), Paragraph(title, st["Heading3"])])
        flow.extend(Paragraph("• " + e(x), st["Normal"]) for x in items)

    section("Participants", [x["name"] + (f" — {x['role']}" if x.get("role") else "") for x in p["participants"]])
    section("Discussed", [x["text"] for x in p["discussed"]])
    section("Decisions", [x["text"] for x in p["decisions"]])
    flow.extend([Spacer(1, 10), Paragraph("Actions", st["Heading3"])])
    t = Table([["Task", "Owner", "Due"]] + [[Paragraph(e(a["task"]), st["Normal"]), e(a["owner"]), a.get("due") or "—"]
                                          for a in p["actions"]], colWidths=[290, 120, 80])
    t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), font or "Helvetica"), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    flow.append(t)
    if p.get("open_questions"):
        section("Open questions", [x["text"] for x in p["open_questions"]])
    flow.extend([Spacer(1, 16), Paragraph("Drafted by AI from the meeting transcript; reviewed and approved by the meeting "
                                          "owner. SYNTHETIC DEMO DATA.", st["Italic"])])
    doc.build(flow)
    return buf.getvalue()
