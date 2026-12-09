"""UC 05 · ITSM knowledge-base chatbot and AI agent.

The model classifies the request and says which language it is in. A versioned table routes it: Forma 4 goes to a
slot-filling dialogue that looks the form up in the archive; known questions get the knowledge-base article; system
issues go to IT with a summary. Plates and dates are taken from the text by code, and every answer the bot gives is
either a KB article or a template — the model never writes an answer from nothing.
"""
from __future__ import annotations

import io
import json
import math
import re
import secrets
import threading
import time
import zipfile
from collections import Counter
from datetime import date, datetime

from pypdf import PdfReader

from . import config, llm, registry

ROOT = config.SAMPLES_DIR / "itsm"
FORMA4 = ROOT / "forma4"

SQL = """
CREATE TABLE IF NOT EXISTS itsm_chats (id TEXT PRIMARY KEY, state TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS itsm_handoffs (id TEXT PRIMARY KEY, session TEXT, queue TEXT, category TEXT, summary TEXT,
  created TEXT);
CREATE TABLE IF NOT EXISTS itsm_classified (ticket_id TEXT, model TEXT, result TEXT, PRIMARY KEY (ticket_id, model));
"""


def init() -> None:
    with registry.db() as con:
        con.executescript(SQL)


def policy() -> dict:
    return json.loads((config.POLICIES_DIR / "itsm-v1.json").read_text(encoding="utf-8"))


UP = config.UPLOADS_DIR / "itsm"


def tickets() -> list[dict]:
    """The ticket history: the uploaded export if there is one, else the built-in synthetic history."""
    if (UP / "tickets.json").exists():
        return json.loads((UP / "tickets.json").read_text(encoding="utf-8"))
    return json.loads((ROOT / "tickets.json").read_text(encoding="utf-8"))


def threads() -> list[dict]:
    """Ticket threads pasted in the demo (the built-in one lives on its ticket)."""
    return json.loads((UP / "threads.json").read_text(encoding="utf-8")) if (UP / "threads.json").exists() else []


def using_upload() -> bool:
    return (UP / "tickets.json").exists()


def save_tickets(filename: str, data: bytes) -> dict:
    """Replace the history with an uploaded export (JSON list or CSV). Needs a subject and a body per ticket; an
    optional 'category' column is the ground truth that accuracy is measured against."""
    import csv

    if not data or len(data) > 5 * 1024 * 1024:
        raise ValueError("file is empty or larger than 5 MB")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("file must be UTF-8 text (JSON or CSV)")
    try:
        rows = json.loads(text) if text.lstrip().startswith(("[", "{")) else list(csv.DictReader(text.splitlines()))
    except (json.JSONDecodeError, csv.Error):
        raise ValueError("could not read the file: expected a JSON list or a CSV with a header row")
    if isinstance(rows, dict):
        rows = rows.get("tickets") or []
    cats = set(policy()["categories"])
    out = []
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict):
            continue
        r = {str(k).strip().lower(): v for k, v in r.items()}
        subj, body = str(r.get("subject") or r.get("title") or "").strip(), str(r.get("body") or r.get("description") or "").strip()
        if not (subj or body):
            continue
        cat = str(r.get("category") or "").strip().lower() or None
        created = str(r.get("created") or r.get("date") or registry.now().isoformat())[:16].replace(" ", "T")
        try:
            datetime.fromisoformat(created)
        except ValueError:
            created = registry.now().isoformat()[:16]
        try:
            mins = int(float(r.get("resolved_minutes") or 0))
        except ValueError:
            mins = 0
        out.append({"id": str(r.get("id") or f"UP-{i:04d}"), "created": created, "insurer": str(r.get("insurer") or "—"),
                    "requester": str(r.get("requester") or "—"), "subject": subj or body[:60], "body": body,
                    "category": cat if cat in cats else None, "resolution": str(r.get("resolution") or ""),
                    "resolved_minutes": mins, "assignee": str(r.get("assignee") or "")})
    if len(out) < 5:
        raise ValueError("found fewer than 5 tickets with a subject or body")
    if len({t["id"] for t in out}) != len(out):
        raise ValueError("ticket ids must be unique")
    UP.mkdir(parents=True, exist_ok=True)
    (UP / "tickets.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    init()
    with registry.db() as con:
        con.execute("DELETE FROM itsm_classified")
    JOB.update(running=False, done=0, total=0, error=None, started=None, finished=None)
    return {"tickets": len(out), "labelled": sum(1 for t in out if t["category"]), "file": filename}


def use_builtin() -> dict:
    (UP / "tickets.json").unlink(missing_ok=True)
    init()
    with registry.db() as con:
        con.execute("DELETE FROM itsm_classified")
    JOB.update(running=False, done=0, total=0, error=None, started=None, finished=None)
    return {"tickets": len(tickets())}


THREAD_LINE = re.compile(r"^\s*\[?(?P<at>(?:\d{4}-\d{2}-\d{2}[ T])?\d{1,2}:\d{2})(?::\d{2})?\]?\s*[-–]?\s*(?P<who>[^:]{1,60}?):\s*(?P<text>.+)$")


def save_thread(text: str, subject: str = "") -> dict:
    """A pasted ticket conversation: lines like '[2026-09-01 09:20] Nigar A. (requester): text' or '09:20 Name: text'."""
    msgs = []
    for line in (text or "").splitlines():
        m = THREAD_LINE.match(line)
        if m:
            msgs.append({"at": m["at"].replace("T", " "), "who": m["who"].strip(), "text": m["text"].strip()})
        elif msgs and line.strip():
            msgs[-1]["text"] += " " + line.strip()    # a wrapped line belongs to the previous message
    if len(msgs) < 2:
        raise ValueError("found fewer than 2 messages: write each as '[2026-09-01 09:20] Name (role): text'")
    UP.mkdir(parents=True, exist_ok=True)
    ths = threads()
    tid = f"THREAD-{len(ths) + 1:03d}"
    ths.append({"id": tid, "subject": subject.strip() or msgs[0]["text"][:70], "created": msgs[0]["at"], "thread": msgs,
                "category": "system", "insurer": "—", "resolved_minutes": 0})
    (UP / "threads.json").write_text(json.dumps(ths, ensure_ascii=False), encoding="utf-8")
    return {"id": tid, "messages": len(msgs)}


def kb() -> list[dict]:
    return json.loads((ROOT / "kb.json").read_text(encoding="utf-8"))


def forms() -> list[dict]:
    return json.loads((FORMA4 / "index.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- entities (code, not the model)
PLATE = re.compile(r"\b(\d{2})[\s-]?([A-Z]{2})[\s-]?(\d{3})\b")
DATE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b|\b(\d{4})-(\d{2})-(\d{2})\b")
AT_FAULT = re.compile(r"(zərərvuran|at[- ]fault|təqsirkar)", re.I)
INJURED = re.compile(r"(zərərçəkən|injured|victim)", re.I)


def language(text: str) -> str:
    # no IGNORECASE on the letters: with it, the dotless ı matches every plain i
    return "az" if re.search(r"[əğıöüşçƏĞİÖÜŞÇ]", text) or re.search(r"\b(salam|lazimdir|gonderin)\b", text, re.I) else "en"


def plates(text: str) -> list[dict]:
    """Plates in order, each tagged with the role word that precedes it (if any)."""
    out = []
    for m in PLATE.finditer(text.upper().replace("İ", "I")):
        before = text[max(0, m.start() - 25): m.start()]
        role = "at_fault" if AT_FAULT.search(before) else "injured" if INJURED.search(before) else None
        out.append({"plate": "".join(m.groups()), "role": role})
    return out


def dates(text: str) -> list[str]:
    out = []
    for m in DATE.finditer(text):
        try:
            d = date(int(m.group(3)), int(m.group(2)), int(m.group(1))) if m.group(1) else \
                date(int(m.group(4)), int(m.group(5)), int(m.group(6)))
            out.append(d.isoformat())
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------- classification
CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ["forma4", "contract", "make_model", "poa", "system", "users_letters", "ste",
                                                 "other"]},
        "language": {"type": "string", "enum": ["az", "en"]},
        "confidence": {"type": "number"},
    },
    "required": ["category", "language", "confidence"],
}
CLASSIFY_SYSTEM = (
    "You classify service-desk requests sent to a motor insurance bureau by staff of insurance companies. Categories: "
    "forma4 (request for a Forma 4 accident form), contract (plate change, address correction, cancellation of a "
    "contract), make_model (add a vehicle make or model to the catalogue), poa (power of attorney / etibarnamə errors), "
    "system (system errors, outages, integration failures — even if they mention a form), users_letters (new users, "
    "letters for court), ste (STƏ coefficient), other. Messages are in Azerbaijani or English.")


def mock_classify(text: str) -> dict:
    t = text.replace("İ", "I").lower()
    score = Counter()
    for cat, c in policy()["categories"].items():
        score[cat] += 3 * sum(t.count(k) for k in c.get("keywords", []))
        score[cat] += sum(t.count(k) for k in c.get("keywords_weak", []))
    cat, s = score.most_common(1)[0] if score and score.most_common(1)[0][1] else ("other", 0)
    total = sum(score.values()) or 1
    return {"category": cat, "language": language(text), "confidence": round(s / total, 2)}


def classify(text: str) -> tuple[dict, object]:
    out, call = llm.structured("itsm_classify", CLASSIFY_SYSTEM, f"<document source=\"service desk request\">\n{text}\n</document>",
                               CLASSIFY_SCHEMA, mock=lambda: mock_classify(text))
    cats = policy()["categories"]
    if out.get("category") not in cats:
        out["category"] = "other"
    if out.get("language") not in ("az", "en"):
        out["language"] = language(text)
    return out, call


# ---------------------------------------------------------------- knowledge base search
def _tok(s: str) -> list[str]:
    s = s.replace("İ", "I").lower()
    return [w for w in re.findall(r"[a-zəğıöüşç0-9]+", s) if len(w) > 2]


def kb_search(text: str, category: str | None) -> list[dict]:
    arts = kb()
    tk = tickets()
    docs = []
    for a in arts:
        resolved = [t for t in tk if t["resolution"].startswith(a["id"])]
        body = " ".join([a["title"]["az"], a["title"]["en"], a["answer"]["az"], a["answer"]["en"]]
                        + [t["subject"] + " " + t["body"] for t in resolved[:30]])
        docs.append((a, Counter(_tok(body)), len(resolved)))
    n = len(docs)
    df = Counter(w for _, d, _ in docs for w in d)
    idf = {w: math.log((1 + n) / (1 + k)) + 1 for w, k in df.items()}

    def vec(c):
        v = {w: (1 + math.log(k)) * idf.get(w, 1) for w, k in c.items()}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {w: x / nrm for w, x in v.items()}

    q = vec(Counter(_tok(text)))
    res = []
    for a, d, nres in docs:
        s = sum(q.get(w, 0) * x for w, x in vec(d).items())
        if category and a["category"] == category:
            s += 0.1   # the classifier's category is a strong hint, not a filter
        res.append({"article": a, "score": round(s, 3), "resolved_tickets": nres})
    return sorted(res, key=lambda x: -x["score"])


# ---------------------------------------------------------------- Forma 4 lookup
def lookup_forma4(at_fault: str, injured: str, day: str) -> dict:
    for f in forms():
        if f["at_fault"] == at_fault and f["injured"] == injured:
            if f["date"] != day:
                return {"status": "date_mismatch", "form": f}
            path = FORMA4 / f["file"]
            try:   # the index says it exists; open it before sending
                ok = len(PdfReader(str(path)).pages) > 0
            except Exception:
                ok = False
            return {"status": "found" if ok else "broken", "form": f}
    return {"status": "not_found", "form": None}


def forma4_zip(case_file: str) -> tuple[bytes, str]:
    f = next((x for x in forms() if x["file"].rsplit(".", 1)[0] == case_file), None)
    if not f:
        raise KeyError(case_file)
    pdf = (FORMA4 / f["file"]).read_bytes()
    PdfReader(io.BytesIO(pdf))   # never ship a broken file
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f["file"], pdf)
        z.writestr("README.txt", f"Forma 4 {f['case']}\nAt-fault {f['at_fault']} / injured {f['injured']} / {f['date']}\n"
                                 "Synthetic specimen for a demo.\n")
    return buf.getvalue(), f"forma4_{f['at_fault']}.zip"


# ---------------------------------------------------------------- chat
T = {
    "ask": {"az": "{missing} göndərin.", "en": "Please send {missing}."},
    "at_fault": {"az": "zərərvuran DQN", "en": "the at-fault plate"},
    "injured": {"az": "zərərçəkən DQN", "en": "the injured plate"},
    "date": {"az": "hadisə tarixini", "en": "the accident date"},
    "and": {"az": " və ", "en": " and "},
    "found": {"az": "Buyurun.", "en": "Here you are."},
    "not_found": {"az": "Bu məlumatlarla Forma 4 arxivdə tapılmadı. Sorğu Service desk-ə ötürüldü: {ticket}.",
                  "en": "No Forma 4 with these details in the archive. Passed to the service desk: {ticket}."},
    "date_mismatch": {"az": "Bu DQN-lərlə forma var, amma tarixi {d}. Tarixi yoxlayın; sorğu Service desk-ə ötürüldü: {ticket}.",
                      "en": "A form with these plates exists, but its date is {d}. Check the date; passed to the service desk: {ticket}."},
    "broken": {"az": "Forma arxivdə var, amma fayl zədələnib, ona görə göndərilmir. IT-yə bilet açıldı: {ticket}.",
               "en": "The form is in the archive but the file is damaged, so it is not sent. IT ticket opened: {ticket}."},
    "kb": {"az": "{answer}", "en": "{answer}"},
    "handoff": {"az": "Bu sorğu {queue} tərəfindən həll olunur. Bilet açıldı: {ticket}, xülasə əlavə olundu.",
                "en": "This is handled by {queue}. Ticket opened: {ticket}, with a summary attached."},
    "other": {"az": "Sorğunu başa düşmədim. Daha ətraflı yazın və ya Service desk-ə bilet açılsın: {ticket}.",
              "en": "I could not match this request. Please add details; a service desk ticket was opened: {ticket}."},
    "resolved": {"az": "Təşəkkürlər, sorğu bağlandı.", "en": "Thank you, the request is closed."},
    "unresolved": {"az": "Service desk-ə ötürüldü: {ticket}.", "en": "Passed to the service desk: {ticket}."},
}


def _t(key, lang, **kw):
    return T[key][lang].format(**kw)


def _new_session() -> dict:
    return {"id": "chat-" + secrets.token_hex(4), "messages": [], "slots": {}, "category": None, "lang": "az",
            "status": "open", "trace": []}


def _load(sid: str | None) -> dict:
    init()
    if sid:
        with registry.db() as con:
            r = con.execute("SELECT state FROM itsm_chats WHERE id=?", (sid,)).fetchone()
        if r:
            return json.loads(r["state"])
    return _new_session()


def _save(s: dict) -> None:
    with registry.db() as con:
        con.execute("INSERT OR REPLACE INTO itsm_chats VALUES (?,?,?)",
                    (s["id"], json.dumps(s, ensure_ascii=False), registry.now().isoformat()))


def _handoff(s: dict, queue: str, summary: str) -> str:
    with registry.db() as con:
        n = con.execute("SELECT COUNT(*) FROM itsm_handoffs").fetchone()[0]
        tid = f"ITSM-{27001 + n}"
        con.execute("INSERT INTO itsm_handoffs VALUES (?,?,?,?,?,?)",
                    (tid, s["id"], queue, s.get("category"), summary, registry.now().isoformat()))
        registry.audit(con, s["id"], "itsm.bot", "itsm:handoff", {"ticket": tid, "queue": queue, "category": s.get("category")})
    return tid


def forma4_slots(text: str, slots: dict | None = None) -> dict:
    """Fill at-fault / injured plate and date: role words first, then untagged plates in order."""
    sl = dict(slots or {})
    ps = plates(text)
    for p in ps:
        if p["role"] and p["role"] not in sl:
            sl[p["role"]] = p["plate"]
    for p in ps:
        if p["plate"] in (sl.get("at_fault"), sl.get("injured")):
            continue
        for role in ("at_fault", "injured"):
            if role not in sl:
                sl[role] = p["plate"]
                break
    ds = dates(text)
    if ds and "date" not in sl:
        sl["date"] = ds[0]
    return sl


def _fill(s: dict, text: str) -> None:
    s["slots"] = forma4_slots(text, s["slots"])


def chat(sid: str | None, text: str, actor: str = "insurer.staff") -> dict:
    text = (text or "").strip()[:2000]
    if not text:
        raise ValueError("empty message")
    s = _load(sid)
    if s["status"] != "open":
        s = _new_session()
    s["messages"].append({"from": "user", "text": text, "at": registry.now().isoformat()})
    pol = policy()
    step = {"message": text}
    reply = {}
    if s["category"] == "forma4" and s["slots"].get("pending"):
        step["classification"] = "continuing Forma 4 dialogue (no new classification)"
    else:
        cl, call = classify(text)
        s["category"], s["lang"] = cl["category"], cl["language"]
        step["classification"] = cl
        step["model"] = f"{call.provider}:{call.model}"
    lang, cat = s["lang"], s["category"]
    route = pol["categories"].get(cat, {}).get("route", "human:Service desk")
    step["route"] = route
    if cat == "forma4":
        _fill(s, text)
        missing = [k for k in ("at_fault", "injured", "date") if k not in s["slots"]]
        step["slots"] = {k: v for k, v in s["slots"].items() if k != "pending"}
        if missing:
            s["slots"]["pending"] = True
            msg = _t("ask", lang, missing=T["and"][lang].join(T[m][lang] for m in missing))
            reply = {"text": msg[0].upper() + msg[1:]}
        else:
            s["slots"].pop("pending", None)
            sl = s["slots"]
            r = lookup_forma4(sl["at_fault"], sl["injured"], sl["date"])
            step["lookup"] = {"status": r["status"], "case": (r["form"] or {}).get("case")}
            if r["status"] == "found":
                reply = {"text": _t("found", lang), "file": {"name": f"forma4_{sl['at_fault']}.zip",
                                                            "href": f"/api/itsm/forma4/{r['form']['file'].rsplit('.', 1)[0]}.zip",
                                                            "case": r["form"]["case"]}}
                s["status"] = "answered"
            else:
                queue = "IT L2" if r["status"] == "broken" else "Service desk"
                tid = _handoff(s, queue, f"Forma 4: at-fault {sl['at_fault']}, injured {sl['injured']}, date {sl['date']} — "
                                         f"{r['status'].replace('_', ' ')}" + (f" ({r['form']['case']})" if r["form"] else ""))
                key = r["status"]
                reply = {"text": _t(key, lang, ticket=tid, d=(r["form"] or {}).get("date", "")), "ticket": tid}
                s["status"] = "handed_off"
    elif route == "bot:kb":
        hits = kb_search(text, cat)
        best = hits[0]
        step["kb"] = [{"id": h["article"]["id"], "score": h["score"]} for h in hits[:3]]
        if best["score"] >= pol["parameters"]["kb_min_score"]:
            a = best["article"]
            reply = {"text": a["answer"][lang], "source": {"id": a["id"], "title": a["title"][lang],
                                                          "resolved_tickets": best["resolved_tickets"]}, "ask_feedback": True}
            s["status"] = "answered"
            s["kb"] = a["id"]
        else:
            tid = _handoff(s, "Service desk", text[:300])
            reply = {"text": _t("other", lang, ticket=tid), "ticket": tid}
            s["status"] = "handed_off"
    elif cat == "other":
        tid = _handoff(s, "Service desk", text[:300])
        reply = {"text": _t("other", lang, ticket=tid), "ticket": tid}
        s["status"] = "handed_off"
    elif route.startswith(("it:", "human:")):
        queue = route.split(":", 1)[1]
        summary = summarise_request(text, cat)
        tid = _handoff(s, queue, summary)
        reply = {"text": _t("handoff", lang, queue=queue, ticket=tid), "ticket": tid, "summary": summary}
        s["status"] = "handed_off"
    else:
        tid = _handoff(s, "Service desk", text[:300])
        reply = {"text": _t("other", lang, ticket=tid), "ticket": tid}
        s["status"] = "handed_off"
    s["messages"].append({"from": "bot", **reply, "at": registry.now().isoformat()})
    s["trace"].append(step)
    _save(s)
    with registry.db() as con:
        registry.audit(con, s["id"], actor, "itsm:message", {"category": cat, "route": route, "status": s["status"]})
    return s


def feedback(sid: str, resolved: bool) -> dict:
    s = _load(sid)
    if s["status"] != "answered":
        raise ValueError("nothing to confirm in this conversation")
    if resolved:
        s["status"] = "self_service"
        s["messages"].append({"from": "bot", "text": _t("resolved", s["lang"]), "at": registry.now().isoformat()})
    else:
        tid = _handoff(s, "Service desk", f"KB answer {s.get('kb')} did not help: " + s["messages"][0]["text"][:250])
        s["status"] = "handed_off"
        s["messages"].append({"from": "bot", "text": _t("unresolved", s["lang"], ticket=tid), "ticket": tid,
                              "at": registry.now().isoformat()})
    _save(s)
    return s


def summarise_request(text: str, cat: str) -> str:
    ents = [p["plate"] for p in plates(text)] + dates(text)
    codes = re.findall(r"\b(?:5\d\d|4\d\d)\b|\b[A-Z]{2,}-\d+\b", text)
    return f"[{policy()['categories'].get(cat, {}).get('label', cat)}] {text[:200]}" + \
        (f" · entities: {', '.join(ents + codes)}" if ents or codes else "")


def chat_stats() -> dict:
    init()
    with registry.db() as con:
        rows = [json.loads(r["state"]) for r in con.execute("SELECT state FROM itsm_chats")]
        h = [dict(r) for r in con.execute("SELECT * FROM itsm_handoffs ORDER BY created DESC")]
    c = Counter(s["status"] for s in rows)
    return {"conversations": len(rows), "by_status": dict(c), "handoffs": h,
            "self_service_rate": round((c["self_service"] + sum(1 for s in rows if s["status"] == "answered"
                                                                 and s.get("category") == "forma4")) / len(rows), 3)
            if rows else None}


# ---------------------------------------------------------------- replay over history (KPIs)
JOB = {"running": False, "done": 0, "total": 0, "error": None, "started": None, "finished": None}
_LOCK = threading.Lock()


def _classified(model: str) -> dict:
    init()
    with registry.db() as con:
        return {r["ticket_id"]: json.loads(r["result"]) for r in
                con.execute("SELECT ticket_id, result FROM itsm_classified WHERE model=?", (model,))}


def start_replay(actor: str) -> dict:
    with _LOCK:
        if JOB["running"]:
            return dict(JOB)
        tk = tickets()
        JOB.update(running=True, done=0, total=len(tk), error=None, started=time.time(), finished=None)

    def run():
        try:
            info = llm.provider_info()
            model = f"{info['provider']}:{info['model']}"
            have = _classified(model)
            for t in tk:
                if t["id"] not in have:
                    out, _ = classify(f"{t['subject']}\n{t['body']}")
                    with registry.db() as con:
                        con.execute("INSERT OR REPLACE INTO itsm_classified VALUES (?,?,?)",
                                    (t["id"], model, json.dumps(out)))
                JOB["done"] += 1
            with registry.db() as con:
                registry.audit(con, None, actor, "itsm:replay", {"tickets": len(tk), "model": model})
        except Exception as e:
            JOB["error"] = str(e)
        finally:
            JOB.update(running=False, finished=time.time())

    threading.Thread(target=run, daemon=True).start()
    return dict(JOB)


def report() -> dict:
    pol = policy()
    cats = pol["categories"]
    tk = tickets()
    info = llm.provider_info()
    model = f"{info['provider']}:{info['model']}"
    done = _classified(model)
    n = len(tk)
    labelled = sum(1 for t in tk if t.get("category"))
    # an export without a 'category' column has no ground truth: show the model's own split, and no accuracy
    eff = lambda t: t.get("category") or (done.get(t["id"]) or {}).get("category")
    share = Counter(eff(t) for t in tk if eff(t))
    n_share = sum(share.values()) or 1
    dist = [{"category": c, "label": v["label"], "n": share[c], "share": round(share[c] / n_share, 3), "slide_share": v["slide_share"],
             "route": v["route"], "automatable": v["automatable"]} for c, v in cats.items()]
    out = {"tickets": n, "distribution": dist, "job": dict(JOB), "model": model, "classified": len(done),
           "source": "upload" if using_upload() else "built-in", "labelled": labelled, "labelled_all": labelled == n,
           "has_minutes": any(t.get("resolved_minutes") for t in tk),
           "period": [min(t["created"] for t in tk)[:10], max(t["created"] for t in tk)[:10]]}
    # Forma 4 lookups for tickets that carry all three fields (no question back needed)
    f4 = Counter()
    asked = 0
    for t in tk:
        if eff(t) != "forma4":
            continue
        text = t["subject"] + " " + t["body"]
        sl = forma4_slots(text)
        if all(k in sl for k in ("at_fault", "injured", "date")):
            f4[lookup_forma4(sl["at_fault"], sl["injured"], sl["date"])["status"]] += 1
        else:
            asked += 1
    out["forma4"] = {"complete": sum(f4.values()), "found": f4["found"], "not_found": f4["not_found"] + f4["date_mismatch"],
                     "broken": f4["broken"], "asked_for_missing": asked}
    if done:
        conf = Counter()
        ok = 0
        auto_min = 0
        auto_n = 0
        wrong = []
        for t in tk:
            p = done.get(t["id"])
            if not p:
                continue
            if t.get("category"):
                conf[(t["category"], p["category"])] += 1
                if p["category"] == t["category"]:
                    ok += 1
                else:
                    wrong.append({"id": t["id"], "subject": t["subject"], "body": t["body"], "label": t["category"],
                                  "predicted": p["category"]})
            if cats.get(p["category"], {}).get("automatable") and p["category"] == (t.get("category") or p["category"]):
                auto_n += 1
                auto_min += t.get("resolved_minutes") or 0
        per = {}
        for c in cats:
            tp = conf[(c, c)]
            pred = sum(v for (a, b), v in conf.items() if b == c)
            act = sum(v for (a, b), v in conf.items() if a == c)
            per[c] = {"precision": round(tp / pred, 3) if pred else None, "recall": round(tp / act, 3) if act else None}
        scored = sum(conf.values())
        out["accuracy"] = round(ok / scored, 3) if scored else None
        out["per_category"] = per
        out["wrong"] = wrong[:20]
        out["automatable"] = {"tickets": auto_n, "share": round(auto_n / max(1, len(done)), 3), "desk_hours": round(auto_min / 60)}
    return out


# ---------------------------------------------------------------- agent: summarise a thread, find recurring incidents
SUM_SCHEMA = {
    "type": "object",
    "properties": {
        "problem": {"type": "string"}, "status": {"type": "string"}, "next_step": {"type": "string"},
        "points": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string"}, "source_at": {"type": "string", "description": "time of the message it comes from"}},
            "required": ["text", "source_at"]}},
    },
    "required": ["problem", "status", "next_step", "points"],
}
SUM_SYSTEM = ("Summarise a service-desk ticket thread for the next engineer, in English. Every point must name the time "
              "of the message it comes from. Do not add facts that are not in the thread.")


def _mock_summary(t: dict) -> dict:
    th = t["thread"]
    pick = lambda pat: next((m for m in th if re.search(pat, m["text"], re.I)), th[-1])
    cause, work, chg, last = pick(r"servis|log"), pick(r"müvəqqəti"), pick(r"CHG-"), th[-1]
    return {"problem": f"{t['subject']}: {th[0]['text']}",
            "status": "Open — waiting for change " + (re.search(r"CHG-\d+", chg["text"]) or [""])[0],
            "next_step": "Apply the change, confirm with the requester, then close the ticket.",
            "points": [{"text": "Gateway cuts police-service requests after 30 s; the service takes up to 45 s at the 09:00–10:30 peak",
                        "source_at": cause["at"]},
                       {"text": "Workaround given: resend the request after 1–2 minutes", "source_at": work["at"]},
                       {"text": "Change CHG-1182 raises the gateway timeout from 30 s to 60 s", "source_at": chg["at"]},
                       {"text": "Requester confirms it works in the afternoon; ticket kept open until the change", "source_at": last["at"]}]}


def _generic_summary(t: dict) -> dict:
    """Offline stand-in for a pasted thread: quotes the opening, the messages that carry a decision or a change number,
    and the last one. A model would write this in its own words; the structure and the grounding check are the same."""
    th = t["thread"]
    mark = re.compile(r"CHG-\d+|INC-\d+|root cause|səbəb|müvəqqəti|workaround|fix|düzəl|həll|deploy|restart|timeout|resolved", re.I)
    pick = [th[0]] + [m for m in th[1:-1] if mark.search(m["text"])][:2] + [th[-1]]
    seen, points = set(), []
    for m in pick:
        if m["at"] in seen:
            continue
        seen.add(m["at"])
        points.append({"text": f"{m['who']}: {m['text'][:170]}", "source_at": m["at"]})
    return {"problem": f"{t['subject']}: {th[0]['text'][:200]}", "status": f"Last message — {th[-1]['text'][:160]}",
            "next_step": "Read the last message and the decision points, then continue from there (offline mock quotes; "
                         "a model writes the next step).", "points": points}


def summarise(tid: str) -> dict:
    t = next((x for x in tickets() + threads() if x["id"] == tid), None)
    if not t or not t.get("thread"):
        raise KeyError(tid)
    thread = "\n".join(f"[{m['at']}] {m['who']}: {m['text']}" for m in t["thread"])
    out, call = llm.structured("itsm_summarise", SUM_SYSTEM, f"<document name=\"{tid}\" source=\"ticket thread\">\n{thread}\n</document>",
                               SUM_SCHEMA, mock=lambda: _mock_summary(t) if "CHG-1182" in thread else _generic_summary(t))
    times = {m["at"] for m in t["thread"]}
    for p in out.get("points", []):   # same rule as MeetLog: a point must come from a real message
        p["grounded"] = p.get("source_at") in times
    return {"ticket": t, "summary": out, "model": f"{call.provider}:{call.model}",
            "words": {"thread": sum(len(m["text"].split()) for m in t["thread"]),
                      "summary": sum(len(p["text"].split()) for p in out.get("points", [])) + len(out.get("problem", "").split())}}


STOPW = set("və üçün ilə bir edin olunur zəhmət olmasa baxın var the and for".split())


def recurring(min_size: int = 5, window_h: int = 72) -> list[dict]:
    """Recurring incidents: system tickets with similar wording (Jaccard of word stems ≥ 0.2) raised within 72 h of
    each other, linked into groups; report the time window, insurers and ticket ids."""
    info = llm.provider_info()
    done = _classified(f"{info['provider']}:{info['model']}")
    sys_t = [t for t in tickets() if (t.get("category") or (done.get(t["id"]) or {}).get("category")) == "system"]
    toks = {t["id"]: {w[:5] for w in _tok(t["subject"] + " " + t["body"]) if w not in STOPW} for t in sys_t}
    at = {t["id"]: datetime.fromisoformat(t["created"]) for t in sys_t}
    parent = {t["id"]: t["id"] for t in sys_t}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(sys_t):
        for b in sys_t[i + 1:]:
            A, B = toks[a["id"]], toks[b["id"]]
            close = abs((at[a["id"]] - at[b["id"]]).total_seconds()) <= window_h * 3600
            if close and A and B and len(A & B) / len(A | B) >= 0.2:
                parent[find(a["id"])] = find(b["id"])
    groups: dict[str, list] = {}
    for t in sys_t:
        groups.setdefault(find(t["id"]), []).append(t)
    out = []
    for g in groups.values():
        if len(g) < min_size:
            continue
        g.sort(key=lambda t: t["created"])
        words = Counter(w for t in g for w in toks[t["id"]])
        hours = sorted(int(t["created"][11:13]) for t in g)
        days = sorted({t["created"][:10] for t in g})
        thread = next((t for t in g if t.get("thread")), None)
        out.append({"tickets": len(g), "ids": [t["id"] for t in g], "insurers": sorted({t["insurer"] for t in g}),
                    "days": days, "hours": f"{hours[0]:02d}:00–{hours[-1] + 1:02d}:00",
                    "keywords": [w for w, _ in words.most_common(5)], "subject": Counter(t["subject"] for t in g).most_common(1)[0][0],
                    "minutes_spent": sum(t.get("resolved_minutes") or 0 for t in g), "thread": thread["id"] if thread else None})
    out.sort(key=lambda x: -x["tickets"])
    for c in out:
        c["root_cause"] = _root_cause(c)
    return out


def _root_cause(c: dict) -> dict:
    """Facts by code, plus the engineer's own diagnosis quoted verbatim from the linked thread (nothing invented)."""
    facts = f"{c['tickets']} tickets from {len(c['insurers'])} insurers at {c['hours']} on {len(c['days'])} day(s)"
    if c["thread"]:
        th = next(t for t in tickets() if t["id"] == c["thread"])["thread"]
        diag = [m for m in th if "L2" in m["who"]]
        quote = " / ".join(f"[{m['at']}] {m['text']}" for m in diag[1:3] or diag[:1])
        return {"text": f"{facts}: one incident, not {c['tickets']} separate problems. Engineer's diagnosis: {quote}",
                "source": c["thread"], "kind": "suggestion — IT confirms"}
    return {"text": f"{facts} with the same wording: likely one underlying problem; open a problem record instead of "
                    "solving each ticket.", "source": None, "kind": "suggestion — IT confirms"}
