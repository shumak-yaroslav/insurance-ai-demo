"""End-to-end check of all seven use cases through the HTTP API.

    python run.py                         # in one terminal
    python scripts/smoke_test.py          # in another; or --base http://127.0.0.1:8010

It RESETS the demo first (clears decisions, certificates, uploads and the audit trail), reads its test files from samples/
and UPLOADS them case by case, exactly as a presenter would, then compares the outcome with what the demo is
meant to show. Exit code 0 = everything as expected.
Checks marked [mock] only hold for LLM_PROVIDER=mock; with a real model they are reported, not enforced.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
from pathlib import Path

import requests
from PIL import Image

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "", soft: bool = False) -> None:
    mark = "PASS" if ok else ("note" if soft else "FAIL")
    print(f"  {mark:4}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok and not soft:
        FAILS.append(name)


def load_fixtures() -> dict[str, bytes]:
    """Files the tests upload, read from samples/ on disk (the app itself ships no ready-made incoming cases)."""
    S = Path(__file__).resolve().parent.parent / "samples"
    out: dict[str, bytes] = {}
    for cid, folder in (("A", "A-clean"), ("B", "B-plate-typo"), ("C", "C-wrong-file")):
        d = S / f"case-{cid}"
        for f in sorted(d.glob("*.pdf")):
            out[f"01-02-documents/{folder}/{f.name}"] = f.read_bytes()
        app = json.loads((d / "application.json").read_text(encoding="utf-8"))
        text = "".join(f"  {k}: {v}\n" for k, v in app["form"].items()) + f"  policy_start: {app['policy_start']}\n"
        out[f"01-02-documents/{folder}/README.txt"] = text.encode()
    claims = json.loads((S / "photos/inbox/claims.json").read_text(encoding="utf-8"))
    lines = []
    for c in claims:
        for ph in c["photos"]:
            out[f"03-duplicate-photos/{ph}"] = (S / "photos/inbox" / ph).read_bytes()
            lines.append(f"{ph}: plate {c['plate']}\n")
    out["03-duplicate-photos/README.txt"] = "".join(lines).encode()
    for c in json.loads((S / "photos/archive/claims.json").read_text(encoding="utf-8"))[:4]:
        for ph in c["photos"]:
            out[f"04-damage-photos/{ph}"] = (S / "photos/archive" / ph).read_bytes()
    tk = json.loads((S / "itsm/tickets.json").read_text(encoding="utf-8"))
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "created", "insurer", "subject", "body", "category", "resolved_minutes"])
    for t in tk[::6]:
        w.writerow([t["id"], t["created"], t["insurer"], t["subject"], t["body"], t["category"], t["resolved_minutes"]])
    out["05-itsm/tickets-export-short.csv"] = buf.getvalue().encode()
    th = next(t for t in tk if t.get("thread"))
    out["05-itsm/thread-dais-504.txt"] = (f"{th['subject']}\n" + "".join(f"[{m['at']}] {m['who']}: {m['text']}\n" for m in th["thread"])).encode()
    for f in sorted((S / "meetings").glob("*.vtt")):
        out[f"06-meetings/{f.name}"] = f.read_bytes()
    for f in sorted((S / "acts/drafts").glob("*.txt")):
        out[f"07-legal/{f.name}"] = f.read_bytes()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--password", default="", help="DEMO_PASSWORD, if the server has one")
    a = ap.parse_args()
    s = requests.Session()
    if a.password:
        s.auth = ("demo", a.password)
    B = a.base.rstrip("/")
    get = lambda p, **kw: s.get(B + p, timeout=300, **kw)
    post = lambda p, **kw: s.post(B + p, timeout=300, **kw)

    print("== server")
    try:
        st = get("/api/status").json()
    except requests.RequestException as e:
        print(f"  cannot reach {B}: {e}\n  start it first: python run.py")
        return 2
    mock = st["llm"]["provider"] == "mock"
    check("status", True, f"model {st['llm']['provider']}:{st['llm']['model']}, OCR {'on' if st.get('ocr') else 'off'}")
    check("OCR (tesseract) available", bool(st.get("ocr")), "brew install tesseract", soft=True)
    check("reset", post("/api/reset").json().get("ok") is True)

    print("== test files")
    fixtures = load_fixtures()
    names = list(fixtures)
    rd = lambda n: fixtures[n]
    check("fixtures found in samples/", len(fixtures) > 30, f"{len(fixtures)} files")
    check("nothing is pre-loaded", not get("/api/applications").json()["applications"] and not get("/api/meetings").json()["meetings"]
          and not get("/api/legal/drafts").json()["drafts"] and not get("/api/photos/inbox").json()["claims"])
    check("no example or sample-pack endpoints", get("/api/samples.zip").status_code == 404 and post("/api/examples/A").status_code in (404, 405))

    print("== 01 · 02 documents → certificate (uploaded)")
    slot_of = lambda f: "id_card" if re.match(r"(id_card|electricity_bill)", f) else \
        "driving_licence" if f.startswith("driving_licence") else "vehicle_registration"
    outcome = {}
    for folder in ("A-clean", "B-plate-typo", "C-wrong-file"):
        base = f"01-02-documents/{folder}/"
        files = {}
        for n in sorted(x for x in names if x.startswith(base) and x.endswith(".pdf")):
            r = post("/api/upload", params={"filename": n.split("/")[-1]}, data=rd(n))
            files[slot_of(n.split("/")[-1])] = r.json()["token"]
        pf = post("/api/prefill", json={"files": files}).json()
        readme = rd(base + "README.txt").decode()
        form = dict(re.findall(r"^\s{2}(\w+): (.+)$", readme, re.M))      # what the applicant types, from the README
        r = post("/api/applications/new", json={"files": files, "form": form, "policy_start": form["policy_start"]}).json()
        outcome[folder] = (r["case_id"], r["decision"]["outcome"], pf)
    apps = {x["id"]: x for x in get("/api/applications").json()["applications"]}
    a_id, b_id, c_id = (outcome[k][0] for k in ("A-clean", "B-plate-typo", "C-wrong-file"))
    check("form prefilled from the documents (A: all fields found)", all(v for v in outcome["A-clean"][2]["form"].values()))
    check("A accepted, certificate issued automatically", outcome["A-clean"][1] == "ACCEPTED" and bool(apps[a_id].get("certificate")),
          f"{outcome['A-clean'][1]}, {apps[a_id].get('certificate')}")
    check("B routed to operator", outcome["B-plate-typo"][1] == "OPERATOR_REVIEW")
    check("C routed to operator", outcome["C-wrong-file"][1] == "OPERATOR_REVIEW")
    c = get(f"/api/applications/{c_id}").json()
    check("C: wrong document flagged (R-DOC-01)", any(f["rule_id"] == "R-DOC-01" for f in c["findings"]))
    check("C: certificate blocked", not c["certificate"]["ready"])
    b = get(f"/api/applications/{b_id}").json()
    check("B: plate mismatch found (form 10-NH-482 vs registration 10-NH-428)",
          any(f["rule_id"] == "R-FORM-03" for f in b["findings"]) or any("482" in json.dumps(f) for f in b["findings"]),
          ", ".join(sorted({f["rule_id"] for f in b["findings"]})))

    print("== 03 duplicate photos (uploaded as new claims)")
    lines = rd("03-duplicate-photos/README.txt").decode().splitlines()
    expect = {"CLM-2026-5501_1.jpg": "P-DUP-01", "CLM-2026-5502_1.jpg": "P-DUP-02", "CLM-2026-5503_1.jpg": None,
              "CLM-2026-5504_1.jpg": None, "CLM-2026-5505_1.jpg": "P-DUP-02"}
    claims = {}
    for fn, rule in expect.items():
        plate = next(re.match(rf"{re.escape(fn)}: plate (\S+)", l).group(1) for l in lines if l.startswith(fn))
        cid = post("/api/photos/upload", params={"filename": fn, "plate": plate}, data=rd("03-duplicate-photos/" + fn)).json()["claim_id"]
        claims[fn] = cid
        d = post(f"/api/photos/claims/{cid}/check").json()
        got = sorted({f["rule_id"] for f in d["findings"]})
        check(f"{fn} → {rule or 'no match'}", got == ([rule] if rule else []), ", ".join(got) or "no match")
    # the live loop: archive a claim, then upload a mirrored copy of its photo
    aid = claims["CLM-2026-5503_1.jpg"]
    check("add a claim to the archive", post(f"/api/photos/claims/{aid}/archive").json().get("archive_size") == 43)
    im = Image.open(io.BytesIO(rd("03-duplicate-photos/CLM-2026-5503_1.jpg"))).transpose(Image.FLIP_LEFT_RIGHT)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
    cid = post("/api/photos/upload", params={"filename": "mirrored.jpg", "plate": "00-ZZ-000"}, data=buf.getvalue()).json()["claim_id"]
    d = post(f"/api/photos/claims/{cid}/check").json()
    m = d["result"]["photos"][0]["match"]
    check("mirrored copy of the just-archived photo is caught", bool(m) and m["mirrored"] and m["claim"]["claim_id"] == aid,
          m and f"{m['inliers']} keypoints vs {m['claim']['claim_id']}")

    print("== 04 damage grouping (uploaded batch)")
    up = [n for n in names if n.startswith("04-damage-photos/") and n.endswith(".jpg")]
    first = None
    for n in up:
        r = post("/api/photos/upload", params={"filename": n.split("/")[-1], "plate": "", "claim": first or ""}, data=rd(n)).json()
        first = first or r["claim_id"]
    post("/api/photos/batch")
    for _ in range(600):
        r = get("/api/photos/report").json()
        if not r["job"]["running"]:
            break
        time.sleep(1)
    check("every photo analysed (archive + uploads)", r["analysed"] == r["total"] and r["total"] >= 42 + len(up), f"{r['analysed']}/{r['total']}")
    check("uploaded batch appears as a vehicle", any(v["claim_id"] == first and v["uploaded"] for v in r["vehicles"]))
    acc = r["accuracy"]
    check("[mock] accuracy vs labels 100%", acc.get("side") == 1.0, f"side {acc.get('side')}, severity {acc.get('severity')}, "
          f"parts {acc.get('parts')}", soft=not mock)

    print("== 05 ITSM chatbot & agent")
    x = post("/api/itsm/chat", json={"text": "Salam. Forma 4 lazımdır, zərərvuran DQN 77BZ861."}).json()
    check("Forma 4: bot asks for the missing fields", x["status"] == "open", x["messages"][-1]["text"])
    x = post("/api/itsm/chat", json={"session": x["id"], "text": "75BG855, 12.09.2026"}).json()
    f = x["messages"][-1].get("file")
    check("Forma 4: ZIP returned for the slide-19 example", bool(f), f and f["case"])
    if f:
        zz = get(f["href"])
        check("ZIP downloads", zz.status_code == 200 and zz.content[:2] == b"PK", f"{len(zz.content)} bytes")
    x = post("/api/itsm/chat", json={"text": "Forma 4: zərərvuran 79ZU506, zərərçəkən 42EH123, 09.08.2026"}).json()
    check("Forma 4 with a damaged file → IT ticket, not sent", x["status"] == "handed_off" and "file" not in x["messages"][-1])
    x = post("/api/itsm/chat", json={"text": "How do I change the plate on a contract?"}).json()
    m = x["messages"][-1]
    check("English question → KB answer in English", (m.get("source") or {}).get("id") == "KB-02" and m["text"].startswith("On the"),
          (m.get("source") or {}).get("id", "no source"))
    x = post("/api/itsm/chat", json={"text": "DƏİS-də polis sorğusu göndərəndə 504 Gateway Timeout çıxır"}).json()
    check("System error → IT L2", x["category"] == "system" and x["status"] == "handed_off", x["category"])

    def replay():
        post("/api/itsm/replay")
        for _ in range(1200):
            rr = get("/api/itsm/report").json()
            if not rr["job"]["running"]:
                return rr
            time.sleep(1)
        return rr

    r = replay()
    f4 = r["forma4"]
    check("built-in history: Forma 4 replay 44 / 12 / 3 (slide 19)", (f4["found"], f4["not_found"], f4["broken"]) == (44, 12, 3),
          f"{f4['found']} / {f4['not_found']} / {f4['broken']}")
    check("[mock] classification accuracy", (r.get("accuracy") or 0) >= 0.99, str(r.get("accuracy")), soft=not mock)
    rc = get("/api/itsm/agent/recurring").json()["clusters"]
    check("recurring incident: 11 × DƏİS 504", bool(rc) and rc[0]["tickets"] == 11, rc and f"{rc[0]['tickets']} tickets")
    # a pasted thread
    raw = rd("05-itsm/thread-dais-504.txt").decode().split("\n", 1)
    t = post("/api/itsm/agent/threads", json={"subject": raw[0], "text": raw[1]}).json()
    check("pasted thread parsed (12 messages)", t.get("messages") == 12, str(t))
    sm = get(f"/api/itsm/agent/summary/{t['id']}").json()
    check("thread summary: every point grounded in a message", all(p["grounded"] for p in sm["summary"]["points"]),
          f"{len(sm['summary']['points'])} points")
    # an uploaded ticket export replaces the history
    u = post("/api/itsm/tickets", params={"filename": "short.csv"}, data=rd("05-itsm/tickets-export-short.csv")).json()
    check("ticket export uploaded", u.get("tickets", 0) >= 60 and u.get("labelled") == u.get("tickets"), str(u))
    r = replay()
    check("replay runs over the uploaded export", r["source"] == "upload" and r["classified"] == r["tickets"], f"{r['classified']}/{r['tickets']}")
    check("[mock] accuracy on the uploaded export", (r.get("accuracy") or 0) >= 0.9, str(r.get("accuracy")), soft=not mock)
    nolabel = post("/api/itsm/tickets", params={"filename": "n.csv"},
                   data="subject,body\nForma 4 lazım,zərərvuran 77BZ861\nDƏİS 504,gateway timeout\nplate change,how to change\n"
                        "etibarnamə tapılmadı,xəta\nmarka dəyişdirmək,make\n".encode()).json()
    r = replay()
    check("export without categories: no accuracy claimed", nolabel.get("labelled") == 0 and r.get("accuracy") is None)
    bad = post("/api/itsm/tickets", params={"filename": "x.csv"}, data=b"nothing useful")
    check("unusable file is refused with a message", bad.status_code == 400 and "error" in bad.json())
    post("/api/itsm/tickets/builtin")

    print("== 06 MeetLog (uploaded transcripts)")
    mid = {}
    for n in sorted(x for x in names if x.startswith("06-meetings/") and x.endswith(".vtt")):
        r = post("/api/meetings/upload", params={"filename": n.split("/")[-1]}, data=rd(n))
        mid[n.split("/")[-1]] = r.json()["id"]
    d = post(f"/api/meetings/{mid['document-ai-pilot-steering.vtt']}/draft").json()
    flags = [c for c in d["meeting"]["checks"] if c["result"] != "pass"]
    check("[mock] steering meeting: no flags", not flags, f"{len(flags)} flag(s)", soft=not mock)
    d = post(f"/api/meetings/{mid['claims-backlog-weekly.vtt']}/draft").json()
    got = {(c["rule_id"], c["result"]) for c in d["meeting"]["checks"] if c["result"] != "pass"}
    check("claims meeting: M-01 warn, M-03 fail, M-04 warn", {("M-01", "warn"), ("M-03", "fail"), ("M-04", "warn")} <= got,
          ", ".join(f"{r} {x}" for r, x in sorted(got)), soft=not mock)
    e = get(f"/api/meetings/{mid['claims-backlog-weekly.vtt']}/export.pdf")
    check("export before approval is refused", e.status_code == 409)
    check("a file that is not a transcript is refused", post("/api/meetings/upload", params={"filename": "x.txt"}, data=b"hello").status_code == 400)

    print("== 07 legal acts (uploaded drafts)")
    ids = {}
    for n in sorted(x for x in names if x.startswith("07-legal/") and x.endswith(".txt") and "README" not in x):
        ids[n.split("/")[-1]] = post("/api/legal/drafts", json={"text": rd(n).decode()}).json()["id"]
    d = post(f"/api/legal/{ids['draft-decision-47.txt']}/analyse").json()
    got = sorted(f["rule_id"] + " " + f["evidence"][0].get("clause", "") for f in d["findings"])
    check("Draft Decision No. 47: 3.1, 3.2 conflicts + repealed reference in 5.1",
          got == ["L-CONF-01 3.1", "L-CONF-01 3.2", "L-REF-01 5.1"], "; ".join(got))
    c32 = next((c for c in d["result"]["conflicts"] if c["clause"] == "3.2"), {})
    check("3.2: 30 → 15 working days from Decision No. 12 §4.1", c32.get("new") == "15 working days" and c32.get("source") == "D-12 §4.1")
    d = post(f"/api/legal/{ids['draft-rule-cm-03.txt']}/analyse").json()
    check("Draft Rule CM-03: 2 conflicts (12% cap, 30 calendar days)", len(d["findings"]) == 2, str(len(d["findings"])))
    check("text without numbered clauses is refused", post("/api/legal/drafts", json={"text": "just a sentence"}).status_code == 400)

    print("== operations")
    reg = get("/api/registry").json()
    check("operator queue has findings from all cases", reg["summary"]["open"] > 0, f"{reg['summary']['open']} open")
    au = get("/api/audit").json()
    au = au if isinstance(au, list) else au.get("audit") or au.get("entries") or []
    check("audit trail recorded", len(au) > 0, f"{len(au)} entries")

    print()
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: " + "; ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
