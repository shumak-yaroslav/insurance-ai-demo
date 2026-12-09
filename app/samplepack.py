"""The downloadable sample pack: synthetic files the presenter uploads during the demo.

Nothing here is listed in the app as a ready-made case. The pack is rebuilt from samples/ on each request, with a
README per folder that says what each file shows and what to expect.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile

from . import config

S = config.SAMPLES_DIR

README = """Sample pack - synthetic data only

Upload these files in the app instead of using ready-made cases. Each folder matches one use case.

01-02-documents   three documents per applicant; upload them under + New application
03-duplicate-photos   new-claim photos; upload under 03 > New claim, then check against the archive
04-damage-photos   a batch of incident photos; upload under 04 > Upload photos
05-itsm           ticket export (CSV), a ticket thread to paste, and example chat messages
06-meetings       Teams/Zoom transcripts (.vtt); upload under 06
07-legal          draft acts; paste or upload under 07

Offline mode ("mock") recognises only these files. With a real model any similar file works.
"""

CASES = {
    "A": ("A-clean", "Everything matches. Expected: accepted, certificate issued without an operator."),
    "B": ("B-plate-typo", "The form has the plate 10-NH-482 but the registration says 10-NH-428; the car belongs to "
                          "someone else; the licence is a scan. Expected: sent to an operator with 1 mismatch and 1 "
                          "warning; the certificate uses the plate from the registration."),
    "C": ("C-wrong-file", "An electricity bill instead of the ID card, and a truck on a category-B licence. Expected: "
                          "sent to an operator, certificate blocked."),
}

PHOTO_NOTES = {
    "CLM-2026-5501_1.jpg": "mirrored and cropped copy of a photo from another vehicle's 2024 claim, EXIF stripped",
    "CLM-2026-5502_1.jpg": "re-saved copy of this vehicle's own earlier photo",
    "CLM-2026-5503_1.jpg": "a different black car on a similar background: must NOT match",
    "CLM-2026-5504_1.jpg": "another look-alike: must NOT match",
    "CLM-2026-5505_1.jpg": "close-up of an archived photo of the same vehicle",
}


def _case_readme(cid: str, note: str) -> str:
    app = json.loads((S / f"case-{cid}" / "application.json").read_text(encoding="utf-8"))
    f = app["form"]
    return (f"{app['title']}\n\n{note}\n\nForm values (the form is filled from the documents; compare):\n"
            + "".join(f"  {k}: {v}\n" for k, v in f.items()) + f"  policy_start: {app['policy_start']}\n"
            "\nNote: uploading the same file twice raises 'document already used in another application' - expected.\n")


def _tickets_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "created", "insurer", "subject", "body", "category", "resolved_minutes"])
    for t in rows:
        w.writerow([t["id"], t["created"], t["insurer"], t["subject"], t["body"], t["category"], t["resolved_minutes"]])
    return buf.getvalue()


def tickets_csv_short() -> str:
    return _tickets_csv(json.loads((S / "itsm/tickets.json").read_text(encoding="utf-8"))[::6])


def thread_text() -> str:
    th = next(t for t in json.loads((S / "itsm/tickets.json").read_text(encoding="utf-8")) if t.get("thread"))
    return f"{th['subject']}\n" + "".join(f"[{m['at']}] {m['who']}: {m['text']}\n" for m in th["thread"])


def build() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", README)
        for cid, (folder, note) in CASES.items():
            src = S / f"case-{cid}"
            for f in sorted(src.glob("*.pdf")):
                z.write(f, f"01-02-documents/{folder}/{f.name}")
            z.writestr(f"01-02-documents/{folder}/README.txt", _case_readme(cid, note))
        claims = json.loads((S / "photos/inbox/claims.json").read_text(encoding="utf-8"))
        lines = ["Create a new claim in 03 with the plate below, add the photo, then check it against the archive.\n"]
        for c in claims:
            for p in c["photos"]:
                z.write(S / "photos/inbox" / p, f"03-duplicate-photos/{p}")
                lines.append(f"{p}: plate {c['plate']} | claim {c['claim_id']}: {PHOTO_NOTES.get(p, c['story'])}\n")
        lines.append("\nTo show the live loop: add a claim to the archive, then upload a mirrored copy of its photo.\n")
        z.writestr("03-duplicate-photos/README.txt", "".join(lines))
        arch = json.loads((S / "photos/archive/claims.json").read_text(encoding="utf-8"))
        for c in arch[:4]:
            for p in c["photos"]:
                z.write(S / "photos/archive" / p, f"04-damage-photos/{p}")
        z.writestr("04-damage-photos/README.txt", "Upload all photos in this folder as one batch (4 vehicles). The report "
                   "groups them per vehicle by side, parts and severity.\n")
        tk = json.loads((S / "itsm/tickets.json").read_text(encoding="utf-8"))
        z.writestr("05-itsm/tickets-export-full.csv", _tickets_csv(tk))
        z.writestr("05-itsm/tickets-export-short.csv", _tickets_csv(tk[::6]))
        th = next(t for t in tk if t.get("thread"))
        z.writestr("05-itsm/thread-dais-504.txt", f"{th['subject']}\n" + "".join(
            f"[{m['at']}] {m['who']}: {m['text']}\n" for m in th["thread"]))
        z.writestr("05-itsm/README.txt", """Tickets: upload a CSV or JSON export under Tickets & KPIs > Upload ticket export. Columns: id, created,
insurer, subject, body, category (optional ground truth), resolved_minutes (optional). The short file (67 rows) is quick and
cheap with a real model; the full file has 397 rows.

Thread: paste thread-dais-504.txt under AI agent > Paste a ticket thread.

Chatbot messages to try:
  Zərərvuran 77BZ861, zərərçəkən 75BG855, hadisə 12.09.2026 - Forma 4 lazımdır
  Zərərvuran 79ZU506, zərərçəkən 42EH123, hadisə 09.08.2026 - Forma 4   (the archived file is damaged)
  How do I change the plate on a policy?
  DƏİS 504 Gateway Timeout
""")
        for f in sorted((S / "meetings").glob("*.vtt")):
            z.write(f, f"06-meetings/{f.name}")
        z.writestr("06-meetings/README.txt", "document-ai-pilot-steering.vtt: clean protocol, no flags.\n"
                   "claims-backlog-weekly.vtt: no recording notice (M-01), an owner who was absent (M-03), a task "
                   "without a deadline (M-04).\n")
        for f in sorted((S / "acts/drafts").glob("*.txt")):
            z.write(f, f"07-legal/{f.name}")
        z.writestr("07-legal/README.txt", "draft-decision-47.txt: 30 working days vs 15 (clause 3.2), AZN 1,500 vs 2,000 "
                   "(3.1), reference to a repealed act (5.1).\ndraft-rule-cm-03.txt: commission 12% above a 10% cap, "
                   "30 calendar days vs 15 working days.\nFirst line is the title, clauses are numbered.\n")
    return buf.getvalue()
