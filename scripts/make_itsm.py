"""Synthetic ITSM data for UC 05: 400 historical tickets, a knowledge base and a Forma 4 archive.

    python scripts/make_itsm.py

Category shares follow slide 19 (Forma 4 57%, contract & vehicle 14%, ...). Everything is invented:
insurers, plates, case numbers and people. Forma 4 PDFs carry a SYNTHETIC SPECIMEN watermark.
"""
from __future__ import annotations

import io
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parent.parent / "samples" / "itsm"
rnd = random.Random(2026)

INSURERS = ["Atlas Sığorta", "Qala Sığorta", "Mega Sığorta", "Pasha-Demo Sığorta", "Xəzər Sığorta", "Ultra Sığorta",
            "Günəş Sığorta", "Nova Sığorta"]
PEOPLE = ["Aysel M.", "Rauf H.", "Leyla Q.", "Orxan S.", "Nigar A.", "Tural B.", "Sevinc K.", "Kamran İ."]
ENGINEERS = ["R. Əliyev (IT L2)", "N. Hüseynova (IT L2)", "T. Məmmədli (Ops)"]
MAKES = [("Toyota", "Prius"), ("Hyundai", "Elantra"), ("Kia", "K5"), ("BYD", "Song Plus"), ("Chery", "Tiggo 7"),
         ("Lada", "Vesta"), ("Changan", "UNI-K"), ("Geely", "Monjaro")]
LETTERS = "ABCDEFGHJKLMNPRSTUVXYZ"


def plate():
    return f"{rnd.randint(10, 99)}{rnd.choice(LETTERS)}{rnd.choice(LETTERS)}{rnd.randint(100, 999)}"


def when(start=datetime(2026, 9, 1), days=90):
    d = start + timedelta(days=rnd.randrange(days), hours=rnd.randint(8, 18), minutes=rnd.randrange(60))
    return d.replace(second=0)


# ---------------------------------------------------------------- Forma 4 archive (59 replay requests: 44 / 12 / 3)
def forma4_pdf(f: dict) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, h - 70, "FORMA 4 - Joint accident notice")
    c.setFont("Helvetica", 11)
    rows = [("Case No.", f["case"]), ("Accident date", f["date"]), ("At-fault vehicle (plate)", f["at_fault"]),
            ("Injured vehicle (plate)", f["injured"]), ("At-fault insurer", f["insurer"]), ("Registered", f["registered"])]
    y = h - 120
    for k, v in rows:
        c.drawString(50, y, k)
        c.drawString(250, y, v)
        y -= 22
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(50, 60, "Synthetic specimen for a demo. Not a real accident record.")
    c.saveState()
    c.setFont("Helvetica-Bold", 54)
    c.setFillGray(0.88)
    c.translate(w / 2, h / 2)
    c.rotate(35)
    c.drawCentredString(0, 0, "SYNTHETIC SPECIMEN")
    c.restoreState()
    c.save()
    return buf.getvalue()


def make_forma4():
    folder = OUT / "forma4"
    folder.mkdir(parents=True, exist_ok=True)
    for p in folder.glob("*.pdf"):
        p.unlink()
    forms, requests = [], []
    for i in range(70):   # archive: 70 forms; 47 of them are asked for (44 fine + 3 broken files)
        d = when(datetime(2026, 6, 1), 120)
        f = {"case": f"CCL-Z-{20180 + i}/2026", "at_fault": plate(), "injured": plate(), "date": d.date().isoformat(),
             "insurer": rnd.choice(INSURERS), "registered": (d + timedelta(days=rnd.randint(1, 5))).date().isoformat(),
             "file": f"forma4_{20180 + i}.pdf", "status": "ok"}
        forms.append(f)
    # the slide's example dialogue must resolve
    forms[42].update(at_fault="77BZ861", injured="75BG855", date="2026-09-12", case="CCL-Z-20222/2026", file="forma4_20222.pdf")
    broken = {5, 17, 33}
    for i, f in enumerate(forms):
        pdf = forma4_pdf(f)
        if i in broken:   # truncated upload in the archive: the bot must notice, not send it
            pdf = pdf[:400]
            f["status"] = "broken_in_archive"
        (folder / f["file"]).write_bytes(pdf)
    asked = rnd.sample([i for i in range(70) if i not in broken and i != 42], 43) + [42] + sorted(broken)
    for i in asked:
        requests.append((forms[i]["at_fault"], forms[i]["injured"], forms[i]["date"]))
    for _ in range(12):   # not in the archive
        requests.append((plate(), plate(), when(datetime(2026, 6, 1), 120).date().isoformat()))
    for f in forms:
        f.pop("status")   # the index does not know a file is broken; the bot finds out when it opens it
    (folder / "index.json").write_text(json.dumps(forms, indent=1, ensure_ascii=False), encoding="utf-8")
    return requests


# ---------------------------------------------------------------- tickets
def fmt_date_az(iso):
    y, m, d = iso.split("-")
    return f"{d}.{m}.{y}"


def make_tickets(full_requests):
    tickets = []

    def add(cat, subject, body, resolution, minutes, created=None, thread=None, label_note=None):
        created = created or when()
        t = {"id": f"ITSM-{26000 + len(tickets) + 1}", "created": created.isoformat(timespec="minutes"),
             "insurer": rnd.choice(INSURERS), "requester": rnd.choice(PEOPLE), "subject": subject, "body": body,
             "category": cat, "resolution": resolution, "resolved_minutes": minutes,
             "assignee": rnd.choice(ENGINEERS) if cat in ("system", "users_letters") else "Service desk"}
        if thread:
            t["thread"] = thread
        tickets.append(t)
        return t

    # Forma 4: 228 tickets; 59 carry all three fields, the rest need a question back
    for a, b, d in full_requests:
        variant = rnd.randrange(3)
        if variant == 0:
            subj, body = f"Forma 4 lazımdır {a}", f"Salam. Forma 4 lazımdır, zərərvuran DQN {a}, zərərçəkən DQN {b}, hadisə tarixi {fmt_date_az(d)}."
        elif variant == 1:
            subj, body = "Forma 4 sorğusu", f"Zərərvuran {a}, zərərçəkən {b}, {fmt_date_az(d)} tarixli hadisə üzrə forma 4 göndərin."
        else:
            subj, body = f"Forma 4 {a} / {b}", f"Hello, please send Forma 4: at-fault plate {a}, injured plate {b}, accident date {fmt_date_az(d)}."
        add("forma4", subj, body, "Forma 4 göndərildi / axtarıldı", rnd.randint(25, 240))
    for _ in range(228 - len(full_requests)):
        a = plate()
        subj, body = rnd.choice([
            (f"Forma 4 lazımdır", f"Salam. Forma 4 lazımdır, zərərvuran DQN {a}."),
            (f"Forma 4", f"Forma 4 göndərə bilərsiniz? DQN {a}"),
            (f"Forma 4 sorğusu {a}", f"Zərərvuran avtomobil {a}, forma 4 lazımdır, təcili."),
            ("Forma 4 request", f"Need Forma 4 for at-fault vehicle {a}."),
        ])
        add("forma4", subj, body, "Zərərçəkən DQN və tarix soruşuldu, forma göndərildi", rnd.randint(40, 300))

    # contract & vehicle 56
    for _ in range(56):
        k = rnd.randrange(3)
        n = f"MS{rnd.randint(1000000, 9999999)}"
        if k == 0:
            add("contract", "DQN dəyişikliyi", f"Müqavilə {n} üzrə DQN dəyişdirilməlidir: köhnə {plate()}, yeni {plate()}.",
                "KB-02 üzrə dəyişiklik edildi", rnd.randint(30, 180))
        elif k == 1:
            add("contract", "Ünvanda düzəliş", f"Müqavilə {n}: sığortalının ünvanında səhv var, düzəliş edin.",
                "KB-03 üzrə ünvan düzəldildi", rnd.randint(20, 120))
        else:
            add("contract", "Müddətə görə ləğv", f"Müqavilə {n} müddətə görə ləğv edilməlidir, sistem icazə vermir.",
                "KB-04: ləğv səbəbi 'müddət' seçilməlidir", rnd.randint(30, 200))
    # make / model 32
    for _ in range(32):
        mk, md = rnd.choice(MAKES)
        add("make_model", f"Marka model əlavə: {mk} {md}", f"Siyahıda {mk} {md} yoxdur, əlavə edin. VIN sənədi əlavə olunub.",
            "KB-05: marka/model kataloqa əlavə edildi", rnd.randint(60, 600))
    # power of attorney 28
    for _ in range(28):
        add("poa", rnd.choice(["Etibarnamə xətası", "Etibarnamə qeydə alınmır"]),
            f"Etibarnamə nömrəsi {rnd.randint(100000, 999999)} daxil edəndə xəta çıxır: 'etibarnamə tapılmadı'.",
            "KB-06: notariat reyestri ilə yoxlama, 24 saat gözləmə", rnd.randint(30, 240))
    # system & integration 28: two recurring incidents + scattered
    base = datetime(2026, 11, 17, 9, 5)
    gw = []
    for i in range(11):   # DƏİS 504 at the morning peak, three days running
        d = base + timedelta(days=i % 3, minutes=rnd.randint(0, 80))
        gw.append(add("system", rnd.choice(["DƏİS də Xəta", "DƏİS açılmır", "DƏİS 504 xətası"]),
            rnd.choice(["DƏİS-də polis sorğusu göndərəndə 504 Gateway Timeout çıxır.",
                        "Səhər DƏİS işləmir, 504 xətası verir, müqavilə bağlaya bilmirik.",
                        "DƏİS sorğusu cavab vermir: 504 Gateway Timeout."]),
            "Müvəqqəti həll: sorğunu təkrar göndərin", rnd.randint(60, 400), created=d))
    base2 = datetime(2026, 10, 6, 14, 0)
    for i in range(6):
        d = base2 + timedelta(days=i % 2, hours=rnd.randint(-5, 3))
        add("system", "İnteqrasiya xətası: texniki baxış", "Texniki baxış məlumatı inteqrasiyadan gəlmir, sahə boş qalır.",
            "İnteqrasiya xidməti yenidən başladıldı", rnd.randint(120, 600), created=d)
    for _ in range(10):
        add("system", rnd.choice(["Sistem yavaş işləyir", "Çap düyməsi işləmir", "Hesabat yüklənmir"]),
            "Sistemdə problem var, zəhmət olmasa baxın.", "IT tərəfindən həll edildi", rnd.randint(30, 500))
    # one long thread for the agent to summarise
    long_t = min(gw, key=lambda t: t["created"])   # the first 504 ticket
    long_t["thread"] = [
        {"at": "09:12", "who": long_t["requester"], "text": "DƏİS-də polis sorğusu göndərəndə 504 Gateway Timeout çıxır."},
        {"at": "09:20", "who": "Service desk", "text": "Brauzer keşini təmizləyib yenidən cəhd edin."},
        {"at": "09:31", "who": long_t["requester"], "text": "Təmizlədim, yenə 504. Başqa əməkdaşlarda da eynidir."},
        {"at": "09:40", "who": "Service desk", "text": "IT L2-yə ötürülür."},
        {"at": "10:05", "who": "R. Əliyev (IT L2)", "text": "Gateway loglarında polis servisinə sorğular 30 saniyədən sonra kəsilir."},
        {"at": "10:22", "who": "R. Əliyev (IT L2)", "text": "Polis servisi tərəfində cavab müddəti 45 saniyəyə qədər artıb, səhər 09:00-10:30 pik vaxtıdır."},
        {"at": "10:40", "who": long_t["requester"], "text": "Müqavilələr gecikir, nə vaxt düzələcək?"},
        {"at": "11:02", "who": "R. Əliyev (IT L2)", "text": "Müvəqqəti həll: sorğunu 1-2 dəqiqədən sonra təkrar göndərin."},
        {"at": "11:30", "who": "N. Hüseynova (IT L2)", "text": "Gateway timeout 30 saniyədən 60 saniyəyə qaldırılması üçün dəyişiklik sorğusu açıldı: CHG-1182."},
        {"at": "14:10", "who": "N. Hüseynova (IT L2)", "text": "CHG-1182 sabah 08:00-da tətbiq olunacaq, təsdiq gözlənilir."},
        {"at": "16:45", "who": long_t["requester"], "text": "Günortadan sonra işləyir, təşəkkürlər."},
        {"at": "16:50", "who": "Service desk", "text": "Bilet açıq saxlanılır, CHG-1182 tətbiq olunandan sonra bağlanacaq."},
    ]
    # users & letters 16
    for _ in range(16):
        if rnd.random() < 0.5:
            add("users_letters", "Yeni istifadəçinin əlavə edilməsi", f"Yeni əməkdaş {rnd.choice(PEOPLE)} üçün istifadəçi yaradın, rol: agent.",
                "İstifadəçi yaradıldı", rnd.randint(60, 600))
        else:
            add("users_letters", "Məhkəməyə təqdim üçün məktub", "Məhkəməyə təqdim etmək üçün sığorta hadisəsi barədə məktub lazımdır.",
                "Məktub hazırlanıb imzalandı", rnd.randint(600, 4000))
    # STƏ 8
    for _ in range(8):
        add("ste", "STƏ əmsalının hesablanması", f"Sürücü üçün STƏ əmsalı səhv hesablanıb, DQN {plate()}. Yoxlayın.",
            "KB-07: əmsal tarixçəsi yoxlanıldı", rnd.randint(60, 300))
    # ambiguous ones that keyword rules get wrong (labels are the truth)
    add("system", "Forma 4 açılmır", "Forma 4 yükləyəndə sistem xəta verir: fayl açılmır, server error 500.",
        "IT: fayl serveri bərpa edildi", 300)
    add("contract", "Forma 4 üçün müqavilə nömrəsi səhvdir", "Müqavilədə DQN səhv yazılıb, ona görə forma 4 tapılmır. DQN dəyişikliyi lazımdır.",
        "KB-02 üzrə dəyişiklik edildi", 90)
    tickets.sort(key=lambda t: t["created"])
    for i, t in enumerate(tickets):
        t["id"] = f"ITSM-{26001 + i}"
    return tickets


KB = [
    {"id": "KB-01", "category": "forma4", "title": {"az": "Forma 4 sorğusu", "en": "Forma 4 request"},
     "answer": {"az": "Forma 4 üçün zərərvuran DQN, zərərçəkən DQN və hadisə tarixi lazımdır. Bot formanı arxivdən tapıb ZIP faylı göndərir.",
                "en": "A Forma 4 needs the at-fault plate, the injured plate and the accident date. The bot finds the form in the archive and sends a ZIP."}},
    {"id": "KB-02", "category": "contract", "title": {"az": "Müqavilədə DQN dəyişikliyi", "en": "Changing the plate on a contract"},
     "answer": {"az": "Müqavilə kartında 'Əlavə razılaşma' → 'DQN dəyişikliyi' seçin, yeni texniki pasportu əlavə edin və təsdiqə göndərin. Köhnə DQN tarixçədə qalır.",
                "en": "On the contract card choose 'Addendum' → 'Plate change', attach the new registration certificate and submit for approval. The old plate stays in the history."}},
    {"id": "KB-03", "category": "contract", "title": {"az": "Ünvanda düzəliş", "en": "Correcting an address"},
     "answer": {"az": "Sığortalının kartında 'Məlumatı düzəlt' düyməsi ilə ünvanı dəyişin; müqavilə yenidən imzalanmır, dəyişiklik jurnalda qeyd olunur.",
                "en": "Use 'Edit details' on the policyholder card to change the address; the contract is not re-signed and the change is logged."}},
    {"id": "KB-04", "category": "contract", "title": {"az": "Müddətə görə ləğv", "en": "Cancelling a contract at term"},
     "answer": {"az": "Ləğv zamanı səbəb kimi 'Müddətin bitməsi' seçin. Başqa səbəb seçiləndə sistem geri ödəniş hesablayır və ləğvə icazə vermir.",
                "en": "Choose 'End of term' as the cancellation reason. Any other reason triggers a refund calculation and blocks the cancellation."}},
    {"id": "KB-05", "category": "make_model", "title": {"az": "Marka və model əlavə etmək", "en": "Adding a make and model"},
     "answer": {"az": "Kataloqda olmayan marka/model üçün VIN və texniki pasportun surətini göndərin. Kataloq hər iş günü 17:00-da yenilənir.",
                "en": "For a make/model missing from the catalogue send the VIN and a copy of the registration certificate. The catalogue is updated every working day at 17:00."}},
    {"id": "KB-06", "category": "poa", "title": {"az": "Etibarnamə tapılmadı xətası", "en": "'Power of attorney not found' error"},
     "answer": {"az": "Etibarnamə notariat reyestrinə 24 saat ərzində düşür. Nömrəni boşluqsuz daxil edin; 24 saatdan sonra da tapılmırsa, etibarnamənin surətini göndərin.",
                "en": "A power of attorney reaches the notary register within 24 hours. Enter the number without spaces; if it is still not found after 24 hours, send a copy."}},
    {"id": "KB-07", "category": "ste", "title": {"az": "STƏ əmsalının yoxlanması", "en": "Checking the STƏ coefficient"},
     "answer": {"az": "STƏ əmsalı sürücünün son illər üzrə hadisə tarixçəsindən hesablanır. Sürücü kartında 'Əmsal tarixçəsi' bölməsini açın; səhv hadisə varsa, hadisə nömrəsi ilə bilet açın.",
                "en": "The STƏ coefficient comes from the driver's claims history. Open 'Coefficient history' on the driver card; if a claim is wrong, open a ticket with the claim number."}},
]


def write_upload_files(tickets):
    """Files a presenter can upload in the app: a ticket export (CSV) and one ticket thread (text)."""
    import csv

    with (OUT / "tickets-export-short.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "created", "insurer", "subject", "body", "category", "resolved_minutes"])
        for t in tickets[::6]:
            w.writerow([t["id"], t["created"], t["insurer"], t["subject"], t["body"], t["category"], t["resolved_minutes"]])
    th = next(t for t in tickets if t.get("thread"))
    (OUT / "thread-dais-504.txt").write_text(f"{th['subject']}\n" + "".join(
        f"[{m['at']}] {m['who']}: {m['text']}\n" for m in th["thread"]), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    requests = make_forma4()
    tickets = make_tickets(requests)
    (OUT / "tickets.json").write_text(json.dumps(tickets, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "kb.json").write_text(json.dumps(KB, indent=1, ensure_ascii=False), encoding="utf-8")
    write_upload_files(tickets)
    from collections import Counter
    print(len(tickets), Counter(t["category"] for t in tickets))


if __name__ == "__main__":
    main()
