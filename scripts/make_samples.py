"""Generate the synthetic demo data set for use cases 01-02 (documents -> insurance certificate).

Everything here is invented: the issuing country is ICAO's specimen "Utopia" (UTO),
people, vehicles and numbers are fictional, and every document carries a
SYNTHETIC SPECIMEN watermark. Plate, VIN and PIN formats follow the shapes used in
the use-case deck. Run from the project root:

    python scripts/make_samples.py
"""
from __future__ import annotations

import io
import json
import random
import shutil
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402

from app.mrz import build_td1  # noqa: E402

OUT = ROOT / "samples"
CARD = (130 * mm, 90 * mm)
REG = (148 * mm, 105 * mm)


def watermark(c, w, h):
    """Watermark drawn as an image, so it stays out of the text layer."""
    W, H = int(w * 3), int(h * 3)
    text = "SYNTHETIC SPECIMEN"
    fs = 10
    while True:
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", fs)
        except OSError:
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", fs)
            except OSError:
                font = ImageFont.load_default()
                break
        if font.getlength(text) > 0.7 * W:
            break
        fs += 4
    txt = Image.new("RGBA", (W, H), (255, 255, 255, 0))
    ImageDraw.Draw(txt).text((W / 2, H / 2), text, font=font, fill=(210, 210, 210, 255), anchor="mm")
    txt = txt.rotate(20, resample=Image.BICUBIC)
    buf = io.BytesIO()
    txt.save(buf, "PNG")
    buf.seek(0)
    c.drawImage(ImageReader(buf), 0, 0, w, h, mask="auto")


def _photo(c, x, y, w, h):
    """Grey silhouette instead of a face; no text, so it stays out of the text layer."""
    c.setFillColorRGB(0.88, 0.9, 0.93)
    c.rect(x, y, w, h, fill=1, stroke=0)
    c.setFillColorRGB(0.7, 0.74, 0.8)
    c.circle(x + w / 2, y + h * 0.62, w * 0.22, fill=1, stroke=0)
    c.ellipse(x + w * 0.15, y, x + w * 0.85, y + h * 0.42, fill=1, stroke=0)
    c.setFillColorRGB(0, 0, 0)


def _fields(c, x, y, rows, step=6.4 * mm):
    for label, value in rows:
        c.setFont("Helvetica", 5.8)
        c.drawString(x, y, label)
        c.setFont("Helvetica-Bold", 8)
        c.drawString(x, y - 3.1 * mm, value)
        y -= step


def _band(c, w, h, title, rgb):
    c.setFillColorRGB(*rgb)
    c.rect(0, h - 11 * mm, w, 11 * mm, fill=1, stroke=0)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(6 * mm, h - 7 * mm, f"REPUBLIC OF UTOPIA  /  {title}")
    c.setFillColorRGB(0, 0, 0)


def id_card(path: Path, *, surname, given, number, pin, dob: date, sex, expiry: date):
    w, h = CARD
    c = canvas.Canvas(str(path), pagesize=CARD)
    c.setTitle("Identity card")
    c.setProducer("UTO Civil Registry Imaging 2.4")
    watermark(c, w, h)
    _band(c, w, h, "IDENTITY CARD", (0.12, 0.31, 0.47))
    _photo(c, 6 * mm, h - 52 * mm, 28 * mm, 36 * mm)
    _fields(c, 40 * mm, h - 16 * mm, [
        ("Surname", surname), ("Given names", given), ("Sex", sex), ("Nationality", "UTOPIAN"),
        ("Date of birth", dob.strftime("%d.%m.%Y")), ("Date of expiry", expiry.strftime("%d.%m.%Y")),
        ("Document No.", number), ("Personal No.", pin)])
    l1, l2, l3 = build_td1(country="UTO", surname=surname, given_names=given.replace(" ", "<"), number=number,
                           personal_number=pin, nationality="UTO", dob=dob, sex=sex, expiry=expiry)
    c.setFont("Courier-Bold", 10)
    for i, ln in enumerate((l1, l2, l3)):
        c.drawString(6 * mm, (15 - i * 4.6) * mm, ln)
    c.showPage()
    c.save()


def driving_licence(path: Path, *, surname, given, dob: date, issued: date, expiry: date, number, categories):
    w, h = CARD
    c = canvas.Canvas(str(path), pagesize=CARD)
    c.setTitle("Driving licence")
    c.setProducer("UTO Road Police Licensing 5.0")
    watermark(c, w, h)
    _band(c, w, h, "DRIVING LICENCE", (0.62, 0.17, 0.2))
    _photo(c, 6 * mm, h - 52 * mm, 28 * mm, 36 * mm)
    _fields(c, 40 * mm, h - 16 * mm, [
        ("1. Surname", surname), ("2. Given names", given), ("3. Date of birth", dob.strftime("%d.%m.%Y")),
        ("4a. Date of issue", issued.strftime("%d.%m.%Y")), ("4b. Date of expiry", expiry.strftime("%d.%m.%Y")),
        ("4c. Issued by", "UTO ROAD POLICE"), ("5. Licence No.", number), ("9. Categories", ", ".join(categories))],
        step=7.6 * mm)
    c.showPage()
    c.save()


def vehicle_registration(path: Path, *, number, plate, vin, make_model, year, colour, category, owner, owner_pin):
    w, h = REG
    c = canvas.Canvas(str(path), pagesize=REG)
    c.setTitle("Vehicle registration certificate")
    c.setProducer("UTO Vehicle Registry 3.7")
    watermark(c, w, h)
    _band(c, w, h, "VEHICLE REGISTRATION CERTIFICATE", (0.15, 0.42, 0.3))
    y = h - 22 * mm
    for label, value in [("Certificate No.", number), ("Registration plate", plate), ("VIN", vin),
                         ("Make / model", make_model), ("Year of manufacture", str(year)), ("Colour", colour),
                         ("Vehicle category", category), ("Owner", owner), ("Owner personal No.", owner_pin)]:
        c.setFont("Helvetica", 8.5)
        c.drawString(8 * mm, y, label)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(58 * mm, y, value)
        y -= 8.2 * mm
    c.showPage()
    c.save()


def utility_bill(path: Path, *, name):
    w, h = A4
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle("Electricity bill")
    c.setProducer("CityPower Billing")
    watermark(c, w, h)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(25 * mm, h - 30 * mm, "CityPower Utopia - Electricity bill")
    c.setFont("Helvetica", 10)
    rows = [f"Customer: {name}", "Account: 4471-0093-12", "Billing period: 01.11.2026 - 30.11.2026",
            "Consumption: 312 kWh", "Amount due: 61.40", "Due date: 20.12.2026"]
    for i, r in enumerate(rows):
        c.drawString(25 * mm, h - (45 + i * 7) * mm, r)
    c.showPage()
    c.save()


def scan_of(src: Path, dst: Path, angle=0.6, seed=7):
    """Turn a vector PDF into an image-only 'scan' (no text layer): rotation, noise, blur, JPEG."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(src))
    page = pdf[0]
    w_pt, h_pt = page.get_size()
    img = page.render(scale=300 / 72).to_pil().convert("L")
    page.close()
    pdf.close()
    img = img.rotate(angle, expand=True, fillcolor=245)
    rnd = random.Random(seed)
    px = img.load()
    for _ in range(img.width * img.height // 60):
        x, y = rnd.randrange(img.width), rnd.randrange(img.height)
        px[x, y] = max(0, min(255, px[x, y] + rnd.randint(-60, 60)))
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    buf.seek(0)
    c = canvas.Canvas(str(dst), pagesize=(w_pt, h_pt))
    c.setProducer("ScanStation 2 (TWAIN)")
    c.drawImage(ImageReader(buf), 0, 0, w_pt, h_pt)
    c.showPage()
    c.save()


DOCS = {"id_card": "id_card.pdf", "driving_licence": "driving_licence.pdf",
        "vehicle_registration": "vehicle_registration.pdf"}


def write_case(folder: Path, app: dict):
    (folder / "application.json").write_text(json.dumps(app, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)

    # ---- A: clean - everything matches, certificate issued straight through
    a = OUT / "case-A"
    a.mkdir(parents=True)
    id_card(a / "id_card.pdf", surname="MAMMADOV", given="ELMAR", number="AA4815162", pin="5ZK7P2Q",
            dob=date(1987, 6, 20), sex="M", expiry=date(2031, 4, 11))
    driving_licence(a / "driving_licence.pdf", surname="MAMMADOV", given="ELMAR", dob=date(1987, 6, 20),
                    issued=date(2019, 3, 14), expiry=date(2029, 3, 13), number="BB731394",
                    categories=["B1", "B", "C1", "C"])
    vehicle_registration(a / "vehicle_registration.pdf", number="AB931997", plate="99-DJ-997",
                         vin="WDB2100611A955614", make_model="MERCEDES-BENZ E240", year=2001, colour="SILVER",
                         category="B", owner="MAMMADOV ELMAR", owner_pin="5ZK7P2Q")
    write_case(a, {
        "case_id": "A", "title": "Clean application", "submitted_at": "2026-12-05", "policy_start": "2026-12-10",
        "story": "Three born-digital documents; the form matches them. Expected: certificate issued "
                 "straight through, no operator.",
        "form": {"policyholder_name": "ELMAR MAMMADOV", "personal_number": "5ZK7P2Q", "date_of_birth": "1987-06-20",
                 "plate_number": "99-DJ-997", "registration_number": "AB931997", "licence_number": "BB731394"},
        "documents": DOCS})

    # ---- B: typo in the plate + car registered to someone else; licence is a scan
    b = OUT / "case-B"
    b.mkdir(parents=True)
    id_card(b / "id_card.pdf", surname="HUSEYNOVA", given="NARGIZ", number="AA5023877", pin="7RM2K4D",
            dob=date(1991, 2, 8), sex="F", expiry=date(2030, 9, 1))
    tmp = b / "_licence_digital.pdf"
    driving_licence(tmp, surname="HUSEYNOVA", given="NARGIZ", dob=date(1991, 2, 8), issued=date(2015, 7, 22),
                    expiry=date(2027, 7, 21), number="BC204518", categories=["B"])
    scan_of(tmp, b / "driving_licence_scan.pdf")
    tmp.unlink()
    vehicle_registration(b / "vehicle_registration.pdf", number="AC550134", plate="10-NH-428",
                         vin="JTDBR32E520123456", make_model="TOYOTA COROLLA", year=2018, colour="WHITE",
                         category="B", owner="HUSEYNOV RASHAD", owner_pin="3QX8N1L")
    write_case(b, {
        "case_id": "B", "title": "Plate typo, car owned by someone else", "submitted_at": "2026-12-06",
        "policy_start": "2026-12-12",
        "story": "The applicant swapped two digits of the plate in the form (482 instead of 428); the car is "
                 "registered to another person; the licence was uploaded as a scan. Expected: routed to an "
                 "operator with 1 mismatch and 1 warning; the certificate uses the registration's plate.",
        "form": {"policyholder_name": "NARGIZ HUSEYNOVA", "personal_number": "7RM2K4D", "date_of_birth": "1991-02-08",
                 "plate_number": "10-NH-482", "registration_number": "AC550134", "licence_number": "BC204518"},
        "documents": {"id_card": "id_card.pdf", "driving_licence": "driving_licence_scan.pdf",
                      "vehicle_registration": "vehicle_registration.pdf"}})

    # ---- C: wrong file in the ID slot + truck with a car-only licence
    cc = OUT / "case-C"
    cc.mkdir(parents=True)
    utility_bill(cc / "electricity_bill.pdf", name="TURAL ALIYEV")
    driving_licence(cc / "driving_licence.pdf", surname="ALIYEV", given="TURAL", dob=date(1979, 11, 30),
                    issued=date(2012, 5, 5), expiry=date(2032, 5, 4), number="BD118842", categories=["B"])
    vehicle_registration(cc / "vehicle_registration.pdf", number="AD771209", plate="90-TA-315",
                         vin="WMAH05ZZ17M012345", make_model="MAN TGL 8.180", year=2007, colour="BLUE",
                         category="C", owner="ALIYEV TURAL", owner_pin="2HT5W9B")
    write_case(cc, {
        "case_id": "C", "title": "Wrong file uploaded, licence does not cover a truck", "submitted_at": "2026-12-07",
        "policy_start": "2026-12-15",
        "story": "An electricity bill was uploaded where the ID card was requested, and the vehicle is a "
                 "category C truck while the licence covers only B. Expected: operator review; the certificate "
                 "cannot be issued until the applicant sends the right documents.",
        "form": {"policyholder_name": "TURAL ALIYEV", "personal_number": "2HT5W9B", "date_of_birth": "1979-11-30",
                 "plate_number": "90-TA-315", "registration_number": "AD771209", "licence_number": "BD118842"},
        "documents": {"id_card": "electricity_bill.pdf", "driving_licence": "driving_licence.pdf",
                      "vehicle_registration": "vehicle_registration.pdf"}})
    print("samples written to", OUT)


if __name__ == "__main__":
    main()
