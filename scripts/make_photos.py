"""Generate the synthetic incident-photo set for use cases 03 (duplicates) and 04 (damage grouping).

Drawn, not photographed: every image is a procedurally rendered car with drawn damage,
noise, blur and JPEG compression, and carries a ground-truth sidecar (side, parts,
severity, plate, colour). Replace the folders with real photos and the pipeline runs
the same; only the accuracy-vs-labels table needs a labels file. Run from the project root:

    python scripts/make_photos.py
"""
from __future__ import annotations

import io
import json
import math
import random
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples" / "photos"
W, H = 960, 640
COLOURS = {"white": (232, 234, 236), "silver": (176, 182, 190), "black": (38, 40, 44), "red": (172, 34, 38),
           "blue": (36, 74, 140), "grey": (110, 116, 124), "green": (44, 96, 66), "beige": (196, 178, 140)}
MAKES = ["Toyota Corolla", "Hyundai Elantra", "Kia Rio", "Mercedes-Benz E240", "Lada Granta", "Chevrolet Cobalt",
         "Nissan Sunny", "Volkswagen Polo"]
SIDE_PARTS = {
    "front": ["bumper", "headlight", "bonnet", "grille"],
    "rear": ["bumper", "tail light", "boot lid"],
    "left": ["front wing", "front door", "rear door", "rear wing", "mirror"],
    "right": ["front wing", "front door", "rear door", "rear wing", "mirror"],
}


def font(size):
    for f in ("DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def shade(c, k):
    return tuple(max(0, min(255, int(v * k))) for v in c)


def background(rnd: random.Random) -> Image.Image:
    sky_top, sky_bot = np.array(rnd.choice([(150, 180, 210), (190, 196, 204), (120, 140, 170)])), np.array((220, 224, 228))
    horizon = rnd.randint(200, 270)
    img = np.zeros((H, W, 3), dtype=np.float32)
    for y in range(horizon):
        img[y] = sky_top + (sky_bot - sky_top) * y / horizon
    asphalt = np.array(rnd.choice([(92, 94, 98), (120, 118, 112), (78, 80, 84)]), dtype=np.float32)
    for y in range(horizon, H):
        img[y] = asphalt * (0.85 + 0.3 * (y - horizon) / (H - horizon))
    img += np.random.default_rng(rnd.randint(0, 10**6)).normal(0, 7, img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(rnd.randint(2, 5)):   # buildings / trees on the horizon
        x = rnd.randint(-50, W)
        w, h = rnd.randint(80, 220), rnd.randint(40, 150)
        d.rectangle([x, horizon - h, x + w, horizon], fill=shade(rnd.choice([(150, 140, 130), (90, 110, 90), (170, 165, 160)]), rnd.uniform(.8, 1.1)))
    d.line([0, horizon + 140, W, horizon + 120], fill=(200, 200, 190), width=4)
    return im


def plate(d, box, text):
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, 4, fill=(245, 245, 240), outline=(20, 20, 20), width=2)
    f = font(int((y1 - y0) * 0.62))
    d.text(((x0 + x1) / 2, (y0 + y1) / 2), text, font=f, fill=(15, 15, 15), anchor="mm")


def draw_side(d, rnd, col, facing_left: bool):
    """Side view; returns part -> bbox."""
    cx, base = W // 2 + rnd.randint(-40, 40), rnd.randint(470, 520)
    L = rnd.randint(620, 700)
    x0, x1 = cx - L // 2, cx + L // 2
    top = base - rnd.randint(110, 130)
    roof = top - rnd.randint(85, 105)
    body = [(x0, base - 25), (x0 + 10, top + 15), (x0 + 60, top), (x1 - 40, top - 5), (x1, top + 20), (x1, base - 25)]
    d.polygon(body, fill=col, outline=shade(col, .6))
    cab = [(x0 + int(L * .25), top), (x0 + int(L * .36), roof), (x0 + int(L * .70), roof), (x0 + int(L * .82), top)]
    d.polygon(cab, fill=shade(col, .95), outline=shade(col, .6))
    glass = (90, 110, 128)
    d.polygon([(cab[0][0] + 14, top - 4), (cab[1][0] + 8, roof + 10), (x0 + int(L * .52), roof + 10), (x0 + int(L * .52), top - 4)], fill=glass)
    d.polygon([(x0 + int(L * .54), top - 4), (x0 + int(L * .54), roof + 10), (cab[2][0] - 6, roof + 10), (cab[3][0] - 16, top - 4)], fill=glass)
    for x in (x0 + int(L * .52), x0 + int(L * .53)):
        d.line([(x, top), (x, base - 30)], fill=shade(col, .55), width=2)
    d.line([(x0 + int(L * .25), top + 25), (x1 - 30, top + 20)], fill=shade(col, .75), width=2)
    for wx in (x0 + int(L * .2), x0 + int(L * .8)):
        d.ellipse([wx - 52, base - 75, wx + 52, base + 29], fill=(25, 25, 25))
        d.ellipse([wx - 28, base - 51, wx + 28, base + 5], fill=(150, 152, 156))
    d.ellipse([x0 + 2, top + 22, x0 + 30, top + 42], fill=(240, 236, 200))
    d.rectangle([x1 - 14, top + 24, x1 - 2, top + 50], fill=(190, 30, 30))
    d.polygon([(cab[0][0] + 2, top - 2), (cab[0][0] + 22, top - 22), (cab[0][0] + 30, top - 2)], fill=shade(col, .7))
    parts = {
        "front wing": (x0, top, x0 + int(L * .25), base - 40),
        "front door": (x0 + int(L * .30), top + 5, x0 + int(L * .52), base - 35),
        "rear door": (x0 + int(L * .53), top + 5, x0 + int(L * .74), base - 35),
        "rear wing": (x0 + int(L * .76), top, x1, base - 40),
        "mirror": (cab[0][0], top - 26, cab[0][0] + 34, top + 4),
    }
    return parts, facing_left


def draw_front_or_rear(d, rnd, col, rear: bool, plate_text: str):
    cx, base = W // 2 + rnd.randint(-30, 30), rnd.randint(500, 540)
    w = rnd.randint(440, 500)
    x0, x1 = cx - w // 2, cx + w // 2
    top = base - rnd.randint(170, 190)
    roof = top - rnd.randint(110, 130)
    d.rectangle([x0 + 20, base - 30, x0 + 85, base + 20], fill=(25, 25, 25))
    d.rectangle([x1 - 85, base - 30, x1 - 20, base + 20], fill=(25, 25, 25))
    d.rounded_rectangle([x0, top, x1, base], 30, fill=col, outline=shade(col, .6), width=2)
    d.polygon([(x0 + 50, top), (x0 + 95, roof), (x1 - 95, roof), (x1 - 50, top)], fill=shade(col, .95), outline=shade(col, .6))
    d.polygon([(x0 + 64, top - 6), (x0 + 104, roof + 10), (x1 - 104, roof + 10), (x1 - 64, top - 6)], fill=(88, 108, 126))
    ly = top + 30
    if rear:
        d.rectangle([x0 + 18, ly, x0 + 110, ly + 34], fill=(190, 28, 32))
        d.rectangle([x1 - 110, ly, x1 - 18, ly + 34], fill=(190, 28, 32))
        d.line([(x0 + 130, ly + 50), (x1 - 130, ly + 50)], fill=shade(col, .6), width=2)
        lights = {"tail light": (x0 + 10, ly - 6, x0 + 118, ly + 42)}
        upper = {"boot lid": (x0 + 120, top + 5, x1 - 120, ly + 60)}
    else:
        d.ellipse([x0 + 22, ly, x0 + 118, ly + 40], fill=(236, 232, 200), outline=(90, 90, 90))
        d.ellipse([x1 - 118, ly, x1 - 22, ly + 40], fill=(236, 232, 200), outline=(90, 90, 90))
        d.rounded_rectangle([cx - 90, ly + 8, cx + 90, ly + 52], 8, fill=(40, 42, 46))
        for gx in range(cx - 80, cx + 80, 16):
            d.line([(gx, ly + 12), (gx, ly + 48)], fill=(70, 72, 76), width=3)
        lights = {"headlight": (x0 + 14, ly - 8, x0 + 126, ly + 48)}
        upper = {"bonnet": (x0 + 130, top + 2, x1 - 130, ly + 6), "grille": (cx - 95, ly + 4, cx + 95, ly + 56)}
    d.rectangle([x0 + 10, base - 70, x1 - 10, base - 40], fill=shade(col, .8))
    plate(d, (cx - 80, base - 64, cx + 80, base - 30), plate_text)
    return {**lights, **upper, "bumper": (x0 + 10, base - 75, x1 - 10, base - 5)}


def damage(img: Image.Image, rnd, box, severity: str):
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    cx, cy = rnd.uniform(x0 + (x1 - x0) * .3, x1 - (x1 - x0) * .3), rnd.uniform(y0 + (y1 - y0) * .3, y1 - (y1 - y0) * .3)
    r = max(14, min(x1 - x0, y1 - y0) * {"minor": .25, "moderate": .38, "severe": .55}[severity])
    for _ in range({"minor": 6, "moderate": 9, "severe": 14}[severity]):      # scratches
        a = rnd.uniform(-.4, .4)
        L = rnd.uniform(r * .8, r * 2.0)
        sx, sy = cx + rnd.uniform(-r, r), cy + rnd.uniform(-r / 2, r / 2)
        pts = [(sx + t * L * math.cos(a) / 6, sy + t * L * math.sin(a) / 6 + rnd.uniform(-2, 2)) for t in range(7)]
        d.line(pts, fill=(235, 235, 235, 200), width=rnd.randint(1, 3))
    if severity in ("moderate", "severe"):                                    # dent: dark core, light rim
        for k in range(8, 0, -1):
            rr = r * k / 8
            d.ellipse([cx - rr * 1.3, cy - rr, cx + rr * 1.3, cy + rr], fill=(0, 0, 0, 14))
        d.arc([cx - r * 1.3, cy - r, cx + r * 1.3, cy + r], 200, 340, fill=(255, 255, 255, 120), width=3)
    if severity == "severe":                                                  # crushed: torn polygon and cracks
        pts = [(cx + r * 1.1 * math.cos(t) * rnd.uniform(.6, 1.2), cy + r * .8 * math.sin(t) * rnd.uniform(.6, 1.2))
               for t in np.linspace(0, 2 * math.pi, 11)]
        d.polygon(pts, fill=(30, 30, 30, 170))
        for _ in range(9):
            a = rnd.uniform(0, 2 * math.pi)
            d.line([(cx, cy), (cx + r * 1.6 * math.cos(a), cy + r * 1.2 * math.sin(a))], fill=(10, 10, 10, 220), width=2)


def finish(img: Image.Image, rnd) -> Image.Image:
    img = img.filter(ImageFilter.GaussianBlur(rnd.uniform(.4, .9)))
    a = np.asarray(img).astype(np.float32)
    a += np.random.default_rng(rnd.randint(0, 10**6)).normal(0, 4, a.shape)
    yy, xx = np.mgrid[0:H, 0:W]
    vign = 1 - .25 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 2
    a *= vign[..., None] * rnd.uniform(.9, 1.08)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def render(rnd, *, side, colour, plate_text, damaged: list[tuple[str, str]]) -> Image.Image:
    img = background(rnd)
    d = ImageDraw.Draw(img)
    col = COLOURS[colour]
    d.ellipse([W // 2 - 380, 500, W // 2 + 380, 560], fill=(40, 40, 42))   # shadow
    if side in ("left", "right"):
        parts, _ = draw_side(d, rnd, col, side == "left")
    else:
        parts = draw_front_or_rear(d, rnd, col, side == "rear", plate_text)
    for part, sev in damaged:
        damage(img, rnd, parts[part], sev)
    if side == "right":   # a right-hand view faces the other way; drawn fresh, not a mirror of a left one
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return finish(img, rnd)


def save_jpeg(img: Image.Image, path: Path, taken: datetime | None, camera: str | None, quality=88):
    exif = Image.Exif()
    if taken:
        exif[0x0132] = taken.strftime("%Y:%m:%d %H:%M:%S")       # DateTime
    if camera:
        exif[0x010F], exif[0x0110] = camera.split(" ", 1)          # Make, Model
    img.save(path, "JPEG", quality=quality, exif=exif.tobytes() if (taken or camera) else b"")


def plate_no(rnd):
    return f"{rnd.randint(10, 99)}-{rnd.choice('ABDEHJKLMNPRSTVXZ')}{rnd.choice('ABDEHJKLMNPRSTVXZ')}-{rnd.randint(100, 999)}"


def main():
    rnd = random.Random(20261207)
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "archive").mkdir(parents=True)
    (OUT / "inbox").mkdir(parents=True)
    cameras = ["Samsung SM-A546B", "Apple iPhone 13", "Xiaomi 23053RN02Y", "Apple iPhone 11"]
    sev_w = [("minor", .45), ("moderate", .35), ("severe", .2)]
    side_w = [("front", .38), ("rear", .27), ("left", .18), ("right", .17)]   # the deck's illustrative split

    def pick(ws):
        x, acc = rnd.random(), 0
        for v, w in ws:
            acc += w
            if x <= acc:
                return v
        return ws[-1][0]

    claims, labels = [], {}
    start = datetime(2024, 2, 1, 9, 0)
    for i in range(1, 29):
        cid = f"CLM-{2024 + (i > 14) + (i > 24)}-{1000 + i * 37}"
        colour, pl = rnd.choice(list(COLOURS)), plate_no(rnd)
        when = start + timedelta(days=i * 27 + rnd.randint(0, 9), hours=rnd.randint(0, 8))
        main_side = pick(side_w)
        sides = [main_side] + ([rnd.choice([s for s in SIDE_PARTS if s != main_side])] if rnd.random() < .6 else [])
        photos = []
        for k, side in enumerate(sides, 1):
            sev = pick(sev_w)
            parts = rnd.sample(SIDE_PARTS[side], k=1 if sev == "minor" else min(2, len(SIDE_PARTS[side])))
            name = f"{cid}_{k}.jpg"
            img = render(rnd, side=side, colour=colour, plate_text=pl, damaged=[(p, sev) for p in parts])
            save_jpeg(img, OUT / "archive" / name, when + timedelta(minutes=k * 3), rnd.choice(cameras))
            labels[f"archive/{name}"] = {"side": side, "parts": sorted(parts), "severity": sev, "plate": pl,
                                         "colour": colour, "plate_visible": side in ("front", "rear")}
            photos.append(name)
        claims.append({"claim_id": cid, "date": when.date().isoformat(), "plate": pl, "vehicle": rnd.choice(MAKES),
                       "colour": colour, "photos": photos})
    (OUT / "archive" / "claims.json").write_text(json.dumps(claims, indent=2), encoding="utf-8")

    # ---- inbox: new claims to check against the archive
    def first_side(s):
        return next((c, p) for c in claims for p in c["photos"] if labels[f"archive/{p}"]["side"] == s)

    inbox = []
    when = datetime(2026, 12, 3, 11, 20)

    # N1: mirrored + cropped copy of an earlier side photo, EXIF stripped, claimed for another car
    c, p = first_side("left")
    src = Image.open(OUT / "archive" / p)
    w, h = src.size
    n1 = src.transpose(Image.FLIP_LEFT_RIGHT).crop((int(w * .08), int(h * .1), int(w * .92), int(h * .95)))
    n1 = n1.resize((W, int(W * n1.height / n1.width)))
    save_jpeg(n1, OUT / "inbox" / "CLM-2026-5501_1.jpg", None, None, quality=80)
    inbox.append({"claim_id": "CLM-2026-5501", "date": "2026-12-03", "plate": "10-NH-428", "vehicle": "Toyota Corolla",
                  "colour": c["colour"], "photos": ["CLM-2026-5501_1.jpg"],
                  "story": f"Mirrored and cropped copy of {p} from claim {c['claim_id']} ({c['date']}), EXIF stripped, "
                           "claimed for another vehicle"})
    labels["inbox/CLM-2026-5501_1.jpg"] = {**labels[f"archive/{p}"], "side": "right", "plate": "10-NH-428"}

    # N2: the same front photo re-saved smaller and darker - a lazy reuse, same vehicle
    c, p = first_side("front")
    n2 = Image.open(OUT / "archive" / p).resize((800, 533)).point(lambda v: int(v * .9))
    save_jpeg(n2, OUT / "inbox" / "CLM-2026-5502_1.jpg", when, "Apple iPhone 13", quality=70)
    inbox.append({"claim_id": "CLM-2026-5502", "date": "2026-12-04", "plate": c["plate"], "vehicle": c["vehicle"],
                  "colour": c["colour"], "photos": ["CLM-2026-5502_1.jpg"],
                  "story": f"Re-saved copy of {p} (claim {c['claim_id']}, {c['date']}): same vehicle claims the same "
                           "damage again"})
    labels["inbox/CLM-2026-5502_1.jpg"] = dict(labels[f"archive/{p}"])

    # N3, N4: genuine new photos - same colour and side as archived ones, must NOT match
    for n, side in ((3, "left"), (4, "rear")):
        c, p = first_side(side)
        pl = plate_no(rnd)
        sev = "moderate"
        parts = rnd.sample(SIDE_PARTS[side], 2)
        img = render(rnd, side=side, colour=c["colour"], plate_text=pl, damaged=[(x, sev) for x in parts])
        name = f"CLM-2026-550{n}_1.jpg"
        save_jpeg(img, OUT / "inbox" / name, when + timedelta(days=n, hours=2), rnd.choice(cameras))
        inbox.append({"claim_id": f"CLM-2026-550{n}", "date": (when + timedelta(days=n)).date().isoformat(), "plate": pl,
                      "vehicle": rnd.choice(MAKES), "colour": c["colour"], "photos": [name],
                      "story": f"Genuine new photo: same colour and side as {p}, different car and damage - no match expected"})
        labels[f"inbox/{name}"] = {"side": side, "parts": sorted(parts), "severity": sev, "plate": pl,
                                   "colour": c["colour"], "plate_visible": side in ("front", "rear")}

    # N5: tight crop on the damage of an earlier rear photo, same plate
    c, p = first_side("rear")
    src = Image.open(OUT / "archive" / p)
    w, h = src.size
    n5 = src.crop((int(w * .15), int(h * .3), int(w * .85), int(h * .98))).resize((W, int(W * .68 * h / (.7 * w))))
    save_jpeg(n5, OUT / "inbox" / "CLM-2026-5505_1.jpg", when + timedelta(days=6), "Samsung SM-A546B", quality=85)
    inbox.append({"claim_id": "CLM-2026-5505", "date": "2026-12-09", "plate": c["plate"], "vehicle": c["vehicle"],
                  "colour": c["colour"], "photos": ["CLM-2026-5505_1.jpg"],
                  "story": f"Close crop of {p} (claim {c['claim_id']}, {c['date']}): was the earlier damage ever repaired?"})
    labels["inbox/CLM-2026-5505_1.jpg"] = dict(labels[f"archive/{p}"])

    (OUT / "inbox" / "claims.json").write_text(json.dumps(inbox, indent=2), encoding="utf-8")
    (OUT / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    n_arch = sum(len(c["photos"]) for c in claims)
    print(f"{n_arch} archive photos in {len(claims)} claims, {len(inbox)} new claims -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
