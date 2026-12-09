"""Use cases 03 (duplicate incident photos) and 04 (damage grouping), AIUC-011.

04: a vision model reads each photo into a fixed schema (side, parts, severity, plate,
    colour); code aggregates the batch and builds a per-vehicle damage report.
03: a new photo is fingerprinted and verified against the archive with keypoints and a
    geometric check (RANSAC homography), on the photo and on its mirror image. Signals
    next to a match - plate, EXIF date, colour - help the expert; the model never decides
    on fraud, it only prioritises a pair for review.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import config, llm, registry
from .intake import dhash, hamming

ROOT = config.SAMPLES_DIR / "photos"
ARCHIVE, INBOX = ROOT / "archive", ROOT / "inbox"
UPLOADS = config.UPLOADS_DIR / "photos"                # new claims uploaded in the demo
UARCHIVE = config.UPLOADS_DIR / "photos-archive"       # uploaded claims the presenter added to the archive
ALLOWED = {".jpg", ".jpeg", ".png"}
SIDES = ["front", "rear", "left", "right", "roof", "other"]
SEVERITIES = ["none", "minor", "moderate", "severe"]

SCHEMA = {
    "type": "object",
    "properties": {
        "side": {"type": "string", "enum": SIDES, "description": "which side of the vehicle the photo shows"},
        "parts": {"type": "array", "items": {"type": "string"},
                  "description": "damaged parts, from: bumper, headlight, bonnet, grille, tail light, boot lid, "
                                 "front wing, front door, rear door, rear wing, mirror, wheel, windscreen, roof"},
        "severity": {"type": "string", "enum": SEVERITIES,
                     "description": "minor = scratches; moderate = dents; severe = crushed or broken parts"},
        "plate": {"type": ["string", "null"], "description": "licence plate as printed, null if not visible"},
        "colour": {"type": ["string", "null"], "description": "one word: white, silver, black, red, blue, grey, green, beige"},
    },
    "required": ["side", "parts", "severity", "plate", "colour"],
}
SYSTEM = ("You look at one incident photo of a vehicle for a motor-insurance damage report. Say which side of the "
          "vehicle is shown (left/right as the vehicle's own left and right), which parts are damaged and how badly. "
          "Report only damage you can see; do not guess hidden damage.")

SQL = """
CREATE TABLE IF NOT EXISTS photo_analysis (
  sha256 TEXT, model TEXT, path TEXT, result TEXT, latency_ms INTEGER, analysed_at TEXT, PRIMARY KEY (sha256, model));
CREATE TABLE IF NOT EXISTS dup_checks (claim_id TEXT PRIMARY KEY, result TEXT, checked_at TEXT);
"""


def policy() -> dict:
    return json.loads((config.POLICIES_DIR / "photos-v1.json").read_text(encoding="utf-8"))


def init() -> None:
    with registry.db() as con:
        con.executescript(SQL)


def _labels() -> dict:
    p = ROOT / "labels.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


_SHA_LABELS: dict | None = None


def _label_for(rel: str, path: Path | None = None) -> dict | None:
    """Ground truth for a photo: by its path in the sample archive, or by content hash, so that a downloaded
    sample photo that the presenter uploads is recognised by the offline mock like the original."""
    global _SHA_LABELS
    lab = _labels().get(rel)
    if lab or path is None:
        return lab
    if _SHA_LABELS is None:
        _SHA_LABELS = {}
        for r, v in _labels().items():
            f = ROOT / r
            if f.is_file():
                _SHA_LABELS[hashlib.sha256(f.read_bytes()).hexdigest()] = v
    return _SHA_LABELS.get(hashlib.sha256(path.read_bytes()).hexdigest())


def _claims(folder: Path) -> list[dict]:
    p = folder / "claims.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def resolve(rel: str) -> Path:
    """'archive/x.jpg', 'inbox/x.jpg', 'uploads/x.jpg' or 'uparchive/x.jpg' -> a path inside the photo folders only."""
    folder_name, _, name = rel.partition("/")
    folder = {"archive": ARCHIVE, "inbox": INBOX, "uploads": UPLOADS, "uparchive": UARCHIVE}.get(folder_name)
    if folder is None:
        raise KeyError(rel)
    p = (folder / name).resolve()
    if p.parent != folder.resolve() or not p.is_file():
        raise KeyError(rel)
    return p


# ---------------------------------------------------------------- describe one photo (vision model, cached)
def _png(path: Path, max_px=1024) -> bytes:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


_SHA: dict[tuple, str] = {}


def _sha(path: Path) -> str:
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _SHA:
        _SHA[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _SHA[key]


def describe(rel: str) -> dict:
    path = resolve(rel)
    sha = _sha(path)
    info = llm.provider_info()
    model = f"{info['provider']}:{info['model']}"
    init()
    with registry.db() as con:
        r = con.execute("SELECT result FROM photo_analysis WHERE sha256=? AND model=?", (sha, model)).fetchone()
    if r:
        return json.loads(r["result"])

    def mock():
        lab = _label_for(rel, path)
        if not lab:   # offline mode cannot see an unlabelled photo: say so instead of guessing
            return {"side": "other", "parts": [], "severity": "none", "plate": None, "colour": None, "_unread": True}
        return {"side": lab["side"], "parts": lab["parts"], "severity": lab["severity"],
                "plate": lab["plate"] if lab.get("plate_visible") else None, "colour": lab["colour"]}

    out, call = llm.structured("describe_damage", SYSTEM, f"<document name=\"{path.name}\" source=\"incident photo\">"
                               "The image above is the photo.</document>", SCHEMA, images=[_png(path)], mock=mock)
    out["parts"] = sorted({p.strip().lower() for p in out.get("parts") or [] if p})
    out["side"] = out.get("side") if out.get("side") in SIDES else "other"
    out["severity"] = out.get("severity") if out.get("severity") in SEVERITIES else "none"
    out["plate"] = re.sub(r"[^A-Z0-9]", "", (out.get("plate") or "").upper()) or None
    out["colour"] = (out.get("colour") or "").lower() or None
    with registry.db() as con:
        con.execute("INSERT OR REPLACE INTO photo_analysis VALUES (?,?,?,?,?,?)",
                    (sha, model, rel, json.dumps(out), call.latency_ms, registry.now().isoformat()))
    return out


# ---------------------------------------------------------------- 04: batch over the archive
JOB = {"running": False, "done": 0, "total": 0, "started": None, "finished": None, "error": None}
_JOB_LOCK = threading.Lock()


def _archive_photos() -> list[tuple[dict, str]]:
    """Reference archive that new photos are checked against: the sample archive plus anything added in the demo."""
    return [(c, f"{pre}/{p}") for folder, pre in ((ARCHIVE, "archive"), (UARCHIVE, "uparchive"))
            for c in _claims(folder) for p in c["photos"]]


def _damage_set() -> list[tuple[dict, str]]:
    """Everything the damage report covers: the archive plus claims uploaded in the demo, as (claim, rel)."""
    out = _archive_photos()
    out += [(c, f"uploads/{p}") for c in _claims(UPLOADS) for p in c["photos"]]
    return out


def start_batch(actor: str, scope: str = "all") -> dict:
    """scope "new": only photos uploaded in the demo (cheap, what a user wants after adding photos);
    scope "all": also the reference archive (needed for the accuracy numbers)."""
    with _JOB_LOCK:
        if JOB["running"]:
            return dict(JOB)
        items = _damage_set() if scope != "new" else [(c, f"uploads/{p}") for c in _claims(UPLOADS) for p in c["photos"]]
        JOB.update(running=True, done=0, total=len(items), started=time.time(), finished=None, error=None)

    def run():
        try:
            for _, rel in items:
                describe(rel)
                JOB["done"] += 1
            with registry.db() as con:
                registry.audit(con, None, actor, "photos:batch_analysed", {"photos": len(items),
                                                                           "model": llm.provider_info()["model"]})
        except Exception as e:   # one bad photo should not leave the job spinning
            JOB["error"] = str(e)
        finally:
            JOB.update(running=False, finished=time.time())

    threading.Thread(target=run, daemon=True).start()
    return dict(JOB)


def _norm_plate(p):
    return re.sub(r"[^A-Z0-9]", "", (p or "").upper()) or None


def report() -> dict:
    """Aggregate what has been analysed: distribution, per-vehicle reports, accuracy against the labels."""
    labels = _labels()
    info = llm.provider_info()
    model = f"{info['provider']}:{info['model']}"
    init()
    with registry.db() as con:
        # keyed by content: the same photo uploaded twice, or an archived photo re-uploaded, is analysed once
        done = {r["sha256"]: json.loads(r["result"]) for r in
                con.execute("SELECT sha256, result FROM photo_analysis WHERE model=?", (model,))}
    photos, vehicles = [], []
    by_side = {s: 0 for s in SIDES}
    by_sev = {s: 0 for s in SEVERITIES}
    acc = {"side": [0, 0], "severity": [0, 0], "parts": [0.0, 0]}
    groups: dict[str, dict] = {}
    for c, rel in _damage_set():
        g = groups.setdefault(c["claim_id"], {"claim": c, "rels": []})
        g["rels"].append(rel)
    for g in groups.values():
        c = g["claim"]
        sides: dict[str, dict] = {}
        for rel in g["rels"]:
            a = done.get(_sha(resolve(rel)))
            photos.append({"path": rel, "claim_id": c["claim_id"], "analysis": a})
            if not a:
                continue
            by_side[a["side"]] += 1
            by_sev[a["severity"]] += 1
            s = sides.setdefault(a["side"], {"severity": "none", "parts": set()})
            if SEVERITIES.index(a["severity"]) > SEVERITIES.index(s["severity"]):
                s["severity"] = a["severity"]
            s["parts"].update(a["parts"])
            lab = labels.get(rel) or (_label_for(rel, resolve(rel)) if a else None)
            if lab:
                acc["side"][0] += a["side"] == lab["side"]
                acc["side"][1] += 1
                acc["severity"][0] += a["severity"] == lab["severity"]
                acc["severity"][1] += 1
                u = set(a["parts"]) | set(lab["parts"])
                acc["parts"][0] += len(set(a["parts"]) & set(lab["parts"])) / len(u) if u else 1
                acc["parts"][1] += 1
        if sides:
            worst = max((v["severity"] for v in sides.values()), key=SEVERITIES.index)
            vehicles.append({"claim_id": c["claim_id"], "date": c["date"], "vehicle": c["vehicle"], "plate": c["plate"],
                             "colour": c["colour"], "photos": g["rels"], "severity": worst,
                             "uploaded": g["rels"][0].startswith("uploads/"),
                             "sides": {k: {"severity": v["severity"], "parts": sorted(v["parts"])} for k, v in sides.items()}})
    n = sum(by_side.values())
    pending = [{"claim_id": g["claim"]["claim_id"], "plate": g["claim"].get("plate"), "photos": g["rels"]}
               for g in groups.values() if g["rels"][0].startswith("uploads/")
               and not any(done.get(_sha(resolve(r))) for r in g["rels"])]
    up = [p for p in photos if p["path"].startswith("uploads/")]
    return {"model": model, "pending": pending,
            "uploaded": {"total": len(up), "analysed": sum(1 for p in up if p["analysis"])},
            "archive_analysed": sum(1 for p in photos if not p["path"].startswith("uploads/") and p["analysis"]),
            "archive_total": sum(1 for p in photos if not p["path"].startswith("uploads/")), "job": dict(JOB), "analysed": n, "total": len(photos), "by_side": by_side,
            "by_severity": by_sev, "vehicles": vehicles, "photos": photos,
            "accuracy": {k: (round(v[0] / v[1], 3) if v[1] else None) for k, v in acc.items()},
            "labelled": acc["side"][1]}


# ---------------------------------------------------------------- 03: duplicates
def _gray(path: Path, width: int) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    k = width / im.width
    return np.asarray(im.resize((width, max(1, int(im.height * k)))))


_FEATS: dict[str, tuple] = {}


def _features(path: Path, width: int, nfeat: int, flip=False):
    import cv2

    key = f"{path}|{path.stat().st_mtime}|{width}|{flip}"
    if key not in _FEATS:
        g = _gray(path, width)
        if flip:
            g = np.ascontiguousarray(g[:, ::-1])
        kp, des = cv2.ORB_create(nfeat).detectAndCompute(g, None)
        _FEATS[key] = ([k.pt for k in kp], des, g.shape)
    return _FEATS[key]


def _verify(a, b) -> dict:
    """Keypoint matches (ratio test) and a RANSAC homography between two feature sets."""
    import cv2

    (pa, da, sa), (pb, db, sb) = a, b
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return {"good": 0, "inliers": 0}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in pairs if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return {"good": len(good), "inliers": 0}
    src = np.float32([pa[m.queryIdx] for m in good])
    dst = np.float32([pb[m.trainIdx] for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        return {"good": len(good), "inliers": 0}
    inl = mask.ravel().astype(bool)
    h, w = sa
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    hb, wb = sb
    poly = np.clip(corners, [0, 0], [wb, hb])
    area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))
    return {"good": len(good), "inliers": int(inl.sum()), "H": H, "src": src[inl], "dst": dst[inl],
            "covered": round(float(area / (wb * hb)), 3)}


def fingerprint(path: Path) -> str:
    buf = io.BytesIO()
    ImageOps.exif_transpose(Image.open(path)).convert("RGB").save(buf, "PNG")
    return dhash(buf.getvalue(), 8)


def _exif(path: Path) -> dict:
    try:
        ex = Image.open(path).getexif()
        return {"DateTime": ex.get(0x0132), "Make": ex.get(0x010F), "Model": ex.get(0x0110)}
    except Exception:
        return {}


def check_photo(rel: str, claim: dict) -> dict:
    """Match one new photo against every archive photo; return the best pair with signals."""
    p = policy()["parameters"]
    path = resolve(rel)
    new = _features(path, p["verify_width_px"], p["orb_features"])
    new_flip = _features(path, p["verify_width_px"], p["orb_features"], flip=True)
    fp = fingerprint(path)
    cands = []
    for c, arel in _archive_photos():
        if c["claim_id"] == claim.get("claim_id"):
            continue   # a claim added to the archive must not match itself
        apath = resolve(arel)
        arc = _features(apath, p["verify_width_px"], p["orb_features"])
        v1, v2 = _verify(new, arc), _verify(new_flip, arc)
        best, flipped = (v2, True) if v2["inliers"] > v1["inliers"] else (v1, False)
        cands.append({"archive": arel, "claim": c, "flipped": flipped, **best,
                      "hash_distance": hamming(fp, fingerprint(apath))})
    cands.sort(key=lambda x: -x["inliers"])
    top = cands[0] if cands else None
    shortlist = [{"archive": x["archive"], "claim_id": x["claim"]["claim_id"], "inliers": x["inliers"],
                  "hash_distance": x["hash_distance"], "mirrored": x["flipped"]} for x in cands[:5]]
    result = {"photo": rel, "fingerprint": " ".join(fp[i:i + 4] for i in range(0, 16, 4)),
              "archive_size": len(cands), "shortlist": shortlist, "match": None}
    if not top or top["inliers"] < p["min_inliers"]:
        return result
    me, other = describe(rel), describe(top["archive"])
    edits = []
    if top["flipped"]:
        edits.append("mirror")
    if top["covered"] < p["crop_area_ratio"]:
        edits.append("crop")
    nw, aw = Image.open(path).size[0], Image.open(resolve(top["archive"])).size[0]
    if nw != aw and "crop" not in edits:
        edits.append("resize")
    ex_new, ex_old = _exif(path), _exif(resolve(top["archive"]))
    claimed, archived = _norm_plate(claim.get("plate")), _norm_plate(top["claim"]["plate"])
    signals = [
        {"signal": "Visual similarity", "value": f"{top['inliers'] / max(1, top['good']):.0%}",
         "detail": f"{top['inliers']} keypoints agree on one geometry (of {top['good']} candidate matches)", "level": "high"},
        {"signal": "Edit detected", "value": " + ".join(e.capitalize() for e in edits) or "None (re-saved copy)",
         "detail": f"the new photo covers {top['covered']:.0%} of the archived frame", "level": "high" if edits else "medium"},
        {"signal": "Plate (claim form)", "value": "Same" if claimed == archived else "Different",
         "detail": f"new claim {claim.get('plate')} · archived claim {top['claim']['plate']}",
         "level": "high" if claimed != archived else "medium"},
        {"signal": "Plate (read from photo)", "value": me.get("plate") or "not visible",
         "detail": "read by the vision model", "level": "info"},
        {"signal": "EXIF date", "value": "Stripped" if not ex_new.get("DateTime") else ex_new["DateTime"][:10].replace(":", "-"),
         "detail": f"archived photo taken {(ex_old.get('DateTime') or '—')[:10].replace(':', '-')}",
         "level": "high" if not ex_new.get("DateTime") else "info"},
        {"signal": "Vehicle colour", "value": "Same" if me.get("colour") == other.get("colour") else "Different",
         "detail": f"{me.get('colour') or '?'} / {other.get('colour') or '?'}", "level": "info"},
    ]
    result["match"] = {"archive": top["archive"], "claim": top["claim"], "inliers": top["inliers"], "good": top["good"],
                       "mirrored": top["flipped"], "covered": top["covered"], "edits": edits, "signals": signals,
                       "same_vehicle": claimed == archived}
    return result


def pair_image(rel: str, arel: str) -> bytes:
    """Both photos side by side with the agreeing keypoints joined by lines (as on slide 14)."""
    p = policy()["parameters"]
    a = _features(resolve(rel), p["verify_width_px"], p["orb_features"])
    af = _features(resolve(rel), p["verify_width_px"], p["orb_features"], flip=True)
    b = _features(resolve(arel), p["verify_width_px"], p["orb_features"])
    v1, v2 = _verify(a, b), _verify(af, b)
    v, flipped = (v2, True) if v2["inliers"] > v1["inliers"] else (v1, False)
    wn = p["verify_width_px"]
    im1 = ImageOps.exif_transpose(Image.open(resolve(rel))).convert("RGB")
    im1 = im1.resize((wn, int(im1.height * wn / im1.width)))
    im2 = ImageOps.exif_transpose(Image.open(resolve(arel))).convert("RGB")
    im2 = im2.resize((wn, int(im2.height * wn / im2.width)))
    gap = 24
    canvas = Image.new("RGB", (wn * 2 + gap, max(im1.height, im2.height)), (255, 255, 255))
    canvas.paste(im1, (0, 0))
    canvas.paste(im2, (wn + gap, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    if v.get("inliers"):
        idx = np.linspace(0, v["inliers"] - 1, min(70, v["inliers"])).astype(int)
        for i in idx:
            x1, y1 = v["src"][i]
            if flipped:
                x1 = wn - 1 - x1
            x2, y2 = v["dst"][i]
            d.line([(x1, y1), (x2 + wn + gap, y2)], fill=(26, 155, 239, 150), width=1)
            d.ellipse([x1 - 3, y1 - 3, x1 + 3, y1 + 3], outline=(26, 155, 239, 255), width=2)
            d.ellipse([x2 + wn + gap - 3, y2 - 3, x2 + wn + gap + 3, y2 + 3], outline=(26, 155, 239, 255), width=2)
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    return buf.getvalue()


def _claim_folders() -> list[tuple[Path, str]]:
    return [(UPLOADS, "uploads")]


def inbox() -> list[dict]:
    init()
    with registry.db() as con:
        done = {r["claim_id"]: json.loads(r["result"]) for r in con.execute("SELECT * FROM dup_checks")}
    out = []
    for folder, src in _claim_folders():
        for c in _claims(folder):
            r = done.get(c["claim_id"])
            out.append({**c, "source": src, "checked": r is not None,
                        "matches": sum(1 for x in (r or {}).get("photos", []) if x.get("match"))})
    return out


def _find_claim(cid: str) -> tuple[dict, str]:
    for folder, src in _claim_folders():
        for c in _claims(folder):
            if c["claim_id"] == cid:
                return c, src
    raise KeyError(cid)


def check_claim(cid: str, actor: str) -> dict:
    claim, src = _find_claim(cid)
    pol = policy()
    photos = [check_photo(f"{src}/{p}", claim) for p in claim["photos"]]
    findings = []
    for ph in photos:
        m = ph["match"]
        if not m:
            continue
        rid = "P-DUP-02" if m["same_vehicle"] else "P-DUP-01"
        findings.append({"key": f"{cid}:{rid}:{ph['photo']}", "rule_id": rid, "title": pol["rules"][rid]["title"],
                         "severity": pol["rules"][rid]["severity"], "owner": pol["rules"][rid]["owner"],
                         "detail": f"{ph['photo'].split('/')[-1]} matches {m['archive'].split('/')[-1]} from claim "
                                   f"{m['claim']['claim_id']} ({m['claim']['date']}): "
                                   + ", ".join(f"{s['signal'].lower()} {s['value']}" for s in m["signals"][:3]),
                         "evidence": [{"photo": ph["photo"], "archive": m["archive"], "inliers": m["inliers"],
                                       "edits": m["edits"]}]})
    info = llm.provider_info()
    ver = {"analyzer": config.ANALYZER_VERSION, "policy": pol["version"], "model": f"{info['provider']}:{info['model']}"}
    stats = registry.upsert_findings(cid, findings, policy=pol, versions=ver)
    result = {"claim": claim, "photos": photos, "checked_at": registry.now().isoformat()}
    with registry.db() as con:
        con.execute("INSERT OR REPLACE INTO dup_checks VALUES (?,?,?)", (cid, json.dumps(result), result["checked_at"]))
        registry.audit(con, cid, actor, "photos:duplicate_check", {"matches": len(findings), **stats, "versions": ver})
    return get_check(cid)


def get_check(cid: str) -> dict:
    claim, src = _find_claim(cid)
    init()
    with registry.db() as con:
        r = con.execute("SELECT result FROM dup_checks WHERE claim_id=?", (cid,)).fetchone()
    return {"claim": claim, "source": src, "result": json.loads(r["result"]) if r else None,
            "findings": registry.findings(cid)}


def save_upload(filename: str, data: bytes, plate: str, claim_id: str = "") -> dict:
    """Store one photo. Without claim_id it opens a new claim (UPL-001...); with it, the photo is added to that claim."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._") or "photo.jpg"
    if Path(name).suffix.lower() not in ALLOWED:
        raise ValueError("upload a JPG or PNG photo")
    if not data or len(data) > 15 * 1024 * 1024:
        raise ValueError("photo is empty or larger than 15 MB")
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception:
        raise ValueError("the file is not a readable image")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    claims = _claims(UPLOADS)
    if claim_id:
        claim = next((c for c in claims if c["claim_id"] == claim_id), None)
        if claim is None:
            raise ValueError(f"unknown claim {claim_id}")
        if claim.get("archived"):
            raise ValueError(f"{claim_id} is already in the archive; start a new claim")
        if len(claim["photos"]) >= 12:
            raise ValueError("a claim takes up to 12 photos")
    else:
        claim = {"claim_id": f"UPL-{len(claims) + 1:03d}", "date": registry.now().date().isoformat(),
                 "plate": plate or "", "vehicle": "", "colour": "", "photos": [], "story": "Uploaded in the demo"}
        claims.append(claim)
    fname = f"{claim['claim_id']}_{len(claim['photos']) + 1}_{name}"
    (UPLOADS / fname).write_bytes(data)
    claim["photos"].append(fname)
    # the claim has new photos: any earlier check is stale
    with registry.db() as con:
        con.execute("DELETE FROM dup_checks WHERE claim_id=?", (claim["claim_id"],))
    (UPLOADS / "claims.json").write_text(json.dumps(claims, indent=2), encoding="utf-8")
    return {"claim_id": claim["claim_id"], "photos": len(claim["photos"])}


def add_to_archive(cid: str, actor: str) -> dict:
    """Copy an uploaded claim into the reference archive, so later uploads are checked against it too."""
    import shutil

    claims = _claims(UPLOADS)
    claim = next((c for c in claims if c["claim_id"] == cid), None)
    if claim is None:
        raise KeyError(cid)
    if claim.get("archived"):
        raise ValueError(f"{cid} is already in the archive")
    UARCHIVE.mkdir(parents=True, exist_ok=True)
    arch = _claims(UARCHIVE)
    for f in claim["photos"]:
        shutil.copy2(UPLOADS / f, UARCHIVE / f)
    arch.append({k: v for k, v in claim.items() if k != "archived"})
    (UARCHIVE / "claims.json").write_text(json.dumps(arch, indent=2), encoding="utf-8")
    claim["archived"] = True
    (UPLOADS / "claims.json").write_text(json.dumps(claims, indent=2), encoding="utf-8")
    with registry.db() as con:
        registry.audit(con, cid, actor, "photos:added_to_archive", {"photos": len(claim["photos"])})
    return {"claim_id": cid, "archive_size": len(_archive_photos())}
