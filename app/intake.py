"""Document intake: hashes, text layer, rendering, OCR, type and trust level.

Trust ladder (borrowed from finops' account states, STATEMENT ... CLAIMED_ONLY):
  SIGNED      - PDF with a digital signature field: the issuer vouches for it
  TEXT_LAYER  - born-digital PDF: the text is the document's own content
  SCAN        - image only: every value is a *reading* of a picture
  CLAIMED     - what the applicant typed in the form
Only the top two can feed straight-through processing without further proof.
"""
from __future__ import annotations

import hashlib
import io
import re
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
from PIL import Image

TRUST_ORDER = ["SIGNED", "TEXT_LAYER", "SCAN", "CLAIMED"]

try:
    import pytesseract

    HAS_TESSERACT = shutil.which("tesseract") is not None
except Exception:  # pragma: no cover
    pytesseract = None
    HAS_TESSERACT = False


IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
CACHE = Path(__file__).resolve().parents[1] / ".cache"


@dataclass
class Page:
    number: int
    text: str
    width_pt: float
    height_pt: float
    raw_text: str = ""
    hidden: list = field(default_factory=list)
    _png: dict = field(default_factory=dict)
    phash: str = ""


@dataclass
class Document:
    name: str
    path: Path
    sha256: str
    size: int
    pages: list[Page] = field(default_factory=list)
    has_text_layer: bool = False
    signed: bool = False
    trust: str = "SCAN"
    doc_type: str = "unknown"
    ocr_text: str = ""
    mrz_text: str = ""
    processing_errors: list[str] = field(default_factory=list)
    text_hash: str = ""
    source_format: str = "application/pdf"
    original_path: Path | None = None
    exif: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        """What a person sees: visible text layer, or OCR of the image. Hidden text is excluded."""
        return "\n".join(p.text for p in self.pages) if self.has_text_layer else self.ocr_text

    @property
    def raw_text(self) -> str:
        """Everything in the text layer, including text nobody can see."""
        return "\n".join(p.raw_text for p in self.pages)

    @property
    def hidden_text(self) -> list[dict]:
        return [h for p in self.pages for h in p.hidden]

    def page_png(self, i: int = 0, dpi: int = 200) -> bytes:
        p = self.pages[i]
        if dpi not in p._png:
            p._png[dpi] = render_png(self.path, i, dpi)
        return p._png[dpi]


# PDFium (the PDF renderer) crashes the whole process if two threads touch it at once,
# including a document being garbage-collected on another thread. One lock, explicit close.
_PDFIUM = threading.RLock()


def render_png(path: Path, page_index: int = 0, dpi: int = 200) -> bytes:
    import pypdfium2 as pdfium

    with _PDFIUM:
        pdf = pdfium.PdfDocument(str(path))
        try:
            page = pdf[page_index]
            try:
                bitmap = page.render(scale=dpi / 72)
                img = bitmap.to_pil().convert("RGB")
                bitmap.close()
            finally:
                page.close()
        finally:
            pdf.close()
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def text_fingerprint(text: str) -> str:
    """Content hash of the text layer: the same document re-saved or re-exported keeps it."""
    norm = re.sub(r"\s+", " ", text).strip().upper()
    return hashlib.sha256(norm.encode()).hexdigest() if len(norm) > 40 else ""


def dhash(png: bytes, size: int = 16) -> str:
    """Perceptual difference hash: survives re-saving and re-compression, unlike SHA-256."""
    img = Image.open(io.BytesIO(png)).convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(img.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            bits = (bits << 1) | (px[row * (size + 1) + col] > px[row * (size + 1) + col + 1])
    return f"{bits:0{size * size // 4}x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def ocr(png: bytes, *, mrz: bool = False) -> str:
    if not HAS_TESSERACT:
        return ""
    img = Image.open(io.BytesIO(png)).convert("L")
    if mrz:
        # MRZ alphabet only; try the bottom part first (data page), then the whole image (photos).
        cfg = "--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
        bottom = img.crop((0, int(img.height * 0.55), img.width, img.height))
        out = pytesseract.image_to_string(bottom, config=cfg)
        from .mrz import find_and_parse  # whole image only when the bottom part gave no valid MRZ (photos)

        if not find_and_parse(out).valid:
            out += "\n" + pytesseract.image_to_string(img, config=cfg)
        return out
    return pytesseract.image_to_string(img, config="--psm 6")


def classify(text: str) -> str:
    t = text.upper()
    if "IDENTITY CARD" in t or re.search(r"\bID[A-Z<]{3}[A-Z0-9<]{9}\d", t.replace(" ", "")):
        return "id_card"
    if "DRIVING LICENCE" in t or "DRIVING LICENSE" in t:
        return "driving_licence"
    if "VEHICLE REGISTRATION" in t:
        return "vehicle_registration"
    return "unknown"


# ---------------------------------------------------------------- upload safety
MAGIC = {".pdf": [b"%PDF-"], ".jpg": [b"\xff\xd8\xff"], ".jpeg": [b"\xff\xd8\xff"], ".png": [b"\x89PNG"]}
ACTIVE_PDF = {b"/JavaScript": "embedded JavaScript", b"/JS": "embedded JavaScript", b"/Launch": "launch action",
              b"/EmbeddedFile": "embedded file", b"/RichMedia": "rich media (Flash)", b"/XFA": "XFA form",
              b"/AA": "automatic action"}


def safety_check(path: Path, max_bytes: int = 15 * 1024 * 1024) -> list[str]:
    """Static checks before anything opens the file. Not an antivirus: production plugs ClamAV / ICAP in here."""
    data = path.read_bytes()
    issues = []
    ext = path.suffix.lower()
    if ext not in MAGIC:
        return [f"file type {ext or '(none)'} is not accepted"]
    if not any(data.startswith(m) for m in MAGIC[ext]):
        issues.append(f"content is not a real {ext[1:].upper()} file (signature {data[:8]!r})")
    if len(data) > max_bytes:
        issues.append(f"file is {len(data) / 1e6:.1f} MB, limit {max_bytes / 1e6:.0f} MB")
    if ext == ".pdf":
        for token, what in ACTIVE_PDF.items():
            if re.search(re.escape(token) + rb"[\s/<(\[]", data):
                issues.append(f"active content: {what}")
    return sorted(set(issues))


def _is_hidden(ch: dict, page_w: float, page_h: float) -> str | None:
    col = ch.get("non_stroking_color")
    vals = list(col) if isinstance(col, (list, tuple)) else ([col] if isinstance(col, (int, float)) else [])
    if vals and ((len(vals) in (1, 3) and min(vals) >= 0.95) or (len(vals) == 4 and max(vals) <= 0.05)):
        return "white text"
    if ch.get("size", 10) < 4:
        return "text smaller than 4 pt"
    if ch["x1"] < 0 or ch["x0"] > page_w or ch["bottom"] < 0 or ch["top"] > page_h:
        return "text outside the page"
    return None


def _hidden_runs(chars: list[dict], page_no: int, w: float, h: float) -> list[dict]:
    runs: list[dict] = []
    for ch in chars:
        why = _is_hidden(ch, w, h)
        if not why:
            continue
        if runs and runs[-1]["reason"] == why and abs(runs[-1]["_top"] - ch["top"]) < 2:
            r = runs[-1]
            r["text"] += ch["text"]
            r["bbox"][2] = max(r["bbox"][2], ch["x1"])
        else:
            runs.append({"page": page_no, "reason": why, "text": ch["text"], "_top": ch["top"],
                         "bbox": [ch["x0"], ch["top"], ch["x1"], ch["bottom"]], "page_size": [w, h]})
    for r in runs:
        r.pop("_top")
        r["bbox"] = [round(v, 1) for v in r["bbox"]]
    return runs


def _inside(ch: dict, bbox: list) -> bool:
    cx, cy = (ch["x0"] + ch["x1"]) / 2, (ch["top"] + ch["bottom"]) / 2
    return bbox[0] - 0.5 <= cx <= bbox[2] + 0.5 and bbox[1] - 0.5 <= cy <= bbox[3] + 0.5


def _confirm_hidden(pdf_path: Path, page_index: int, runs: list[dict]) -> list[dict]:
    """White text is only hidden when what is behind it is white too: check the rendered page."""
    if not any(r["reason"] == "white text" for r in runs):
        return runs
    k = 2.0
    img = Image.open(io.BytesIO(render_png(pdf_path, page_index, int(72 * k)))).convert("L")
    out = []
    for r in runs:
        if r["reason"] != "white text":
            out.append(r)
            continue
        x0, y0, x1, y1 = [int(v * k) for v in r["bbox"]]
        region = img.crop((max(0, x0), max(0, y0), max(x0 + 1, x1), max(y0 + 1, y1)))
        px = list(region.getdata())
        if px and sum(v > 235 for v in px) / len(px) > 0.97:
            out.append(r)
    return out


def _image_to_pdf(path: Path) -> tuple[Path, dict]:
    """Photos and image files are wrapped into a one-page PDF so the rest of the pipeline is the same."""
    from . import config

    img = Image.open(path)
    exif = {}
    try:
        from PIL.ExifTags import TAGS

        exif = {TAGS.get(k, str(k)): str(v) for k, v in (img.getexif() or {}).items()
                if TAGS.get(k) in ("Make", "Model", "Software", "DateTime")}
    except Exception:
        pass
    CACHE.mkdir(exist_ok=True)
    out = CACHE / (hashlib.sha256(path.read_bytes()).hexdigest()[:16] + ".pdf")
    if not out.exists():
        rgb = img.convert("RGB")
        rgb.thumbnail((config.MAX_IMAGE_PX, config.MAX_IMAGE_PX))   # phone photos are 12+ MP: too big for OCR
        rgb.save(out, "PDF", resolution=200.0)
    return out, exif


def load(path: Path) -> Document:
    data = path.read_bytes()
    doc = Document(name=path.name, path=path, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
    if path.suffix.lower() in IMAGE_TYPES:
        doc.source_format, doc.original_path = IMAGE_TYPES[path.suffix.lower()], path
        try:
            doc.path, doc.exif = _image_to_pdf(path)
        except Exception as e:
            doc.processing_errors.append(f"cannot open image: {e}")
            return doc
    try:
        with pdfplumber.open(str(doc.path)) as pdf:
            root = pdf.doc.catalog
            acro = root.get("AcroForm") if hasattr(root, "get") else None
            doc.signed = bool(acro) and "SigFlags" in str(acro)
            for i, p in enumerate(pdf.pages):
                w, h = float(p.width), float(p.height)
                hidden = _confirm_hidden(doc.path, i, _hidden_runs(p.chars, i + 1, w, h))
                if hidden:
                    def keep(o, runs=hidden):
                        return o.get("object_type") != "char" or not any(_inside(o, r["bbox"]) for r in runs)
                    visible = p.filter(keep)
                else:
                    visible = p
                doc.pages.append(Page(i + 1, visible.extract_text() or "", w, h,
                                      raw_text=p.extract_text() or "", hidden=hidden))
    except Exception as e:  # a broken file is a finding, not a crash
        doc.processing_errors.append(f"cannot open PDF: {e}")
        return doc
    doc.has_text_layer = sum(len(p.text.strip()) for p in doc.pages) > 40
    doc.trust = "SIGNED" if doc.signed else ("TEXT_LAYER" if doc.has_text_layer else "SCAN")
    for i, p in enumerate(doc.pages):
        try:
            p.phash = dhash(doc.page_png(i, dpi=100))
        except Exception as e:
            doc.processing_errors.append(f"page {i + 1}: render failed: {e}")
    if not doc.has_text_layer:
        if not HAS_TESSERACT:
            doc.processing_errors.append("scan without text layer and no OCR engine installed")
        for i in range(len(doc.pages)):
            from . import config

            png = doc.page_png(i, dpi=config.OCR_DPI)
            doc.ocr_text += ocr(png) + "\n"
            doc.mrz_text += ocr(png, mrz=True) + "\n"
    doc.doc_type = classify(doc.text + "\n" + doc.mrz_text)
    doc.text_hash = text_fingerprint(doc.text) if doc.has_text_layer else ""
    return doc
