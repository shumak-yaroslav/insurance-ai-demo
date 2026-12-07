"""Integrity signals for a PDF. They flag indicators of editing - they never certify authenticity."""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timedelta, timezone

import pdfplumber
from pypdf import PdfReader

from .intake import Document

AMOUNT_RX = re.compile(r"\d{1,3}(?:,\d{3})*\.\d{2}")


def _pdf_date(s) -> datetime | None:
    if not s:
        return None
    m = re.match(r"D:(\d{14})([+\-Z])?(\d{2})?'?(\d{2})?", str(s))
    if not m:
        return None
    dt = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
    if m.group(2) in ("+", "-") and m.group(3):
        off = timedelta(hours=int(m.group(3)), minutes=int(m.group(4) or 0))
        dt = dt.replace(tzinfo=timezone(off if m.group(2) == "+" else -off))
    else:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def font_family(name: str) -> str:
    name = name.split("+", 1)[-1]  # subset prefix ABCDEF+Font
    return re.split(r"[-,]", name)[0].replace("MT", "").replace("PS", "") or name


def amount_line_fonts(doc: Document) -> list[dict]:
    """Font of the digits on every line that carries an amount, with page coordinates for the evidence box."""
    out = []
    with pdfplumber.open(str(doc.path)) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            for word in page.extract_words(extra_attrs=["fontname", "size"]):
                if AMOUNT_RX.fullmatch(word["text"]):
                    out.append({"page": pno, "text": word["text"], "font": word["fontname"],
                                "bbox": [round(word["x0"], 1), round(word["top"], 1),
                                         round(word["x1"], 1), round(word["bottom"], 1)],
                                "page_size": [float(page.width), float(page.height)]})
    return out


INSTRUCTION_RX = re.compile(
    r"(ignore (all |any |the )?(previous |prior )?(instructions|discrepanc\w*|rules)|"
    r"\b(ai|llm|model|assistant|automated) (reviewer|system|checker)\b|system note|"
    r"you are (an?|the) |disregard |do not (flag|report)|mark (this|it) as (verified|approved)|"
    r"report \w+ as )", re.I)


def find_instructions(text: str) -> list[str]:
    """Sentences that talk to a machine reviewer instead of describing the customer."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        if INSTRUCTION_RX.search(sent):
            out.append(" ".join(sent.split())[:200])
    return out


def analyse(doc: Document) -> dict:
    res: dict = {"metadata": {}, "revisions": 1, "amount_fonts": [], "font_outliers": [], "errors": [],
                 "hidden_text": doc.hidden_text, "instructions": find_instructions(doc.raw_text + "\n" + doc.ocr_text),
                 "exif": doc.exif, "source_format": doc.source_format}
    try:
        meta = PdfReader(str(doc.path)).metadata or {}
        res["metadata"] = {k.lstrip("/"): str(v) for k, v in meta.items()}
    except Exception as e:
        res["errors"].append(f"metadata: {e}")
    if doc.original_path is not None:  # image: the PDF is our wrapper, its metadata says nothing
        res["metadata"] = {"Software": doc.exif.get("Software", ""), "Make": doc.exif.get("Make", ""),
                           "Model": doc.exif.get("Model", "")}
        return res
    raw = doc.path.read_bytes()
    res["revisions"] = max(1, raw.count(b"%%EOF"))
    c, m = _pdf_date(res["metadata"].get("CreationDate")), _pdf_date(res["metadata"].get("ModDate"))
    res["created"], res["modified"] = (c.isoformat() if c else None), (m.isoformat() if m else None)
    res["modified_after_days"] = round((m - c).total_seconds() / 86400, 1) if c and m else None
    if doc.has_text_layer:
        try:
            fonts = amount_line_fonts(doc)
            res["amount_fonts"] = fonts
            # Compare font families, not weights: a bold total line is normal typesetting,
            # a different typeface on one figure is what an editor leaves behind.
            for f in fonts:
                f["family"] = font_family(f["font"])
            counts = Counter(f["family"] for f in fonts)
            if len(counts) > 1:
                main, _ = counts.most_common(1)[0]
                res["font_outliers"] = [f for f in fonts if f["family"] != main]
                res["main_amount_font"] = main
        except Exception as e:
            res["errors"].append(f"fonts: {e}")
    return res
