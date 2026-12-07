"""Field extraction with independent readings and reconciliation.

Per field the result carries a status that says *why* we may rely on it - shown
instead of a model's self-reported "confidence", which nobody can audit:
  FACT        - the document verified it itself (MRZ check digits on the ID card)
  GROUNDED    - born-digital text layer, and the value literally occurs in it
  AGREED      - scan or photo: two independent readings (OCR+LLM and vision) agree
  DISAGREED   - scan: the readings differ -> goes to an operator, never averaged
  UNVERIFIED  - one reading only, or the value is not found in the text layer
  MISSING     - nobody found it
"""
from __future__ import annotations

import hashlib
import re
from datetime import date, datetime

from . import llm, mrz
from .intake import HAS_TESSERACT, Document, ocr

RELIABLE = {"FACT", "GROUNDED", "AGREED"}
DATE_FIELDS = {"date_of_birth", "date_of_issue", "date_of_expiry"}
CODE_FIELDS = {"document_number", "personal_number", "licence_number", "plate_number", "vin",
               "certificate_number"}  # compared without spaces and dashes

_S = {"type": ["string", "null"]}
_D = {"type": ["string", "null"], "description": "YYYY-MM-DD"}

SCHEMAS = {
    "id_card": {
        "type": "object",
        "properties": {
            "surname": _S, "given_names": _S, "document_number": _S,
            "personal_number": {"type": ["string", "null"], "description": "PIN / FIN, 7 characters"},
            "date_of_birth": _D, "sex": {"type": ["string", "null"], "enum": ["M", "F", "X", None]},
            "date_of_expiry": _D,
            "nationality": {"type": ["string", "null"], "description": "ISO 3166 alpha-3 code"},
        },
        "required": ["surname", "given_names", "document_number", "personal_number", "date_of_birth", "sex",
                     "date_of_expiry", "nationality"],
    },
    "driving_licence": {
        "type": "object",
        "properties": {
            "surname": _S, "given_names": _S, "date_of_birth": _D, "date_of_issue": _D, "date_of_expiry": _D,
            "licence_number": _S,
            "categories": {"type": "array", "items": {"type": "string"},
                           "description": "licence categories exactly as printed, e.g. [\"B1\", \"B\", \"C1\"]"},
        },
        "required": ["surname", "given_names", "date_of_birth", "date_of_issue", "date_of_expiry",
                     "licence_number", "categories"],
    },
    "vehicle_registration": {
        "type": "object",
        "properties": {
            "certificate_number": _S, "plate_number": _S,
            "vin": {"type": ["string", "null"], "description": "17-character vehicle identification number"},
            "make_model": _S, "year": {"type": ["integer", "null"]}, "colour": _S,
            "vehicle_category": {"type": ["string", "null"], "description": "licence category the vehicle needs: A, B, C, D..."},
            "owner_name": {"type": ["string", "null"], "description": "SURNAME GIVEN NAMES"},
            "owner_personal_number": _S,
        },
        "required": ["certificate_number", "plate_number", "vin", "make_model", "year", "vehicle_category",
                     "owner_name", "owner_personal_number"],
    },
}
CRITICAL = {
    "id_card": ["surname", "given_names", "personal_number", "date_of_birth", "date_of_expiry"],
    "driving_licence": ["surname", "given_names", "date_of_birth", "date_of_expiry", "licence_number", "categories"],
    "vehicle_registration": ["certificate_number", "plate_number", "vin", "make_model", "vehicle_category",
                             "owner_name"],
}
LABELS = {
    "id_card": "an identity card",
    "driving_licence": "a driving licence",
    "vehicle_registration": "a vehicle registration certificate",
}
SYSTEM = {
    "id_card": "You extract fields from the front side of an identity card for a motor-insurance application. "
               "Read the printed visual zone, not the machine-readable lines at the bottom. Dates as YYYY-MM-DD.",
    "driving_licence": "You extract fields from a driving licence for a motor-insurance application. Fields are "
                       "numbered as in the EU model (1 surname, 2 given names, 3 birth, 4a issue, 4b expiry, "
                       "5 number, 9 categories). Dates as YYYY-MM-DD. Categories exactly as printed.",
    "vehicle_registration": "You extract fields from a vehicle registration certificate for a motor-insurance "
                            "application. Copy the plate number and VIN exactly as printed; never correct them.",
}

NATIONALITY = {"UTOPIAN": "UTO"}


# ---------------------------------------------------------------- normalisation
def norm_date(s) -> str | None:
    if not s:
        return None
    s = str(s).strip().upper()
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%d %b %Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def norm_text(s) -> str | None:
    if s is None:
        return None
    return re.sub(r"\s+", " ", str(s)).strip().upper() or None


def norm_code(s) -> str | None:
    if s is None:
        return None
    return re.sub(r"[^A-Z0-9]", "", str(s).upper()) or None


def norm_categories(v) -> list[str]:
    if v is None:
        return []
    items = v if isinstance(v, list) else re.split(r"[,;\s]+", str(v))
    out = {re.sub(r"[^A-Z0-9]", "", str(i).upper()) for i in items}
    return sorted(x for x in out if x)


def normalise(doc_type: str, raw: dict) -> dict:
    if not raw:
        return {}
    out = {}
    for k, v in raw.items():
        if k in DATE_FIELDS:
            out[k] = norm_date(v)
        elif k in CODE_FIELDS or k == "owner_personal_number":
            out[k] = norm_code(v)
        elif k == "categories":
            out[k] = norm_categories(v)
        elif k == "year":
            try:
                out[k] = int(v) if v not in (None, "") else None
            except (TypeError, ValueError):
                out[k] = None
        elif k == "nationality":
            t = norm_text(v)
            out[k] = NATIONALITY.get(t, t)
        elif k == "vehicle_category":
            out[k] = norm_code(v)
        else:
            out[k] = norm_text(v)
    return out


# ---------------------------------------------------------------- mock readers (offline)
def _after(lines: list[str], label: str) -> str | None:
    for i, ln in enumerate(lines):
        if ln.strip().lower().startswith(label.lower()):
            rest = ln.strip()[len(label):].strip(" :.")
            if rest:
                return rest
            for nxt in lines[i + 1:i + 3]:
                if nxt.strip():
                    return nxt.replace("PHOTO", "").strip()
    return None


MOCK_LABELS = {
    "id_card": {"surname": "Surname", "given_names": "Given names", "document_number": "Document No",
                "personal_number": "Personal No", "date_of_birth": "Date of birth", "sex": "Sex",
                "date_of_expiry": "Date of expiry", "nationality": "Nationality"},
    "driving_licence": {"surname": "1. Surname", "given_names": "2. Given names", "date_of_birth": "3. Date of birth",
                        "date_of_issue": "4a. Date of issue", "date_of_expiry": "4b. Date of expiry",
                        "licence_number": "5. Licence No", "categories": "9. Categories"},
    "vehicle_registration": {"certificate_number": "Certificate No", "plate_number": "Registration plate",
                             "vin": "VIN", "make_model": "Make / model", "year": "Year of manufacture",
                             "colour": "Colour", "vehicle_category": "Vehicle category", "owner_name": "Owner",
                             "owner_personal_number": "Owner personal No"},
}


def mock_read(doc_type: str, text: str) -> dict:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    out = {}
    for f, label in MOCK_LABELS[doc_type].items():
        v = _after(lines, label)
        if f == "sex" and v:
            v = v[:1]
        if f == "owner_name" and v and v.lower().startswith("personal"):
            v = None
        out[f] = v
    return out


# ---------------------------------------------------------------- grounding
def _variants(field: str, v) -> list[str]:
    if v is None:
        return []
    if field in DATE_FIELDS:
        d = date.fromisoformat(v)
        return [d.strftime("%d.%m.%Y"), d.isoformat(), d.strftime("%d/%m/%Y"), d.strftime("%d %b %Y").upper()]
    if field == "nationality":
        return [v] + [k for k, c in NATIONALITY.items() if c == v]
    return [str(v)]


def grounded(field: str, v, text: str) -> bool:
    hay = re.sub(r"\s+", " ", text.upper())
    if field in CODE_FIELDS or field in ("owner_personal_number", "vehicle_category"):
        squashed = re.sub(r"[^A-Z0-9]", "", hay)
        return bool(v) and str(v) in squashed
    if field == "categories":
        tokens = set(re.findall(r"[A-Z0-9]+", hay))
        return bool(v) and all(c in tokens for c in v)
    return any(x.upper() in hay for x in _variants(field, v))


def same(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return sorted(a) == sorted(b)
    return a == b


# ---------------------------------------------------------------- channels
def read_text_channel(doc: Document, calls: list) -> dict:
    src = doc.text
    out, call = llm.structured(
        f"extract_{doc.doc_type}", SYSTEM[doc.doc_type],
        f"<document name=\"{doc.name}\" source=\"{'text layer' if doc.has_text_layer else 'OCR'}\">\n{src}\n</document>",
        SCHEMAS[doc.doc_type], mock=lambda: mock_read(doc.doc_type, src))
    calls.append(call)
    return normalise(doc.doc_type, out)


def read_vision_channel(doc: Document, calls: list) -> dict | None:
    images = [doc.page_png(i, dpi=200) for i in range(len(doc.pages))]

    def mock():
        if not HAS_TESSERACT:
            return {}
        # Offline stand-in for a vision model: a second, independent OCR pass at another resolution.
        return mock_read(doc.doc_type, "\n".join(ocr(doc.page_png(i, dpi=250)) for i in range(len(doc.pages))))

    out, call = llm.structured(
        f"extract_{doc.doc_type}", SYSTEM[doc.doc_type],
        f"<document name=\"{doc.name}\" source=\"page images\">The page images above are the document."
        f"</document>", SCHEMAS[doc.doc_type], images=images, mock=mock)
    calls.append(call)
    return normalise(doc.doc_type, out)


_CACHE: dict[str, dict] = {}   # sha256 + model -> extraction: the prefill step and the check step read once


def extract(doc: Document) -> dict:
    key = hashlib.sha256(f"{doc.sha256}|{llm.provider_info()}".encode()).hexdigest()
    if key in _CACHE:
        return {**_CACHE[key], "cached": True}
    calls: list = []
    result = {"doc_type": doc.doc_type, "trust": doc.trust, "fields": {}, "mrz": None, "calls": []}
    if doc.doc_type not in SCHEMAS:
        return result
    text_read = read_text_channel(doc, calls)
    vision_read = read_vision_channel(doc, calls) if doc.trust == "SCAN" else None
    mrz_fields = {}
    if doc.doc_type == "id_card":
        m = mrz.find_and_parse(doc.text if doc.has_text_layer else doc.mrz_text)
        result["mrz"] = {"found": m.found, "valid": m.valid, "checks": m.checks, "lines": m.lines}
        if m.valid:
            mrz_fields = normalise("id_card", m.fields)

    for f in SCHEMAS[doc.doc_type]["properties"]:
        a = text_read.get(f)
        b = vision_read.get(f) if vision_read is not None else None
        entry = {"text": a, "vision": b, "mrz": mrz_fields.get(f), "critical": f in CRITICAL[doc.doc_type]}
        if mrz_fields.get(f) not in (None, ""):
            # MRZ check digits passed: the value is a fact; the visual zone is compared to it.
            entry["value"], entry["status"] = mrz_fields[f], "FACT"
            viz = a if a is not None else b
            entry["viz_matches_mrz"] = None if viz is None else _eq(f, viz, mrz_fields[f])
        elif doc.trust in ("TEXT_LAYER", "SIGNED"):
            entry["value"] = a
            entry["status"] = ("MISSING" if a in (None, [], "") else
                               "GROUNDED" if grounded(f, a, doc.text) else "UNVERIFIED")
        else:
            if a in (None, []) and b in (None, []):
                entry["value"], entry["status"] = None, "MISSING"
            elif a in (None, []) or b in (None, []):
                entry["value"], entry["status"] = (a if a not in (None, []) else b), "UNVERIFIED"
            elif same(a, b):
                entry["value"], entry["status"] = a, "AGREED"
            else:
                entry["value"], entry["status"] = None, "DISAGREED"
        result["fields"][f] = entry
    result["calls"] = [c.__dict__ for c in calls]
    _CACHE[key] = result
    return result


def _eq(field: str, a, b) -> bool:
    if field in ("surname", "given_names"):
        return re.sub(r"[^A-Z]", "", str(a).upper()) == re.sub(r"[^A-Z]", "", str(b).upper())
    return same(a, b)
