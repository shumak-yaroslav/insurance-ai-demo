"""Compulsory motor insurance certificate (UC1 step 3): approved, verified fields only.

Values come from the documents, never from the hand-typed form: where the form
differs, the certificate shows the document's value and records the correction.
"""
from __future__ import annotations

import io
from datetime import date, timedelta

from . import config, registry
from .extract import RELIABLE


class CannotIssue(Exception):
    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def _docs(payload: dict) -> dict:
    return {d["slot"]: d for d in payload["documents"] if d["doc_type"] == d["slot"]}


def _v(docs, slot, field):
    f = docs.get(slot, {}).get("fields", {}).get(field) or {}
    return (f.get("value"), f.get("status"), slot) if f.get("status") in RELIABLE else (None, f.get("status"), slot)


def _plate(p: str | None) -> str | None:
    return f"{p[:2]}-{p[2:4]}-{p[4:]}" if p and len(p) == 7 else p


def readiness(case_id: str) -> dict:
    """Can the certificate be issued now, and with which values?"""
    case = registry.get_case(case_id)
    if not case:
        raise KeyError(case_id)
    payload = case["payload"]
    pol_rules = _policy_rules()
    reasons = []
    rows = registry.findings(case_id)
    pending = [r for r in rows if r["status"] == "PROPOSED" and r["severity"] != "info"]
    if pending:
        reasons.append(f"{len(pending)} finding(s) still wait for an operator verdict")
    blocking = [r for r in rows if r["status"] in ("CONFIRMED", "PARTLY")
                and pol_rules.get(r["rule_id"], {}).get("blocks_certificate")]
    for r in blocking:
        reasons.append(f"confirmed: {r['title']} - {r['detail']}")

    docs = _docs(payload)
    who = "id_card" if "id_card" in docs else "driving_licence"
    given, surname = _v(docs, who, "given_names"), _v(docs, who, "surname")
    start = date.fromisoformat(payload["application"]["policy_start"])
    end = _add_months(start, 12) - timedelta(days=1)
    values = {
        "policyholder": (f"{surname[0]} {given[0]}" if surname[0] and given[0] else None, surname[1], who),
        "personal_number": _v(docs, "id_card", "personal_number"),
        "vehicle": _v(docs, "vehicle_registration", "make_model"),
        "plate_number": _v(docs, "vehicle_registration", "plate_number"),
        "vin": _v(docs, "vehicle_registration", "vin"),
        "driver_categories": _v(docs, "driving_licence", "categories"),
    }
    missing = [k for k, (v, _, _) in values.items() if not v]
    if missing:
        reasons.append("not verified on the documents: " + ", ".join(missing))
    form = payload["application"]["form"]
    corrections = []
    from .extract import norm_code

    if values["plate_number"][0] and norm_code(form.get("plate_number")) != values["plate_number"][0]:
        corrections.append({"field": "plate_number", "form": form.get("plate_number"),
                            "certificate": _plate(values["plate_number"][0]), "source": "vehicle_registration"})
    return {"ready": not reasons, "reasons": reasons,
            "values": {k: {"value": (_plate(v) if k == "plate_number" else v), "status": s, "source": src}
                       for k, (v, s, src) in values.items()},
            "period": [start.isoformat(), end.isoformat()], "corrections": corrections,
            "decision": payload["decision"]["outcome"], "certificate": registry.get_certificate(case_id)}


def _add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    import calendar

    return date(d.year + y, m + 1, min(d.day, calendar.monthrange(d.year + y, m + 1)[1]))


def _policy_rules() -> dict:
    from .pipeline import policy

    return policy()["rules"]


def issue(case_id: str, actor: str, comment: str, mode: str = "operator") -> dict:
    r = readiness(case_id)
    if not r["ready"]:
        raise CannotIssue(r["reasons"])
    if mode == "operator" and not comment.strip():
        raise CannotIssue(["a comment is required: what the operator checked before issuing"])
    number = registry.next_certificate_number()
    vals = {k: v["value"] for k, v in r["values"].items()}
    config.GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    path = config.GENERATED_DIR / f"{number}.pdf"
    path.write_bytes(render_pdf(number, vals, r["period"], issued_by=actor, mode=mode))
    cert = {"number": number, "values": r["values"], "period": r["period"], "corrections": r["corrections"],
            "mode": mode, "issued_by": actor, "comment": comment, "file": path.name}
    registry.save_certificate(case_id, cert)
    with registry.db() as con:
        registry.audit(con, case_id, actor, f"certificate:issued:{mode}",
                       {"number": number, "corrections": r["corrections"], "comment": comment})
    return registry.get_certificate(case_id)


def render_pdf(number: str, v: dict, period: list[str], *, issued_by: str, mode: str) -> bytes:
    from reportlab.lib.pagesizes import A5, landscape
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    size = landscape(A5)
    w, h = size
    c = canvas.Canvas(buf, pagesize=size)
    c.setTitle(f"Compulsory Motor Insurance Certificate {number}")
    c.setProducer("Insurance AI demo")
    c.setFillColorRGB(0.04, 0.15, 0.25)
    c.rect(0, h - 22 * mm, w, 22 * mm, fill=1, stroke=0)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(12 * mm, h - 12 * mm, "Compulsory Motor Insurance Certificate")
    c.setFont("Helvetica", 9)
    c.drawString(12 * mm, h - 18 * mm, f"No. {number}")
    c.drawRightString(w - 12 * mm, h - 12 * mm, "SYNTHETIC SPECIMEN - NOT A VALID POLICY")
    c.setFillColorRGB(0, 0, 0)
    fmt = lambda s: date.fromisoformat(s).strftime("%d.%m.%Y")  # noqa: E731
    rows = [("Policyholder", v["policyholder"]), ("Personal No.", v["personal_number"]),
            ("Vehicle", v["vehicle"]), ("Plate No.", v["plate_number"]), ("VIN", v["vin"]),
            ("Period", f"{fmt(period[0])} - {fmt(period[1])}"),
            ("Driver categories", ", ".join(v["driver_categories"] or []))]
    y = h - 36 * mm
    for label, value in rows:
        c.setFont("Helvetica", 9)
        c.setFillColorRGB(0.4, 0.45, 0.5)
        c.drawString(12 * mm, y, label)
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(55 * mm, y, str(value or ""))
        y -= 9 * mm
    c.setFont("Helvetica", 7.5)
    c.setFillColorRGB(0.4, 0.45, 0.5)
    how = "issued automatically: every check passed" if mode == "automatic" else f"approved by operator {issued_by}"
    c.drawString(12 * mm, 10 * mm, f"Values taken from verified documents only; {how}. "
                 f"Generated {date.today().strftime('%d.%m.%Y')}.")
    c.showPage()
    c.save()
    return buf.getvalue()
