"""ICAO 9303 TD1 (ID card, 3 lines x 30) MRZ: build and parse with check-digit validation.

Check digits make the MRZ self-verifying: a field whose check digit matches was
read correctly, even from a scan or a phone photo. This is the "arithmetic of
the document" that runs before any LLM.

Layout:
  line 1: doc code(2) issuing state(3) document number(9) check(1) optional data(15) - the PIN lives here
  line 2: birth(6) check(1) sex(1) expiry(6) check(1) nationality(3) optional(11) composite check(1)
  line 3: SURNAME<<GIVEN<NAMES
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

_WEIGHTS = (7, 3, 1)


def _char_value(c: str) -> int:
    if c.isdigit():
        return int(c)
    if c == "<":
        return 0
    if "A" <= c <= "Z":
        return ord(c) - 55
    raise ValueError(f"invalid MRZ char {c!r}")


def check_digit(data: str) -> str:
    return str(sum(_char_value(c) * _WEIGHTS[i % 3] for i, c in enumerate(data)) % 10)


def _pad(s: str, n: int) -> str:
    s = re.sub(r"[^A-Z0-9<]", "<", s.upper().replace(" ", "<"))
    return (s + "<" * n)[:n]


def build_td1(*, country: str, surname: str, given_names: str, number: str, personal_number: str,
              nationality: str, dob: date, sex: str, expiry: date) -> tuple[str, str, str]:
    num = _pad(number, 9)
    l1 = "ID" + _pad(country, 3) + num + check_digit(num) + _pad(personal_number, 15)
    dob_s, exp_s = dob.strftime("%y%m%d"), expiry.strftime("%y%m%d")
    l2 = dob_s + check_digit(dob_s) + sex + exp_s + check_digit(exp_s) + _pad(nationality, 3) + "<" * 11
    l2 += check_digit(l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29])
    l3 = _pad(f"{surname}<<{given_names}", 30)
    return l1, l2, l3


@dataclass
class MrzResult:
    found: bool
    valid: bool = False
    fields: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    lines: list = field(default_factory=list)


def _yymmdd(s: str, future: bool) -> str | None:
    try:
        yy, mm, dd = int(s[0:2]), int(s[2:4]), int(s[4:6])
    except ValueError:
        return None
    this = date.today().year % 100
    century = 2000 if (future or yy <= this) else 1900
    try:
        return date(century + yy, mm, dd).isoformat()
    except ValueError:
        return None


_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"})
_TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"})


def _fix_line2(l2: str) -> str:
    """OCR confuses O/0, I/1 ...; the TD1 layout says which positions are digits and which letters."""
    def d(s):
        return s.translate(_TO_DIGIT)

    return d(l2[0:7]) + l2[7] + d(l2[8:15]) + l2[15:18].translate(_TO_ALPHA) + l2[18:29] + d(l2[29:30])


def find_and_parse(text: str) -> MrzResult:
    """Find a TD1 MRZ in free text (text layer or OCR output) and validate it."""
    cleaned = [re.sub(r"[^A-Z0-9<]", "", re.sub(r"\s+", "", ln).upper().replace("«", "<"))
               for ln in text.splitlines()]
    cand = [ln for ln in cleaned if len(ln) >= 24]
    first = None
    for i in range(len(cand) - 2):
        l1, l2, l3 = cand[i], cand[i + 1], cand[i + 2]
        if l1.startswith("I") and "<<" in l3:
            r = parse_td1((l1 + "<" * 30)[:30], _fix_line2((l2 + "<" * 30)[:30]), (l3 + "<" * 30)[:30])
            if r.valid:
                return r
            first = first or r
    return first or MrzResult(found=False)


def parse_td1(l1: str, l2: str, l3: str) -> MrzResult:
    names = l3.split("<<", 1)
    checks = {
        "document_number": check_digit(l1[5:14]) == l1[14],
        "date_of_birth": check_digit(l2[0:6]) == l2[6],
        "date_of_expiry": check_digit(l2[8:14]) == l2[14],
        "composite": check_digit(l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]) == l2[29],
    }
    fields = {
        "surname": names[0].replace("<", " ").strip(),
        "given_names": re.sub(r"\s+", " ", names[1].replace("<", " ").strip()) if len(names) > 1 else "",
        "document_number": l1[5:14].replace("<", ""),
        "personal_number": l1[15:30].replace("<", ""),
        "date_of_birth": _yymmdd(l2[0:6], future=False),
        "sex": l2[7],
        "date_of_expiry": _yymmdd(l2[8:14], future=True),
        "nationality": l2[15:18].replace("<", ""),
    }
    return MrzResult(found=True, valid=all(checks.values()), fields=fields, checks=checks, lines=[l1, l2, l3])
