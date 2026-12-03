"""Numeric values of a text, read with either decimal convention.

Ported from app/rag/mediation.py on the claim-mediation branch, which config
B's base does not have, so the evidence review can compare values instead of
lexical tokens (EVIDENCE_NUMBER_NORMALIZATION).
"""
from __future__ import annotations

import re
from typing import List

_CITATION_RE = re.compile(r"\[((?:D|W)\d+)\]")


_NUMBER_RE = re.compile(
    r"(?<![\w.,])("
    r"\d{1,3}(?:[    ]\d{3})+(?:[.,]\d+)?"  # 1 234 or 1 234,5
    r"|\d+(?:[.,]\d+)*"                                    # 1234, 1.234, 1,234.5, 12,5
    r")(?!\w)"
)


def _canonical(value: str) -> str:
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value.lstrip("0") or "0"


def _number_readings(token: str) -> set[str]:
    """All plausible canonical values of a number written with either convention."""
    token = re.sub(r"[    ]", "", token)
    readings: set[str] = set()
    separators = [char for char in token if char in ".,"]
    if not separators:
        return {_canonical(token)}
    last = max(token.rfind("."), token.rfind(","))
    integer, fraction = token[:last], token[last + 1:]
    integer_digits = re.sub(r"[.,]", "", integer)
    # Reading 1: the last separator is decimal and the others group thousands.
    readings.add(_canonical(f"{integer_digits}.{fraction}"))
    # Reading 2: every separator groups thousands (only valid with 3-digit groups).
    groups = re.split(r"[.,]", token)
    if len(set(separators)) == 1 and all(len(group) == 3 for group in groups[1:]):
        readings.add(_canonical("".join(groups)))
    return readings


def normalized_numbers(text: str) -> List[set[str]]:
    """Numbers in ``text`` as sets of readings, ignoring citation markers and units."""
    plain = _CITATION_RE.sub("", text or "")
    return [_number_readings(match.group(1)) for match in _NUMBER_RE.finditer(plain)]
