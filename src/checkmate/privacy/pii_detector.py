"""Zero-logging Korean PII detector with target-address exclusion."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable

from checkmate.rules.parsers import normalize_address

logger = logging.getLogger(__name__)

_RRN_RE = re.compile(r"\b\d{6}\s*[-‐‑–—]\s*[1-4]\d{6}\b|\b\d{6}\s*[-‐‑–—]\s*[1-4]\*{6}\b")
_PHONE_RE = re.compile(r"\b(?:01[016789]|02|0[3-6][1-5]|070)\s*[-.]\s*\d{3,4}\s*[-.]\s*\d{4}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ACCOUNT_RE = re.compile(r"\b\d{3,4}-\d{2,6}-\d{4,7}(?:-\d{1,3})?\b")
_LABELED_PARTY_ADDR_RE = re.compile(
    r"(?:임대인|임차인|사업주|근로자)\s*(?:주소|자택|거주지)\s*[:：]\s*([^\n/]+)"
)


@dataclass(frozen=True)
class PiiMatch:
    """Detected PII span without logging raw values."""

    category: str
    text: str
    start: int
    end: int


def detect_pii(
    text: str,
    known_names: Iterable[str] = (),
    known_addresses: Iterable[str] = (),
    target_address: str = "",
) -> list[PiiMatch]:
    """Detect Korean PII spans while excluding the leased property target_address.

    Note: Logs only aggregate category counts, never raw matched PII strings.
    """
    matches: list[PiiMatch] = []
    seen_spans: set[tuple[int, int]] = set()
    norm_target = normalize_address(target_address) if target_address else ""

    def _add(category: str, span_text: str, start: int, end: int) -> None:
        if not span_text.strip():
            return
        if (start, end) in seen_spans:
            return
        seen_spans.add((start, end))
        matches.append(PiiMatch(category=category, text=span_text, start=start, end=end))

    for category, pattern in (
        ("RRN", _RRN_RE),
        ("PHONE", _PHONE_RE),
        ("EMAIL", _EMAIL_RE),
        ("BANK_ACCOUNT", _ACCOUNT_RE),
    ):
        for m in pattern.finditer(text):
            _add(category, m.group(0), m.start(), m.end())

    for name in known_names:
        clean = name.strip()
        if len(clean) < 2:
            continue
        for m in re.finditer(re.escape(clean), text):
            _add("NAME", m.group(0), m.start(), m.end())

    for m in _LABELED_PARTY_ADDR_RE.finditer(text):
        candidate = re.split(r"\s{2,}", m.group(1).strip())[0].strip()
        if len(candidate) < 4:
            continue
        if norm_target and (
            normalize_address(candidate) == norm_target or norm_target in normalize_address(candidate)
        ):
            continue
        _add("PERSONAL_ADDRESS", candidate, m.start(1), m.start(1) + len(candidate))

    for addr in known_addresses:
        clean_addr = addr.strip()
        if len(clean_addr) < 4:
            continue
        if norm_target and (
            normalize_address(clean_addr) == norm_target or norm_target in normalize_address(clean_addr)
        ):
            continue
        for m in re.finditer(re.escape(clean_addr), text):
            _add("PERSONAL_ADDRESS", m.group(0), m.start(), m.end())

    matches.sort(key=lambda item: (item.start, item.end))

    counts: dict[str, int] = {}
    for item in matches:
        counts[item.category] = counts.get(item.category, 0) + 1
    logger.info("PII detection completed: counts=%s", counts)
    return matches
