"""Physical PDF redaction using PyMuPDF (removes underlying text objects)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

import pymupdf as fitz

from checkmate.privacy.pii_detector import PiiMatch, detect_pii
from checkmate.rules.parsers import normalize_address

logger = logging.getLogger(__name__)


@dataclass
class RedactionResult:
    """Output of true physical PDF redaction + verification."""

    pdf_bytes: bytes
    redacted_boxes: int
    categories: dict[str, int] = field(default_factory=dict)
    leaked_items_count: int = 0


def _collect_search_terms(
    pii_items: Iterable[PiiMatch],
    target_address: str = "",
) -> dict[str, str]:
    norm_target = normalize_address(target_address) if target_address else ""
    terms: dict[str, str] = {}
    for item in pii_items:
        candidate = item.text.strip()
        if not candidate:
            continue
        if norm_target and normalize_address(candidate) == norm_target:
            continue
        terms[candidate] = item.category
    return terms


def redact_pdf(
    input_pdf_bytes: bytes,
    pii_items: Iterable[PiiMatch] | None = None,
    known_names: Iterable[str] = (),
    known_addresses: Iterable[str] = (),
    target_address: str = "",
    verify_sensitive: Iterable[str] = (),
) -> RedactionResult:
    """Physically redact PII spans from PDF content streams using PyMuPDF.

    Unlike visual overlay masking, `page.apply_redactions()` strips the characters
    from the PDF text layer so copy/paste and `extract_text()` cannot recover them.
    """
    doc = fitz.open(stream=input_pdf_bytes, filetype="pdf")
    try:
        full_text = "\n".join(page.get_text("text") for page in doc)
        detected = list(pii_items) if pii_items is not None else detect_pii(
            full_text,
            known_names=known_names,
            known_addresses=known_addresses,
            target_address=target_address,
        )
        term_categories = _collect_search_terms(detected, target_address=target_address)

        redacted_boxes = 0
        category_counts: dict[str, int] = {}

        for page in doc:
            page_hits = 0
            for term, category in term_categories.items():
                rects = page.search_for(term)
                for rect in rects:
                    page.add_redact_annot(rect, fill=(0, 0, 0))
                    redacted_boxes += 1
                    page_hits += 1
                    category_counts[category] = category_counts.get(category, 0) + 1
            if page_hits > 0:
                page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)

        out_bytes = doc.tobytes(garbage=4, deflate=True)
    finally:
        doc.close()

    sensitive_to_check = list(verify_sensitive) if verify_sensitive else list(term_categories.keys())
    leaked = verify_redaction(out_bytes, sensitive_to_check)
    logger.info(
        "PDF redaction completed: boxes=%d, categories=%s, leaked_count=%d",
        redacted_boxes,
        category_counts,
        len(leaked),
    )
    return RedactionResult(
        pdf_bytes=out_bytes,
        redacted_boxes=redacted_boxes,
        categories=category_counts,
        leaked_items_count=len(leaked),
    )


def verify_redaction(redacted_pdf_bytes: bytes, sensitive_strings: Iterable[str]) -> list[str]:
    """Verify none of the given sensitive strings remain in the redacted PDF text layer."""
    doc = fitz.open(stream=redacted_pdf_bytes, filetype="pdf")
    try:
        extracted = "\n".join(page.get_text("text") for page in doc)
    finally:
        doc.close()

    leaked: list[str] = []
    for s in sensitive_strings:
        needle = s.strip()
        if needle and needle in extracted:
            leaked.append(needle)
    return leaked
