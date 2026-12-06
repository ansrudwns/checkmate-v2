"""Korean statute PDF extraction and boilerplate cleaning using PyMuPDF."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf

_MOLEG_HEADER_RE = re.compile(r"^법제처\s+\d+\s+국가법령정보센터\s*$")
_STANDALONE_PAGE_NUM_RE = re.compile(r"^\s*-?\s*\d+\s*-?\s*$")


@dataclass
class PageText:
    """Single cleaned page extracted from a statute PDF."""

    page_num: int
    text: str


@dataclass
class LoadedStatute:
    """Full cleaned document metadata and page texts for a statute PDF."""

    domain: Literal["lease", "labor"]
    law_name: str
    source_file: str
    pages: list[PageText]

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages if p.text)


def extract_law_name(filename: str) -> str:
    """Extract clean statute name from 법제처 PDF filename."""
    stem = Path(filename).stem
    # Strip trailing metadata tags like "(법률)(제20520호)(20251023)"
    cleaned = re.sub(r"\(법률\).*$", "", stem)
    cleaned = re.sub(r"\(시행규칙\).*$", "", cleaned)
    return cleaned.strip()


def _clean_page_lines(raw_text: str, law_name: str) -> str:
    lines = raw_text.splitlines()
    cleaned_lines: list[str] = []
    compact_law = law_name.replace(" ", "")

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if _MOLEG_HEADER_RE.match(stripped):
            continue
        # Law title header line immediately following the 법제처 header at top of page
        if idx <= 2 and stripped.replace(" ", "") == compact_law:
            continue
        if idx <= 2 and _STANDALONE_PAGE_NUM_RE.match(stripped):
            continue
        cleaned_lines.append(line.rstrip())

    return "\n".join(cleaned_lines)


def load_statute_pdf(pdf_path: Path, domain: Literal["lease", "labor"]) -> LoadedStatute:
    """Load and clean a Korean statute PDF page by page."""
    law_name = extract_law_name(pdf_path.name)
    doc = pymupdf.open(pdf_path)
    pages: list[PageText] = []
    try:
        for i, page in enumerate(doc, start=1):
            raw = page.get_text("text")
            cleaned = _clean_page_lines(raw, law_name)
            if cleaned:
                pages.append(PageText(page_num=i, text=cleaned))
    finally:
        doc.close()

    return LoadedStatute(
        domain=domain,
        law_name=law_name,
        source_file=pdf_path.name,
        pages=pages,
    )


def load_statute_directory(raw_dir: Path) -> list[LoadedStatute]:
    """Load all lease_laws and labor_laws PDFs under data/raw/."""
    statutes: list[LoadedStatute] = []
    mapping: list[tuple[str, Literal["lease", "labor"]]] = [
        ("lease_laws", "lease"),
        ("labor_laws", "labor"),
    ]
    for folder, domain in mapping:
        folder_path = raw_dir / folder
        if not folder_path.exists():
            continue
        for pdf_path in sorted(folder_path.glob("*.pdf")):
            statutes.append(load_statute_pdf(pdf_path, domain=domain))
    return statutes
