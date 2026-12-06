"""Structure-aware legal chunking (by Article/Paragraph) vs Naive fixed-size baseline."""

from __future__ import annotations

import re

from checkmate.ingestion.pdf_loader import LoadedStatute
from checkmate.schemas.retrieval import LegalChunk

_CHAPTER_RE = re.compile(r"^\s*(제\d+편\s+[^\n]+|제\d+장(?:의\d+)?\s+[^\n]+|제\d+절(?:의\d+)?\s+[^\n]+)\s*$")
_ADDENDA_RE = re.compile(r"^\s*부\s*칙\b")
# Match genuine article headers like "제3조(대항력 등)" or "제5조 삭제", avoiding mid-sentence wrapped refs like "제3조의2제2항에"
_ARTICLE_RE = re.compile(
    r"^\s*(제\d+조(?:의\d+)?)(?:\s*\(([^()\n]{1,80})\)|\s+(?:①|②|③|삭제\b|생략\b))"
)
_CIRCLED_PARA_RE = re.compile(r"(?=^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳])", re.MULTILINE)


def _line_page_lookup(statute: LoadedStatute) -> tuple[list[str], list[int]]:
    lines: list[str] = []
    line_pages: list[int] = []
    for page in statute.pages:
        for line in page.text.splitlines():
            lines.append(line)
            line_pages.append(page.page_num)
    return lines, line_pages


class NaiveChunker:
    """Fixed character sliding-window chunker simulating v1 baseline behavior."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_statutes(self, statutes: list[LoadedStatute]) -> list[LegalChunk]:
        chunks: list[LegalChunk] = []
        step = self.chunk_size - self.chunk_overlap
        for statute in statutes:
            text = re.sub(r"\s+", " ", statute.full_text).strip()
            if not text:
                continue
            seq = 0
            for start in range(0, len(text), step):
                slice_text = text[start : start + self.chunk_size].strip()
                if len(slice_text) < 40:
                    continue
                seq += 1
                chunks.append(
                    LegalChunk(
                        chunk_id=f"naive-{statute.domain}-{statute.law_name}-{seq:04d}",
                        domain=statute.domain,
                        doc_type="statute",
                        law_name=statute.law_name,
                        article_id="",
                        article_title="",
                        text=f"[{statute.law_name}] {slice_text}",
                        source_file=statute.source_file,
                        page_start=1,
                        page_end=max((p.page_num for p in statute.pages), default=1),
                    )
                )
        return chunks


class LegalArticleChunker:
    """Structure-aware Korean statute parser splitting on 제N조 boundaries."""

    def __init__(self, max_chars: int = 1800, include_addenda: bool = False) -> None:
        self.max_chars = max_chars
        self.include_addenda = include_addenda

    def chunk_statutes(self, statutes: list[LoadedStatute]) -> list[LegalChunk]:
        all_chunks: list[LegalChunk] = []
        for statute in statutes:
            all_chunks.extend(self.chunk_single_statute(statute))
        return all_chunks

    def chunk_single_statute(self, statute: LoadedStatute) -> list[LegalChunk]:
        lines, line_pages = _line_page_lookup(statute)
        current_chapter = ""
        current_article_id = ""
        current_article_title = ""
        current_lines: list[str] = []
        current_pages: list[int] = []
        in_addenda = False
        raw_articles: list[tuple[str, str, str, str, int, int]] = []

        def _flush() -> None:
            if not current_article_id or not current_lines:
                return
            body = "\n".join(current_lines).strip()
            # Skip deleted placeholders like "제14조 삭제 <2012. ...>" unless long
            if not body:
                return
            p_start = min(current_pages) if current_pages else 1
            p_end = max(current_pages) if current_pages else p_start
            raw_articles.append(
                (current_chapter, current_article_id, current_article_title, body, p_start, p_end)
            )

        for line, page_num in zip(lines, line_pages, strict=True):
            stripped = line.strip()
            if not stripped:
                continue

            if _ADDENDA_RE.match(stripped):
                _flush()
                current_lines = []
                current_pages = []
                current_article_id = ""
                current_article_title = ""
                in_addenda = True
                if not self.include_addenda:
                    break
                current_chapter = "부칙"
                continue

            chap_match = _CHAPTER_RE.match(stripped)
            if chap_match:
                _flush()
                current_lines = []
                current_pages = []
                current_article_id = ""
                current_article_title = ""
                current_chapter = chap_match.group(1).strip()
                continue

            art_match = _ARTICLE_RE.match(stripped)
            if art_match:
                _flush()
                base_id = art_match.group(1).strip()
                current_article_id = f"부칙-{base_id}" if in_addenda else base_id
                current_article_title = (art_match.group(2) or "").strip()
                current_lines = [stripped]
                current_pages = [page_num]
                continue

            if current_article_id:
                current_lines.append(stripped)
                current_pages.append(page_num)

        _flush()

        # Convert parsed articles into LegalChunk objects, splitting oversized articles by ①②③
        chunks: list[LegalChunk] = []
        seen_ids: dict[str, int] = {}

        for chapter, article_id, article_title, body, p_start, p_end in raw_articles:
            header_parts = [statute.law_name]
            if chapter:
                header_parts.append(chapter)
            art_label = f"{article_id}({article_title})" if article_title else article_id
            header_parts.append(art_label)
            header = f"[{' | '.join(header_parts)}]"

            sub_bodies = self._split_if_oversized(body)
            for sub_body in sub_bodies:
                base_key = f"{statute.domain}-{statute.law_name}-{article_id}"
                occ = seen_ids.get(base_key, 0) + 1
                seen_ids[base_key] = occ
                chunk_id = f"{base_key}-p{occ}" if occ > 1 or len(sub_bodies) > 1 else base_key
                chunks.append(
                    LegalChunk(
                        chunk_id=chunk_id,
                        domain=statute.domain,
                        doc_type="statute",
                        law_name=statute.law_name,
                        chapter=chapter,
                        article_id=article_id,
                        article_title=article_title,
                        text=f"{header}\n{sub_body}",
                        source_file=statute.source_file,
                        page_start=p_start,
                        page_end=p_end,
                    )
                )
        return chunks

    def _split_if_oversized(self, body: str) -> list[str]:
        if len(body) <= self.max_chars:
            return [body]

        paragraphs = [p.strip() for p in _CIRCLED_PARA_RE.split(body) if p.strip()]
        if len(paragraphs) <= 1:
            # Character fallback splitting on newlines for massive single-block articles
            lines = body.splitlines()
            parts: list[str] = []
            buf: list[str] = []
            buf_len = 0
            for ln in lines:
                if buf and buf_len + len(ln) > self.max_chars:
                    parts.append("\n".join(buf))
                    buf = []
                    buf_len = 0
                buf.append(ln)
                buf_len += len(ln) + 1
            if buf:
                parts.append("\n".join(buf))
            return parts

        parts = []
        buf = []
        buf_len = 0
        for para in paragraphs:
            if buf and buf_len + len(para) > self.max_chars:
                parts.append("\n".join(buf))
                # Carry over brief lead context if single paragraph wasn't huge
                buf = []
                buf_len = 0
            buf.append(para)
            buf_len += len(para) + 1
        if buf:
            parts.append("\n".join(buf))
        return parts
