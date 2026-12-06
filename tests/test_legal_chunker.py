"""Tests for structure-aware Korean statute chunking on real bundled PDFs."""

from checkmate.config import get_settings
from checkmate.ingestion.legal_chunker import LegalArticleChunker, NaiveChunker
from checkmate.ingestion.pdf_loader import load_statute_directory


def test_real_statutes_parse_into_structured_articles() -> None:
    cfg = get_settings()
    statutes = load_statute_directory(cfg.raw_dir)
    assert len(statutes) == 14

    legal_chunks = LegalArticleChunker().chunk_statutes(statutes)
    naive_chunks = NaiveChunker().chunk_statutes(statutes)

    assert len(legal_chunks) > 2000
    assert len(naive_chunks) > 500
    # Addenda are excluded by default so 부칙 제N조 never pollutes main articles
    assert not any(c.article_id.startswith("부칙-") for c in legal_chunks)

    keys = {(c.law_name, c.article_id): c for c in legal_chunks}
    assert ("주택임대차보호법", "제3조") in keys
    assert ("주택임대차보호법", "제6조") in keys
    assert ("민법", "제618조") in keys
    assert ("근로기준법", "제20조") in keys
    assert ("근로기준법", "제50조") in keys
    assert ("최저임금법", "제5조") in keys
    assert "대항력" in keys[("주택임대차보호법", "제3조")].article_title
