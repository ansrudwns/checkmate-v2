"""Cross-encoder second-stage reranker with lazy loading."""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from checkmate.schemas.retrieval import LegalChunk


class CrossEncoderReranker:
    """Re-scores candidate (query, chunk.text) pairs with a multilingual cross-encoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        max_length: int = 512,
        model: CrossEncoder | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self._model = model

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(self.model_name, max_length=self.max_length, device="cpu")
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[tuple[int, LegalChunk]],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """Return (chunk_index, cross_encoder_score) sorted descending."""
        if not candidates:
            return []

        pairs = [(query, chunk.text[:1800]) for _, chunk in candidates]
        raw_scores = self.model.predict(pairs, show_progress_bar=False)
        scored = [
            (idx, float(score))
            for (idx, _), score in zip(candidates, raw_scores, strict=True)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
