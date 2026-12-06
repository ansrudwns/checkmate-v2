"""Dense vector retriever using SentenceTransformers + L2-normalized NumPy dot product."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from checkmate.schemas.retrieval import LegalChunk


class DenseRetriever:
    """Cosine-similarity dense retriever over precomputed or freshly encoded chunk vectors."""

    def __init__(
        self,
        chunks: list[LegalChunk],
        embeddings: np.ndarray,
        model_name: str = "intfloat/multilingual-e5-small",
        encoder: SentenceTransformer | None = None,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"Chunk count ({len(chunks)}) != embedding count ({len(embeddings)})")
        self.chunks = chunks
        self.embeddings = embeddings.astype(np.float32, copy=False)
        self.model_name = model_name
        self._encoder = encoder

    @property
    def encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self.model_name, device="cpu")
        return self._encoder

    @classmethod
    def _format_passage(cls, text: str, model_name: str) -> str:
        if "e5" in model_name.lower():
            return f"passage: {text}"
        return text

    @classmethod
    def _format_query(cls, text: str, model_name: str) -> str:
        if "e5" in model_name.lower():
            return f"query: {text}"
        return text

    @classmethod
    def encode_passages(
        cls,
        chunks: list[LegalChunk],
        model_name: str = "intfloat/multilingual-e5-small",
        batch_size: int = 32,
        encoder: SentenceTransformer | None = None,
    ) -> DenseRetriever:
        model = encoder or SentenceTransformer(model_name, device="cpu")
        texts = [cls._format_passage(c.text, model_name) for c in chunks]
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return cls(
            chunks=chunks,
            embeddings=np.asarray(vecs, dtype=np.float32),
            model_name=model_name,
            encoder=model,
        )

    def encode_query(self, query: str) -> np.ndarray:
        text = self._format_query(query, self.model_name)
        vec = self.encoder.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32)

    def search(
        self,
        query: str,
        top_k: int = 10,
        domain: str | None = None,
        law_name: str | None = None,
        query_vector: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        """Return list of (chunk_index, cosine_similarity) sorted descending."""
        if not self.chunks or (not query.strip() and query_vector is None):
            return []

        q_vec = query_vector if query_vector is not None else self.encode_query(query)
        sims = self.embeddings @ q_vec

        scored: list[tuple[int, float]] = []
        for idx, sim in enumerate(sims):
            chunk = self.chunks[idx]
            if domain and chunk.domain != domain:
                continue
            if law_name and chunk.law_name != law_name:
                continue
            scored.append((idx, float(sim)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def save_embeddings(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.embeddings)
