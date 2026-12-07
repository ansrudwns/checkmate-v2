"""Configuration and statutory constants for CheckMate v2."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MIN_WAGE_TABLE: dict[int, dict[str, int]] = {
    2025: {"hourly": 10_030, "monthly_209h": 2_096_270},
    2026: {"hourly": 10_320, "monthly_209h": 2_156_880},
}


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(
        env_prefix="CHECKMATE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = PROJECT_ROOT
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    raw_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw")
    index_dir: Path = Field(default=PROJECT_ROOT / "data" / "index")

    embedding_model: str = "intfloat/multilingual-e5-small"
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    reranker_backend: Literal["torch", "onnx_fp32", "onnx_int8", "auto"] = "auto"
    rrf_k: int = 60
    bm25_weight: float = 0.5
    dense_weight: float = 0.5
    rerank_candidates: int = 10

    llm_provider: Literal["template", "ollama", "openai"] = "template"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "exaone3.5:2.4b"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    min_wage_year: int = 2026

    def get_min_wage(self, year: int | None = None) -> dict[str, int]:
        """Return statutory hourly and 209h monthly minimum wage for the given year."""
        target = year if year is not None else self.min_wage_year
        if target in MIN_WAGE_TABLE:
            return MIN_WAGE_TABLE[target]
        latest = max(MIN_WAGE_TABLE)
        return MIN_WAGE_TABLE[latest]


def get_settings() -> Settings:
    """Create a Settings instance."""
    return Settings()
