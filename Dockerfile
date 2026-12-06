FROM python:3.11-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY data/ ./data/
COPY ui/ ./ui/
COPY eval/ ./eval/

RUN uv sync --no-dev
RUN uv run python -m checkmate.ingestion.build_index

EXPOSE 8000 8501

CMD ["uv", "run", "uvicorn", "checkmate.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
