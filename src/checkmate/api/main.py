"""FastAPI endpoints for hybrid legal search, contract analysis, and PDF redaction."""

from __future__ import annotations

import base64
from typing import Literal

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from checkmate import __version__
from checkmate.config import Settings, get_settings
from checkmate.ingestion.build_index import load_hybrid_retriever
from checkmate.llm.advisor import OllamaAdvisor, OpenAICompatibleAdvisor, TemplateGroundedAdvisor
from checkmate.pipeline.analyzer import CheckMateAnalyzer
from checkmate.privacy.redactor import redact_pdf
from checkmate.retrieval.hybrid import HybridRetriever, SearchMode
from checkmate.schemas.analysis import AnalysisResponse
from checkmate.schemas.documents import LaborContract, LeaseContract, MarketPriceInput, Registry
from checkmate.schemas.retrieval import SearchResponse


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    mode: SearchMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    domain: Literal["lease", "labor"] | None = None
    law_name: str | None = None


class LeaseAnalyzeRequest(BaseModel):
    contract: LeaseContract
    registry: Registry
    market_price: MarketPriceInput | None = None
    search_mode: SearchMode = "hybrid_rerank"
    top_k: int = Field(default=3, ge=1, le=10)


class LaborAnalyzeRequest(BaseModel):
    contract: LaborContract
    search_mode: SearchMode = "hybrid_rerank"
    top_k: int = Field(default=3, ge=1, le=10)


class RedactResponse(BaseModel):
    redacted_boxes: int
    categories: dict[str, int]
    leaked_items_count: int
    before_text_chars: int
    after_text_chars: int
    pdf_base64: str


def _build_advisor(cfg: Settings):
    if cfg.llm_provider == "ollama":
        return OllamaAdvisor(base_url=cfg.ollama_base_url, model=cfg.ollama_model)
    if cfg.llm_provider == "openai":
        return OpenAICompatibleAdvisor(
            api_key=cfg.openai_api_key,
            base_url=cfg.openai_base_url,
            model=cfg.openai_model,
        )
    return TemplateGroundedAdvisor()


def create_app(
    settings: Settings | None = None,
    retriever: HybridRetriever | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(
        title="CheckMate v2 API",
        version=__version__,
        description="Structure-aware Korean Legal Contract RAG, Deterministic Rule Engine, and Physical PDF Redaction",
    )

    state_retriever: dict[str, HybridRetriever | None] = {"instance": retriever}

    def _get_retriever() -> HybridRetriever:
        if state_retriever["instance"] is None:
            state_retriever["instance"] = load_hybrid_retriever(cfg, enable_reranker=True)
        return state_retriever["instance"]

    @app.get("/health")
    def health() -> dict[str, object]:
        ret = state_retriever["instance"]
        return {
            "status": "ok",
            "version": __version__,
            "advisor_mode": cfg.llm_provider,
            "index_loaded": ret is not None,
            "chunk_count": len(ret.chunks) if ret else 0,
        }

    @app.post("/api/v2/search", response_model=SearchResponse)
    def search_laws(req: SearchRequest) -> SearchResponse:
        ret = _get_retriever()
        return ret.search(
            query=req.query,
            mode=req.mode,
            top_k=req.top_k,
            domain=req.domain,
            law_name=req.law_name,
        )

    @app.post("/api/v2/analyze/lease", response_model=AnalysisResponse)
    def analyze_lease(req: LeaseAnalyzeRequest) -> AnalysisResponse:
        ret = _get_retriever()
        analyzer = CheckMateAnalyzer(
            retriever=ret,
            advisor=_build_advisor(cfg),
            search_mode=req.search_mode,
            wage_year=cfg.min_wage_year,
        )
        return analyzer.analyze_lease(
            contract=req.contract,
            registry=req.registry,
            market_price=req.market_price,
            search_mode=req.search_mode,
            top_k=req.top_k,
        )

    @app.post("/api/v2/analyze/labor", response_model=AnalysisResponse)
    def analyze_labor(req: LaborAnalyzeRequest) -> AnalysisResponse:
        ret = _get_retriever()
        analyzer = CheckMateAnalyzer(
            retriever=ret,
            advisor=_build_advisor(cfg),
            search_mode=req.search_mode,
            wage_year=cfg.min_wage_year,
        )
        return analyzer.analyze_labor(
            contract=req.contract,
            search_mode=req.search_mode,
            top_k=req.top_k,
        )

    @app.post("/api/v2/redact/pdf")
    async def redact_uploaded_pdf(
        file: UploadFile = File(...),
        known_names: str = Form(default=""),
        known_addresses: str = Form(default=""),
        target_address: str = Form(default=""),
        response_format: Literal["json", "pdf"] = Form(default="json"),
    ):
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty PDF file.")

        try:
            doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
            before_text = "\n".join(p.get_text("text") for p in doc)
            doc.close()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid PDF: {exc}") from exc

        names_list = [x.strip() for x in known_names.split(",") if x.strip()]
        addr_list = [x.strip() for x in known_addresses.split(",") if x.strip()]

        result = redact_pdf(
            raw_bytes,
            known_names=names_list,
            known_addresses=addr_list,
            target_address=target_address,
        )

        if response_format == "pdf":
            return Response(
                content=result.pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": 'attachment; filename="redacted.pdf"'},
            )

        out_doc = pymupdf.open(stream=result.pdf_bytes, filetype="pdf")
        after_text = "\n".join(p.get_text("text") for p in out_doc)
        out_doc.close()

        return RedactResponse(
            redacted_boxes=result.redacted_boxes,
            categories=result.categories,
            leaked_items_count=result.leaked_items_count,
            before_text_chars=len(before_text),
            after_text_chars=len(after_text),
            pdf_base64=base64.b64encode(result.pdf_bytes).decode("ascii"),
        )

    return app


app = create_app()
