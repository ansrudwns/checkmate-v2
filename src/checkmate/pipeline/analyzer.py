"""End-to-end grounded contract analysis pipeline combining rules + hybrid RAG + advisor."""

from __future__ import annotations

import time
import uuid
from typing import Literal

from checkmate.llm.advisor import LLMProvider, OllamaAdvisor, TemplateGroundedAdvisor
from checkmate.llm.verifier import verify_advice_grounding
from checkmate.retrieval.hybrid import HybridRetriever, SearchMode
from checkmate.rules.labor_rules import LaborRuleEngine
from checkmate.rules.lease_rules import LeaseRuleEngine
from checkmate.schemas.analysis import (
    SEVERITY_ORDER,
    AnalysisResponse,
    AnalysisSummary,
    Citation,
    RuleResult,
    RuleStatus,
    Severity,
)
from checkmate.schemas.documents import LaborContract, LeaseContract, MarketPriceInput, Registry

_RULE_QUERY_MAP: dict[str, str] = {
    "ADDR_MATCH": "임대차 목적물 주택 인도 등기 소재지 대항력",
    "OWNER_MATCH": "임대인 소유권 등기 부동산등기법 대리 계약",
    "PRIOR_RIGHTS": "근저당권 선순위 권리 경매 배당 우선변제권 주택임대차보호법",
    "JEONSE_RATIO": "보증금 우선변제권 대항력 주택임대차보호법 전세권",
    "ISSUE_DATE": "등기사항증명서 부동산등기법 등기 효력 순위",
    "LEASE_SPECIAL_TERMS": "주택임대차보호법 임차인에게 불리한 약정 무효 대항력",
    "MIN_WAGE": "최저임금법 최저임금액 미달 효력 무효",
    "WORK_HOURS": "근로기준법 1주 근로시간 40시간 연장근로 한도 52시간",
    "CONTRACT_PERIOD": "근로계약기간 명시 기간제 근로자 2년 초과 무기계약",
    "PROBATION_PAY": "수습 사용한 날 3개월 이내 최저임금 감액 1년 미만 계약",
    "LABOR_SPECIAL_TERMS": "위약 예정 금지 손해배상 퇴직금 지급 근로기준법 제20조",
}


class CheckMateAnalyzer:
    """Orchestrates deterministic rule checking, legal RAG retrieval, and grounded advice."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        advisor: LLMProvider | None = None,
        search_mode: SearchMode = "hybrid_rerank",
        wage_year: int = 2026,
    ) -> None:
        self.retriever = retriever
        self.advisor = advisor or TemplateGroundedAdvisor()
        self.search_mode = search_mode
        self.wage_year = wage_year

    def analyze_lease(
        self,
        contract: LeaseContract,
        registry: Registry,
        market_price: MarketPriceInput | None = None,
        search_mode: SearchMode | None = None,
        top_k: int = 3,
    ) -> AnalysisResponse:
        t0 = time.perf_counter()
        tr = time.perf_counter()
        rules = LeaseRuleEngine.run(contract, registry, market_price=market_price)
        rules_ms = round((time.perf_counter() - tr) * 1000, 2)

        t_rag = time.perf_counter()
        all_citations = self._attach_rule_citations(
            rules,
            domain="lease",
            extra_terms=contract.special_terms,
            mode=search_mode or self.search_mode,
            top_k=top_k,
        )
        rag_ms = round((time.perf_counter() - t_rag) * 1000, 2)

        return self._build_response(
            domain="lease",
            rules=rules,
            citations=all_citations,
            t0=t0,
            rules_ms=rules_ms,
            rag_ms=rag_ms,
        )

    def analyze_labor(
        self,
        contract: LaborContract,
        search_mode: SearchMode | None = None,
        top_k: int = 3,
    ) -> AnalysisResponse:
        t0 = time.perf_counter()
        tr = time.perf_counter()
        rules = LaborRuleEngine.run(contract, wage_year=self.wage_year)
        rules_ms = round((time.perf_counter() - tr) * 1000, 2)

        t_rag = time.perf_counter()
        all_citations = self._attach_rule_citations(
            rules,
            domain="labor",
            extra_terms=contract.special_terms,
            mode=search_mode or self.search_mode,
            top_k=top_k,
        )
        rag_ms = round((time.perf_counter() - t_rag) * 1000, 2)

        return self._build_response(
            domain="labor",
            rules=rules,
            citations=all_citations,
            t0=t0,
            rules_ms=rules_ms,
            rag_ms=rag_ms,
        )

    def _attach_rule_citations(
        self,
        rules: list[RuleResult],
        domain: Literal["lease", "labor"],
        extra_terms: list[str],
        mode: SearchMode,
        top_k: int,
    ) -> list[Citation]:
        if self.retriever is None:
            return []

        dedup: dict[str, Citation] = {}
        for rule in rules:
            if rule.status not in (RuleStatus.FAIL, RuleStatus.WARN):
                continue
            base_q = _RULE_QUERY_MAP.get(rule.rule_id, rule.title)
            if rule.rule_id.endswith("SPECIAL_TERMS") and extra_terms:
                query = f"{base_q} {' '.join(extra_terms)}"
            else:
                query = f"{base_q} {rule.title}"

            resp = self.retriever.search(query=query, mode=mode, top_k=top_k, domain=domain)
            rule_citations: list[Citation] = []
            for hit in resp.hits:
                cit = Citation(
                    chunk_id=hit.chunk.chunk_id,
                    law_name=hit.chunk.law_name,
                    article_id=hit.chunk.article_id,
                    article_title=hit.chunk.article_title,
                    excerpt=hit.chunk.text[:280],
                    score=round(hit.score, 4),
                )
                rule_citations.append(cit)
                if cit.chunk_id not in dedup:
                    dedup[cit.chunk_id] = cit
            rule.citations = rule_citations

        return list(dedup.values())

    def _build_response(
        self,
        domain: Literal["lease", "labor"],
        rules: list[RuleResult],
        citations: list[Citation],
        t0: float,
        rules_ms: float,
        rag_ms: float,
    ) -> AnalysisResponse:
        t_adv = time.perf_counter()
        advice = self.advisor.generate_advice(domain=domain, rules=rules, citations=citations)
        advisor_ms = round((time.perf_counter() - t_adv) * 1000, 2)

        fail_count = sum(1 for r in rules if r.status == RuleStatus.FAIL)
        warn_count = sum(1 for r in rules if r.status == RuleStatus.WARN)
        active = [r.severity for r in rules if r.status in (RuleStatus.FAIL, RuleStatus.WARN)]
        highest = max(active, key=lambda sev: SEVERITY_ORDER[sev]) if active else Severity.INFO

        if isinstance(self.advisor, OllamaAdvisor):
            advisor_mode = (
                "template (ollama fallback)"
                if self.advisor.last_used_fallback
                else f"ollama:{self.advisor.model}"
            )
        else:
            advisor_mode = getattr(self.advisor, "mode_name", "template")

        grounding = verify_advice_grounding(advice=advice, rules=rules, citations=citations)

        return AnalysisResponse(
            analysis_id=f"cm2-{uuid.uuid4().hex[:10]}",
            domain=domain,
            summary=AnalysisSummary(
                risk_count=fail_count,
                warn_count=warn_count,
                highest_severity=highest,
                domain=domain,
            ),
            rules=rules,
            citations=citations,
            advice=advice,
            grounding_warnings=grounding.warnings,
            latency_ms={
                "rules_ms": rules_ms,
                "rag_ms": rag_ms,
                "advisor_ms": advisor_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000, 2),
            },
            advisor_mode=advisor_mode,
        )
