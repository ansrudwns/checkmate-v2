"""Unit tests for advisors, fallback transparency, and numeric/citation grounding verifier."""

from checkmate.llm.advisor import OllamaAdvisor, TemplateGroundedAdvisor, check_ollama_status
from checkmate.llm.verifier import verify_advice_grounding
from checkmate.pipeline.analyzer import CheckMateAnalyzer
from checkmate.rules.lease_rules import LeaseRuleEngine
from checkmate.schemas.analysis import Citation
from checkmate.schemas.documents import (
    LaborContract,
    LeaseContract,
    MarketPriceInput,
    Registry,
    RegistryRight,
)


def test_ollama_advisor_fallback_transparency() -> None:
    advisor = OllamaAdvisor(base_url="http://127.0.0.1:59999", model="exaone3.5:2.4b", timeout=0.5)
    analyzer = CheckMateAnalyzer(retriever=None, advisor=advisor)
    contract = LaborContract(
        employer_name="테스트회사",
        start_date="2026-03-01",
        salary=1_800_000,
        work_hours="주 56시간",
    )
    res = analyzer.analyze_labor(contract)
    assert advisor.last_used_fallback is True
    assert advisor.last_error is not None
    assert res.advisor_mode == "template (ollama fallback)"
    assert "[종합 요약]" in res.advice
    assert res.grounding_warnings == []


def test_template_advisor_and_ollama_status_unreachable() -> None:
    ok, models = check_ollama_status(base_url="http://127.0.0.1:59999", timeout=0.3)
    assert ok is False
    assert models == []

    tmpl = TemplateGroundedAdvisor()
    analyzer = CheckMateAnalyzer(retriever=None, advisor=tmpl)
    contract = LaborContract(employer_name="정상기업", start_date="2026-03-01", salary=2_500_000, work_hours="주 40시간")
    res = analyzer.analyze_labor(contract)
    assert res.advisor_mode == "template"
    assert res.grounding_warnings == []


def test_verifier_catches_slm_numeric_distortion_and_hallucinated_article() -> None:
    contract = LeaseContract(
        address="서울특별시 강남구 역삼동 100-1 302호",
        lessor_name="홍길동",
        deposit_amount=220_000_000,
    )
    registry = Registry(
        property_address="서울 강남구 역삼동 100-1 302호",
        owner_name="홍길동",
        issue_date="2026-12-05",
        rights=[RegistryRight(type="근저당권", rank=1, amount=150_000_000)],
    )
    rules = LeaseRuleEngine.run(contract, registry, market_price=MarketPriceInput(price="4억원"))
    citations = [
        Citation(
            chunk_id="c1",
            law_name="주택임대차보호법",
            article_id="제3조의2",
            article_title="보증금의 회수",
            excerpt="확정일자를 갖춘 임차인은 우선변제권이 있다.",
            score=0.9,
        )
    ]

    # Grounded template produces zero warnings
    good_advice = TemplateGroundedAdvisor().generate_advice("lease", rules, citations)
    assert verify_advice_grounding(good_advice, rules, citations).passed is True

    # Real observed exaone3.5:2.4b error: cites deposit-only 55.0% while omitting combined 92.5%, plus fake 제999조
    bad_slm_advice = (
        "선순위 채권 합계 150,000,000원으로 인해 단독 전세가율이 55.0%로 높아져 깡통전세 위험이 큽니다. "
        "주택임대차보호법 제999조에 따라 보호받으세요."
    )
    check = verify_advice_grounding(bad_slm_advice, rules, citations)
    assert check.passed is False
    assert any("92.5%" in w and "55.0%" in w for w in check.warnings)
    assert any("제999조" in w for w in check.warnings)
