"""Unit tests for TemplateGroundedAdvisor, OllamaAdvisor fallback transparency, and status check."""

from checkmate.llm.advisor import OllamaAdvisor, TemplateGroundedAdvisor, check_ollama_status
from checkmate.pipeline.analyzer import CheckMateAnalyzer
from checkmate.schemas.documents import LaborContract


def test_ollama_advisor_fallback_transparency() -> None:
    # Unreachable port guarantees fallback while preserving honest state flags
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


def test_template_advisor_and_ollama_status_unreachable() -> None:
    ok, models = check_ollama_status(base_url="http://127.0.0.1:59999", timeout=0.3)
    assert ok is False
    assert models == []

    tmpl = TemplateGroundedAdvisor()
    analyzer = CheckMateAnalyzer(retriever=None, advisor=tmpl)
    contract = LaborContract(employer_name="정상기업", start_date="2026-03-01", salary=2_500_000, work_hours="주 40시간")
    res = analyzer.analyze_labor(contract)
    assert res.advisor_mode == "template"
