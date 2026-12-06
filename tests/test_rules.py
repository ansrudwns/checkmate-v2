"""Unit tests for LeaseRuleEngine and LaborRuleEngine."""

from datetime import date

from checkmate.rules.labor_rules import LaborRuleEngine
from checkmate.rules.lease_rules import LeaseRuleEngine
from checkmate.schemas.analysis import RuleStatus, Severity
from checkmate.schemas.documents import (
    LaborContract,
    LeaseContract,
    MarketPriceInput,
    Registry,
    RegistryRight,
)


def test_jeonse_ratio_includes_prior_claims() -> None:
    contract = LeaseContract(
        address="서울특별시 강남구 역삼동 100-1 302호",
        lessor_name="홍길동",
        deposit_amount=220_000_000,
        special_terms=["전입신고는 잔금 후 3개월 뒤로 미룬다."],
    )
    registry = Registry(
        property_address="서울 강남구 역삼동 100-1 302호",
        owner_name="홍길동",
        issue_date="2026-12-01",
        rights=[RegistryRight(type="근저당권", rank=1, amount=150_000_000, holder_name="OO은행")],
    )
    market = MarketPriceInput(price="4억원")

    results = {
        r.rule_id: r
        for r in LeaseRuleEngine.run(contract, registry, market, reference_date=date(2026, 12, 6))
    }

    assert results["ADDR_MATCH"].status == RuleStatus.PASS
    assert results["OWNER_MATCH"].status == RuleStatus.PASS
    assert results["ISSUE_DATE"].status == RuleStatus.PASS
    # Deposit alone is 55%, but 2.2억 + 1.5억 = 3.7억 / 4억 = 92.5% -> HIGH risk
    assert results["JEONSE_RATIO"].status == RuleStatus.FAIL
    assert results["JEONSE_RATIO"].severity == Severity.HIGH
    assert results["JEONSE_RATIO"].evidence.computed_metrics["combined_ratio_pct"] == 92.5
    assert results["LEASE_SPECIAL_TERMS"].status == RuleStatus.FAIL


def test_lease_detects_seizure_and_stale_registry() -> None:
    contract = LeaseContract(
        address="서울특별시 마포구 서교동 12-3",
        lessor_name="김임대",
        deposit_amount=150_000_000,
    )
    registry = Registry(
        property_address="서울특별시 마포구 서교동 12-3",
        owner_name="박신탁",
        issue_date="2026-10-01",
        rights=[RegistryRight(type="가압류", rank=1, amount=80_000_000, holder_name="채권자")],
    )
    results = {
        r.rule_id: r
        for r in LeaseRuleEngine.run(contract, registry, reference_date=date(2026, 12, 6))
    }
    assert results["OWNER_MATCH"].status == RuleStatus.FAIL
    assert results["PRIOR_RIGHTS"].status == RuleStatus.FAIL
    assert results["ISSUE_DATE"].status == RuleStatus.FAIL


def test_labor_rules_detect_min_wage_probation_and_overwork() -> None:
    contract = LaborContract(
        employer_name="(주)테스트컴퍼니",
        start_date="2026-01-01",
        end_date="2026-06-30",
        salary=2_156_880,
        work_hours="1일 10시간, 주 6일",
        probation_months=3,
        probation_pay_ratio=0.9,
        special_terms=["중도 퇴사 시 위약금 200만원을 배상한다.", "퇴직금은 월급에 포함한다."],
    )
    results = {r.rule_id: r for r in LaborRuleEngine.run(contract, wage_year=2026)}

    assert results["MIN_WAGE"].status == RuleStatus.FAIL
    assert results["WORK_HOURS"].status == RuleStatus.FAIL
    assert results["PROBATION_PAY"].status == RuleStatus.FAIL
    assert results["LABOR_SPECIAL_TERMS"].status == RuleStatus.FAIL


def test_labor_rules_compliant_contract_passes() -> None:
    contract = LaborContract(
        employer_name="정상기업",
        start_date="2026-03-01",
        salary=2_500_000,
        work_hours="09:00~18:00 (휴게 1시간), 주 5일",
    )
    results = {r.rule_id: r for r in LaborRuleEngine.run(contract, wage_year=2026)}
    assert all(r.status == RuleStatus.PASS for r in results.values())
