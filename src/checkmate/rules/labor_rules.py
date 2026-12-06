"""Deterministic compliance rule engine for Korean labor contracts."""

from __future__ import annotations

import math
from datetime import datetime

from checkmate.config import MIN_WAGE_TABLE
from checkmate.rules.parsers import has_uncapped_work_hours, parse_weekly_hours
from checkmate.schemas.analysis import RuleEvidence, RuleResult, RuleStatus, Severity
from checkmate.schemas.documents import LaborContract

_ILLEGAL_LABOR_PATTERNS: list[tuple[str, str, str, Severity]] = [
    (
        "위약금",
        "위약금 또는 손해배상액 예정 약정은 근로기준법 제20조 위반 소지가 있습니다.",
        "위약금",
        Severity.HIGH,
    ),
    (
        "손해배상",
        "퇴사·지각 등에 대한 일률적 손해배상액 예정은 근로기준법 제20조 위반 소지가 있습니다.",
        "손해배상",
        Severity.HIGH,
    ),
    (
        "퇴직금 포기",
        "퇴직금 사전 포기 또는 퇴직금 없음 약정은 근로자퇴직급여 보장법상 무효입니다.",
        "퇴직금",
        Severity.HIGH,
    ),
    (
        "퇴직금 포함",
        "월급에 퇴직금을 포함하는 사전 약정은 요건 미충족 시 무효 판정 위험이 높습니다.",
        "퇴직금",
        Severity.HIGH,
    ),
    (
        "4대보험 미가입",
        "근로자의 4대보험 가입을 임의로 배제하는 특약은 법적 의무 위반입니다.",
        "4대보험",
        Severity.HIGH,
    ),
]


class LaborRuleEngine:
    """Evaluates LaborContract against Korean Labor Standards & Minimum Wage statutes."""

    @classmethod
    def run(cls, contract: LaborContract, wage_year: int = 2026) -> list[RuleResult]:
        return [
            cls._check_min_wage(contract, wage_year=wage_year),
            cls._check_work_hours(contract),
            cls._check_contract_period(contract),
            cls._check_probation(contract),
            cls._check_special_terms(contract),
        ]

    @staticmethod
    def _estimate_contract_duration_days(contract: LaborContract) -> int | None:
        if not contract.start_date or not contract.end_date:
            return None
        try:
            s = datetime.strptime(contract.start_date.strip(), "%Y-%m-%d").date()
            e = datetime.strptime(contract.end_date.strip(), "%Y-%m-%d").date()
            return (e - s).days
        except ValueError:
            return None

    @classmethod
    def _check_min_wage(cls, contract: LaborContract, wage_year: int = 2026) -> RuleResult:
        wage_cfg = MIN_WAGE_TABLE.get(wage_year, MIN_WAGE_TABLE[max(MIN_WAGE_TABLE)])
        hourly_min = wage_cfg["hourly"]

        if contract.salary <= 0:
            return RuleResult(
                rule_id="MIN_WAGE",
                status=RuleStatus.UNKNOWN,
                severity=Severity.MEDIUM,
                title="최저임금 준수 여부",
                evidence=RuleEvidence(
                    detail="급여 금액이 명시되지 않았거나 0원이어서 최저임금을 판정할 수 없습니다."
                ),
            )

        effective_salary = int(round(contract.salary * contract.probation_pay_ratio))

        if contract.salary_type == "hourly":
            if effective_salary < hourly_min:
                diff = hourly_min - effective_salary
                return RuleResult(
                    rule_id="MIN_WAGE",
                    status=RuleStatus.FAIL,
                    severity=Severity.HIGH,
                    title="최저임금 미달 위험 (시급 기준)",
                    evidence=RuleEvidence(
                        contract_value=f"시급 {effective_salary:,}원",
                        reference_value=f"{wage_year}년 최저시급 {hourly_min:,}원",
                        detail=f"실질 시급({effective_salary:,}원)이 {wage_year}년 법정 최저시급({hourly_min:,}원)보다 {diff:,}원 부족합니다.",
                        computed_metrics={
                            "effective_hourly_krw": effective_salary,
                            "statutory_hourly_krw": hourly_min,
                            "shortfall_krw": diff,
                        },
                    ),
                )
            return RuleResult(
                rule_id="MIN_WAGE",
                status=RuleStatus.PASS,
                severity=Severity.INFO,
                title="최저임금 준수 (시급 기준)",
                evidence=RuleEvidence(
                    contract_value=f"시급 {effective_salary:,}원",
                    reference_value=f"{wage_year}년 최저시급 {hourly_min:,}원",
                    detail=f"시급 {effective_salary:,}원으로 {wage_year}년 최저시급({hourly_min:,}원) 이상입니다.",
                ),
            )

        # Monthly salary: adjust statutory threshold using parsed weekly hours (with 주휴수당)
        weekly_hours = parse_weekly_hours(contract.work_hours)
        if weekly_hours is not None and weekly_hours > 0:
            paid_weekly_hours = weekly_hours + (weekly_hours / 5.0 if weekly_hours >= 15.0 else 0.0)
            monthly_paid_hours = int(math.ceil(paid_weekly_hours * 365.0 / 7.0 / 12.0))
        else:
            monthly_paid_hours = 209

        required_monthly = hourly_min * monthly_paid_hours
        if effective_salary < required_monthly:
            diff = required_monthly - effective_salary
            return RuleResult(
                rule_id="MIN_WAGE",
                status=RuleStatus.FAIL,
                severity=Severity.HIGH,
                title="최저임금 미달 의심 (월급 환산 기준)",
                evidence=RuleEvidence(
                    contract_value=f"월 {effective_salary:,}원",
                    reference_value=f"{wage_year}년 기준 약 {required_monthly:,}원 ({monthly_paid_hours}시간)",
                    detail=(
                        f"월 급여({effective_salary:,}원)가 {wage_year}년 최저시급({hourly_min:,}원) 기준 "
                        f"{monthly_paid_hours}시간 환산액({required_monthly:,}원)보다 {diff:,}원 부족합니다."
                    ),
                    computed_metrics={
                        "effective_monthly_krw": effective_salary,
                        "required_monthly_krw": required_monthly,
                        "monthly_paid_hours": monthly_paid_hours,
                        "shortfall_krw": diff,
                    },
                ),
            )

        return RuleResult(
            rule_id="MIN_WAGE",
            status=RuleStatus.PASS,
            severity=Severity.INFO,
            title="최저임금 준수 (월급 환산 기준)",
            evidence=RuleEvidence(
                contract_value=f"월 {effective_salary:,}원",
                reference_value=f"{wage_year}년 기준 {required_monthly:,}원 ({monthly_paid_hours}시간)",
                detail=f"월 급여({effective_salary:,}원)가 {wage_year}년 법정 최저임금 기준({required_monthly:,}원)을 충족합니다.",
                computed_metrics={
                    "effective_monthly_krw": effective_salary,
                    "required_monthly_krw": required_monthly,
                    "monthly_paid_hours": monthly_paid_hours,
                },
            ),
        )

    @staticmethod
    def _check_work_hours(contract: LaborContract) -> RuleResult:
        hours_str = contract.work_hours.strip()
        if not hours_str:
            return RuleResult(
                rule_id="WORK_HOURS",
                status=RuleStatus.WARN,
                severity=Severity.MEDIUM,
                title="소정근로시간 미기재",
                evidence=RuleEvidence(
                    detail="근로기준법 제17조상 필수 명시 사항인 소정근로시간이 기재되지 않았습니다."
                ),
            )

        if has_uncapped_work_hours(hours_str):
            return RuleResult(
                rule_id="WORK_HOURS",
                status=RuleStatus.FAIL,
                severity=Severity.HIGH,
                title="근로시간 무제한 조항 위반 의심",
                evidence=RuleEvidence(
                    contract_value=hours_str,
                    reference_value="법정 기준 주 40시간 (연장 포함 최대 주 52시간)",
                    detail=f"근로시간 상한 없는 조항('{hours_str}')은 법정 근로시간 제한(근로기준법 제50·53조) 위반 소지가 있습니다.",
                ),
            )

        weekly = parse_weekly_hours(hours_str)
        if weekly is None:
            return RuleResult(
                rule_id="WORK_HOURS",
                status=RuleStatus.UNKNOWN,
                severity=Severity.LOW,
                title="근로시간 수치 확인 필요",
                evidence=RuleEvidence(
                    contract_value=hours_str,
                    detail=f"명시된 근로시간('{hours_str}')에서 주당 시간을 자동 환산할 수 없습니다.",
                ),
            )

        if weekly > 52.0:
            return RuleResult(
                rule_id="WORK_HOURS",
                status=RuleStatus.FAIL,
                severity=Severity.HIGH,
                title="주 52시간 법정 상한 초과",
                evidence=RuleEvidence(
                    contract_value=f"{hours_str} (환산 주 {weekly:.1f}시간)",
                    reference_value="법정 최대 주 52시간",
                    detail=f"환산 주당 근로시간이 {weekly:.1f}시간으로 연장근로 한도를 포함한 법정 상한(주 52시간)을 초과합니다.",
                    computed_metrics={"weekly_hours": weekly},
                ),
            )

        if weekly > 40.0:
            return RuleResult(
                rule_id="WORK_HOURS",
                status=RuleStatus.WARN,
                severity=Severity.MEDIUM,
                title="주 40시간 초과 (연장근로 가산수당 확인 필요)",
                evidence=RuleEvidence(
                    contract_value=f"{hours_str} (환산 주 {weekly:.1f}시간)",
                    reference_value="법정 기준근로 주 40시간",
                    detail=f"주당 {weekly:.1f}시간으로 기준근로시간(40시간)을 초과하므로 초과분에 대한 통상임금 50% 가산수당 지급 여부를 확인하세요.",
                    computed_metrics={"weekly_hours": weekly},
                ),
            )

        return RuleResult(
            rule_id="WORK_HOURS",
            status=RuleStatus.PASS,
            severity=Severity.INFO,
            title="법정 근로시간 준수",
            evidence=RuleEvidence(
                contract_value=f"{hours_str} (환산 주 {weekly:.1f}시간)",
                reference_value="주 40시간 이하",
                detail=f"주 {weekly:.1f}시간으로 법정 근로시간 기준을 준수하고 있습니다.",
                computed_metrics={"weekly_hours": weekly},
            ),
        )

    @classmethod
    def _check_contract_period(cls, contract: LaborContract) -> RuleResult:
        if not contract.start_date.strip():
            return RuleResult(
                rule_id="CONTRACT_PERIOD",
                status=RuleStatus.FAIL,
                severity=Severity.MEDIUM,
                title="근로개시일 누락",
                evidence=RuleEvidence(detail="근로계약 시작일(근로개시일)이 명시되지 않았습니다."),
            )

        duration_days = cls._estimate_contract_duration_days(contract)
        if duration_days is not None and duration_days > 730:
            return RuleResult(
                rule_id="CONTRACT_PERIOD",
                status=RuleStatus.WARN,
                severity=Severity.MEDIUM,
                title="기간제 2년 초과 계약 (무기계약 전환 대상 확인)",
                evidence=RuleEvidence(
                    contract_value=f"{contract.start_date} ~ {contract.end_date} ({duration_days}일)",
                    reference_value="기간제법 제4조 (원칙 2년 한도)",
                    detail="기간제 근로계약 기간이 2년을 초과합니다. 기간제법 제4조에 따라 기간의 정함이 없는 근로자로 간주될 수 있습니다.",
                    computed_metrics={"duration_days": duration_days},
                ),
            )

        return RuleResult(
            rule_id="CONTRACT_PERIOD",
            status=RuleStatus.PASS,
            severity=Severity.INFO,
            title="근로계약기간 명시 확인",
            evidence=RuleEvidence(
                contract_value=f"{contract.start_date}" + (f" ~ {contract.end_date}" if contract.end_date else " (정규/무기)"),
                detail="근로개시일 등 계약 기간 정보가 적법하게 기재되어 있습니다.",
            ),
        )

    @classmethod
    def _check_probation(cls, contract: LaborContract) -> RuleResult:
        if contract.probation_months == 0 or contract.probation_pay_ratio >= 1.0:
            return RuleResult(
                rule_id="PROBATION_PAY",
                status=RuleStatus.PASS,
                severity=Severity.INFO,
                title="수습 감액 특이사항 없음",
                evidence=RuleEvidence(detail="수습기간 급여 감액 조건이 없습니다."),
            )

        duration_days = cls._estimate_contract_duration_days(contract)
        issues: list[str] = []
        if duration_days is not None and duration_days < 365:
            issues.append("근로계약기간이 1년 미만인 경우 최저임금법 제5조 제2항에 따라 수습 감액이 금지됩니다.")
        if contract.probation_months > 3:
            issues.append(f"수습기간이 {contract.probation_months}개월로 설정되어 있으나 최저임금 10% 감액은 최대 3개월까지만 허용됩니다.")
        if contract.probation_pay_ratio < 0.9:
            issues.append(f"수습 급여 비율({contract.probation_pay_ratio:.0%})이 법정 최소 비율(90%) 미만입니다.")

        if issues:
            return RuleResult(
                rule_id="PROBATION_PAY",
                status=RuleStatus.FAIL,
                severity=Severity.HIGH,
                title="수습기간 급여 감액 위법 소지",
                evidence=RuleEvidence(
                    contract_value=f"수습 {contract.probation_months}개월, 급여 {contract.probation_pay_ratio:.0%}",
                    reference_value="최저임금법 제5조 제2항 (1년 이상 계약, 3개월 이내 최대 10% 감액)",
                    detail=" ".join(issues),
                ),
            )

        return RuleResult(
            rule_id="PROBATION_PAY",
            status=RuleStatus.WARN,
            severity=Severity.LOW,
            title="수습기간 급여 감액 적용 확인",
            evidence=RuleEvidence(
                contract_value=f"수습 {contract.probation_months}개월, 급여 {contract.probation_pay_ratio:.0%}",
                detail="단순노무직이 아닌 경우 3개월 이내 최대 10% 감액이 허용되나 직종 예외 여부를 확인하세요.",
            ),
        )

    @staticmethod
    def _check_special_terms(contract: LaborContract) -> RuleResult:
        flagged: list[str] = []
        for term in contract.special_terms:
            compact = term.replace(" ", "")
            for pattern, msg, _, _ in _ILLEGAL_LABOR_PATTERNS:
                if pattern.replace(" ", "") in compact:
                    flagged.append(f"[{term}] -> {msg}")

        if flagged:
            return RuleResult(
                rule_id="LABOR_SPECIAL_TERMS",
                status=RuleStatus.FAIL,
                severity=Severity.HIGH,
                title="근로기준법·퇴직급여법 위반 의심 특약",
                evidence=RuleEvidence(
                    contract_value="; ".join(contract.special_terms),
                    detail=" / ".join(flagged),
                    computed_metrics={"flagged_count": len(flagged)},
                ),
            )

        return RuleResult(
            rule_id="LABOR_SPECIAL_TERMS",
            status=RuleStatus.PASS,
            severity=Severity.INFO,
            title="근로계약 특약사항 위법 패턴 없음",
            evidence=RuleEvidence(
                contract_value="; ".join(contract.special_terms) if contract.special_terms else "없음",
                detail="위약금 예정, 퇴직금 포기 등 주요 위법 특약 패턴이 감지되지 않았습니다.",
            ),
        )
