"""Deterministic risk rule engine for Korean residential lease contracts."""

from __future__ import annotations

from datetime import date, datetime

from checkmate.rules.parsers import addresses_match, parse_korean_amount
from checkmate.schemas.analysis import RuleEvidence, RuleResult, RuleStatus, Severity
from checkmate.schemas.documents import LeaseContract, MarketPriceInput, Registry

_HIGH_RISK_RIGHT_KEYWORDS = ("압류", "가압류", "가처분", "경매", "신탁")
_PRIOR_CLAIM_KEYWORDS = ("근저당", "전세권", "임차권", "가압류", "압류", "담보가등기")
_RISKY_LEASE_SPECIAL_PATTERNS: list[tuple[str, str, Severity]] = [
    ("전입신고", "전입신고 금지/제한 특약은 대항력 확보를 방해할 위험이 있습니다.", Severity.HIGH),
    ("확정일자", "확정일자 부여 제한 특약은 우선변제권 확보를 저해할 수 있습니다.", Severity.HIGH),
    ("보증금 반환 책임", "임대인의 보증금 반환 책임을 면제·전가하는 불공정 특약 의심.", Severity.HIGH),
    ("해지 시 배상", "일방적 해지 면책 특약은 임차인에게 불리할 수 있습니다.", Severity.MEDIUM),
    ("일체 임차인", "수선·원상복구 의무를 일체 임차인에게 전가하는 포괄 특약 확인 필요.", Severity.MEDIUM),
    ("대항력 포기", "법정 대항력·우선변제권 포기를 요구하는 무효/위험 특약 의심.", Severity.HIGH),
]


class LeaseRuleEngine:
    """Evaluates lease contract + registry + market price with zero-hallucination math."""

    @classmethod
    def run(
        cls,
        contract: LeaseContract,
        registry: Registry,
        market_price: MarketPriceInput | None = None,
        reference_date: date | None = None,
    ) -> list[RuleResult]:
        today = reference_date or date.today()
        return [
            cls._check_address(contract, registry),
            cls._check_owner(contract, registry),
            cls._check_prior_rights(contract, registry),
            cls._check_jeonse_ratio(contract, registry, market_price),
            cls._check_issue_date(registry, today),
            cls._check_special_terms(contract),
        ]

    @staticmethod
    def _check_address(contract: LeaseContract, registry: Registry) -> RuleResult:
        if not contract.address.strip() or not registry.property_address.strip():
            return RuleResult(
                rule_id="ADDR_MATCH",
                status=RuleStatus.UNKNOWN,
                severity=Severity.HIGH,
                title="소재지 일치 확인",
                evidence=RuleEvidence(
                    contract_value=contract.address or None,
                    reference_value=registry.property_address or None,
                    detail="계약서 또는 등기부등본 소재지가 비어 있어 비교할 수 없습니다.",
                ),
            )

        if addresses_match(contract.address, registry.property_address):
            return RuleResult(
                rule_id="ADDR_MATCH",
                status=RuleStatus.PASS,
                severity=Severity.INFO,
                title="소재지 일치 확인",
                evidence=RuleEvidence(
                    contract_value=contract.address,
                    reference_value=registry.property_address,
                    detail="계약서 소재지와 등기사항전부증명서 표제부 소재지가 일치합니다.",
                ),
            )

        return RuleResult(
            rule_id="ADDR_MATCH",
            status=RuleStatus.FAIL,
            severity=Severity.HIGH,
            title="소재지 불일치 위험",
            evidence=RuleEvidence(
                contract_value=contract.address,
                reference_value=registry.property_address,
                detail="계약서상 주소와 등기부등본 표제부 주소(또는 동·호수)가 일치하지 않습니다.",
            ),
        )

    @staticmethod
    def _check_owner(contract: LeaseContract, registry: Registry) -> RuleResult:
        lessor = contract.lessor_name.replace(" ", "").strip()
        owner = registry.owner_name.replace(" ", "").strip()
        if not lessor or not owner:
            return RuleResult(
                rule_id="OWNER_MATCH",
                status=RuleStatus.UNKNOWN,
                severity=Severity.HIGH,
                title="임대인-등기부 소유자 일치 확인",
                evidence=RuleEvidence(
                    contract_value=contract.lessor_name or None,
                    reference_value=registry.owner_name or None,
                    detail="임대인 또는 등기부 갑구 소유자 정보가 누락되었습니다.",
                ),
            )

        owner_tokens = [tok.strip() for tok in owner.split(",") if tok.strip()]
        if lessor in owner_tokens:
            if len(owner_tokens) > 1:
                return RuleResult(
                    rule_id="OWNER_MATCH",
                    status=RuleStatus.WARN,
                    severity=Severity.MEDIUM,
                    title="공동소유 물건 임대인 확인",
                    evidence=RuleEvidence(
                        contract_value=contract.lessor_name,
                        reference_value=registry.owner_name,
                        detail="등기부상 공동소유자 중 1인만 기재되었습니다. 과반수 지분 동의 및 위임장을 확인하세요.",
                    ),
                )
            return RuleResult(
                rule_id="OWNER_MATCH",
                status=RuleStatus.PASS,
                severity=Severity.INFO,
                title="임대인-등기부 소유자 일치",
                evidence=RuleEvidence(
                    contract_value=contract.lessor_name,
                    reference_value=registry.owner_name,
                    detail="계약서상 임대인과 등기부 갑구 최종 소유자가 일치합니다.",
                ),
            )

        return RuleResult(
            rule_id="OWNER_MATCH",
            status=RuleStatus.FAIL,
            severity=Severity.HIGH,
            title="임대인-등기부 소유자 불일치",
            evidence=RuleEvidence(
                contract_value=contract.lessor_name,
                reference_value=registry.owner_name,
                detail="계약서 임대인과 등기부 소유자가 다릅니다. 적법한 대리권(위임장·인감증명) 또는 신탁원부 확인이 필수입니다.",
            ),
        )

    @staticmethod
    def _sum_prior_claims(registry: Registry) -> tuple[int, list[str]]:
        total = 0
        critical_flags: list[str] = []
        for right in registry.rights:
            rtype = right.type.strip()
            if any(kw in rtype for kw in _HIGH_RISK_RIGHT_KEYWORDS):
                critical_flags.append(f"{rtype}({right.amount:,}원)")
            if any(kw in rtype for kw in _PRIOR_CLAIM_KEYWORDS):
                total += right.amount
        return total, critical_flags

    @classmethod
    def _check_prior_rights(cls, contract: LeaseContract, registry: Registry) -> RuleResult:
        total_claims, critical_flags = cls._sum_prior_claims(registry)
        if critical_flags:
            return RuleResult(
                rule_id="PRIOR_RIGHTS",
                status=RuleStatus.FAIL,
                severity=Severity.HIGH,
                title="치명적 선순위 권리 제한(압류·경매·신탁) 발견",
                evidence=RuleEvidence(
                    contract_value=f"보증금 {contract.deposit_amount:,}원",
                    reference_value=", ".join(critical_flags),
                    detail=f"등기부에 {', '.join(critical_flags)} 등 권리 침해/신탁 내역이 존재합니다. 선순위 총액: {total_claims:,}원.",
                    computed_metrics={
                        "total_prior_claims_krw": total_claims,
                        "critical_flags": critical_flags,
                    },
                ),
            )

        if total_claims > 0:
            return RuleResult(
                rule_id="PRIOR_RIGHTS",
                status=RuleStatus.WARN,
                severity=Severity.MEDIUM,
                title="선순위 근저당·전세권 등 채권 존재",
                evidence=RuleEvidence(
                    contract_value=f"보증금 {contract.deposit_amount:,}원",
                    reference_value=f"선순위 합계 {total_claims:,}원 ({len(registry.rights)}건)",
                    detail=f"을구 등에 선순위 채권 합계 {total_claims:,}원이 설정되어 있습니다. 보증금과의 합산 전세가율을 반드시 확인하세요.",
                    computed_metrics={
                        "total_prior_claims_krw": total_claims,
                        "right_count": len(registry.rights),
                    },
                ),
            )

        return RuleResult(
            rule_id="PRIOR_RIGHTS",
            status=RuleStatus.PASS,
            severity=Severity.INFO,
            title="선순위 권리관계 특이사항 없음",
            evidence=RuleEvidence(
                contract_value=f"보증금 {contract.deposit_amount:,}원",
                reference_value="선순위 채권 0원",
                detail="등기부상 압류·근저당·선순위 전세권 등 선순위 부담이 확인되지 않았습니다.",
                computed_metrics={"total_prior_claims_krw": 0},
            ),
        )

    @classmethod
    def _check_jeonse_ratio(
        cls,
        contract: LeaseContract,
        registry: Registry,
        market_price: MarketPriceInput | None,
    ) -> RuleResult:
        if market_price is None:
            return RuleResult(
                rule_id="JEONSE_RATIO",
                status=RuleStatus.UNKNOWN,
                severity=Severity.LOW,
                title="전세가율(선순위 포함) 진단",
                evidence=RuleEvidence(
                    contract_value=f"{contract.deposit_amount:,}원",
                    detail="시세 데이터가 제공되지 않아 전세가율을 계산하지 않았습니다.",
                ),
            )

        parsed_market = parse_korean_amount(market_price.price)
        if not parsed_market or parsed_market <= 0:
            return RuleResult(
                rule_id="JEONSE_RATIO",
                status=RuleStatus.UNKNOWN,
                severity=Severity.MEDIUM,
                title="전세가율 진단 파싱 오류",
                evidence=RuleEvidence(
                    contract_value=f"{contract.deposit_amount:,}원",
                    reference_value=str(market_price.price),
                    detail=f"시세 문자열 '{market_price.price}'를 금액으로 변환할 수 없습니다.",
                ),
            )

        prior_claims, _ = cls._sum_prior_claims(registry)
        deposit_only_ratio = (contract.deposit_amount / parsed_market) * 100.0
        combined_exposure = contract.deposit_amount + prior_claims
        combined_ratio = (combined_exposure / parsed_market) * 100.0

        metrics = {
            "deposit_krw": contract.deposit_amount,
            "prior_claims_krw": prior_claims,
            "combined_exposure_krw": combined_exposure,
            "market_price_krw": parsed_market,
            "deposit_ratio_pct": round(deposit_only_ratio, 2),
            "combined_ratio_pct": round(combined_ratio, 2),
        }
        ref_str = f"시세 {parsed_market:,}원 (선순위 {prior_claims:,}원 포함 합산 {combined_exposure:,}원)"

        if combined_ratio >= 80.0:
            return RuleResult(
                rule_id="JEONSE_RATIO",
                status=RuleStatus.FAIL,
                severity=Severity.HIGH,
                title="깡통전세 고위험 (선순위 합산 전세가율 80% 이상)",
                evidence=RuleEvidence(
                    contract_value=f"보증금 {contract.deposit_amount:,}원",
                    reference_value=ref_str,
                    detail=(
                        f"단독 전세가율 {deposit_only_ratio:.1f}%, 선순위 채권 합산 부채비율 {combined_ratio:.1f}%로 "
                        "보증금 미회수(깡통전세) 및 보증보험 가입 거절 위험이 매우 높습니다."
                    ),
                    computed_metrics=metrics,
                ),
            )

        if combined_ratio >= 70.0:
            return RuleResult(
                rule_id="JEONSE_RATIO",
                status=RuleStatus.WARN,
                severity=Severity.MEDIUM,
                title="전세가율 주의 구간 (70% 이상 ~ 80% 미만)",
                evidence=RuleEvidence(
                    contract_value=f"보증금 {contract.deposit_amount:,}원",
                    reference_value=ref_str,
                    detail=(
                        f"선순위 채권 합산 부채비율이 {combined_ratio:.1f}%로 주의 구간입니다. "
                        "잔금일 근저당 말소 조건 또는 HUG 보증보험 가입 가능 여부를 확인하세요."
                    ),
                    computed_metrics=metrics,
                ),
            )

        if deposit_only_ratio < 40.0 and contract.rent_amount == 0:
            return RuleResult(
                rule_id="JEONSE_RATIO",
                status=RuleStatus.WARN,
                severity=Severity.LOW,
                title="시세 대비 보증금 현저히 낮음 (신탁·특수계약 확인)",
                evidence=RuleEvidence(
                    contract_value=f"보증금 {contract.deposit_amount:,}원",
                    reference_value=ref_str,
                    detail=f"순수 전세 보증금이 시세 대비 {deposit_only_ratio:.1f}%로 비정상적으로 낮습니다. 권리 하자 여부를 점검하세요.",
                    computed_metrics=metrics,
                ),
            )

        return RuleResult(
            rule_id="JEONSE_RATIO",
            status=RuleStatus.PASS,
            severity=Severity.INFO,
            title="전세가율 안전 범위",
            evidence=RuleEvidence(
                contract_value=f"보증금 {contract.deposit_amount:,}원",
                reference_value=ref_str,
                detail=f"단독 전세가율 {deposit_only_ratio:.1f}%, 선순위 합산 비율 {combined_ratio:.1f}%로 양호한 수준입니다.",
                computed_metrics=metrics,
            ),
        )

    @staticmethod
    def _check_issue_date(registry: Registry, today: date) -> RuleResult:
        raw_date = registry.issue_date.strip()
        if not raw_date:
            return RuleResult(
                rule_id="ISSUE_DATE",
                status=RuleStatus.WARN,
                severity=Severity.MEDIUM,
                title="등기부 발급일자 미확인",
                evidence=RuleEvidence(
                    detail="등기사항전부증명서 발급일이 확인되지 않습니다. 계약 및 잔금 당일 발급본을 대조하세요."
                ),
            )

        try:
            issued = datetime.strptime(raw_date, "%Y-%m-%d").date()
        except ValueError:
            return RuleResult(
                rule_id="ISSUE_DATE",
                status=RuleStatus.UNKNOWN,
                severity=Severity.MEDIUM,
                title="등기부 발급일자 형식 확인 필요",
                evidence=RuleEvidence(
                    reference_value=raw_date,
                    detail=f"발급일 '{raw_date}' 형식을 해석할 수 없습니다 (YYYY-MM-DD 필요).",
                ),
            )

        age_days = (today - issued).days
        if age_days > 30:
            return RuleResult(
                rule_id="ISSUE_DATE",
                status=RuleStatus.FAIL,
                severity=Severity.HIGH,
                title="오래된 등기부등본 사용 (30일 초과)",
                evidence=RuleEvidence(
                    reference_value=raw_date,
                    detail=f"등기부 발급 후 {age_days}일이 경과했습니다. 그사이 근저당·가압류 변동 위험이 있어 즉시 재발급이 필요합니다.",
                    computed_metrics={"issue_age_days": age_days},
                ),
            )

        if age_days > 7:
            return RuleResult(
                rule_id="ISSUE_DATE",
                status=RuleStatus.WARN,
                severity=Severity.MEDIUM,
                title="등기부 최신성 주의 (7일 초과)",
                evidence=RuleEvidence(
                    reference_value=raw_date,
                    detail=f"등기부 발급 후 {age_days}일이 경과했습니다. 계약·잔금 당일 최신 발급본을 재확인하세요.",
                    computed_metrics={"issue_age_days": age_days},
                ),
            )

        return RuleResult(
            rule_id="ISSUE_DATE",
            status=RuleStatus.PASS,
            severity=Severity.INFO,
            title="등기부 발급일 최신",
            evidence=RuleEvidence(
                reference_value=raw_date,
                detail=f"최근 7일 이내({age_days}일 전) 발급된 등기사항전부증명서입니다.",
                computed_metrics={"issue_age_days": age_days},
            ),
        )

    @staticmethod
    def _check_special_terms(contract: LeaseContract) -> RuleResult:
        flagged: list[str] = []
        highest = Severity.INFO
        for term in contract.special_terms:
            for keyword, msg, sev in _RISKY_LEASE_SPECIAL_PATTERNS:
                if keyword in term:
                    flagged.append(f"[{term}] -> {msg}")
                    if sev == Severity.HIGH:
                        highest = Severity.HIGH
                    elif sev == Severity.MEDIUM and highest != Severity.HIGH:
                        highest = Severity.MEDIUM

        if flagged:
            return RuleResult(
                rule_id="LEASE_SPECIAL_TERMS",
                status=RuleStatus.FAIL if highest == Severity.HIGH else RuleStatus.WARN,
                severity=highest,
                title="임대차 특약사항 불공정/위험 조항 탐지",
                evidence=RuleEvidence(
                    contract_value="; ".join(contract.special_terms),
                    detail=" / ".join(flagged),
                    computed_metrics={"flagged_count": len(flagged)},
                ),
            )

        return RuleResult(
            rule_id="LEASE_SPECIAL_TERMS",
            status=RuleStatus.PASS,
            severity=Severity.INFO,
            title="임대차 특약사항 위험 조항 없음",
            evidence=RuleEvidence(
                contract_value="; ".join(contract.special_terms) if contract.special_terms else "없음",
                detail="권리 포기를 강제하거나 보증금 회수를 침해하는 위험 특약 패턴이 감지되지 않았습니다.",
            ),
        )
