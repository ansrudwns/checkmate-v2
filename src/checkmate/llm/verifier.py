"""Post-generation numeric and statute-citation grounding verifier for advisor outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from checkmate.schemas.analysis import Citation, RuleResult, RuleStatus

_ARTICLE_REF_RE = re.compile(r"제\d+조(?:의\d+)?")


@dataclass
class GroundingCheck:
    """Result of verifying generated advice against deterministic rule metrics & retrieved citations."""

    passed: bool
    warnings: list[str] = field(default_factory=list)


def verify_advice_grounding(
    advice: str,
    rules: list[RuleResult],
    citations: list[Citation],
) -> GroundingCheck:
    """Detect numeric distortion/omission or ungrounded article citations in LLM advice."""
    warnings: list[str] = []
    text = advice or ""

    for rule in rules:
        if rule.status not in (RuleStatus.FAIL, RuleStatus.WARN):
            continue

        metrics = rule.evidence.computed_metrics
        if rule.rule_id == "JEONSE_RATIO" and metrics:
            prior = metrics.get("prior_claims_krw", 0)
            combined = metrics.get("combined_ratio_pct")
            deposit_only = metrics.get("deposit_ratio_pct")
            if prior and combined is not None:
                combined_str = f"{combined:.1f}"
                deposit_str = f"{deposit_only:.1f}" if deposit_only is not None else ""
                if combined_str not in text:
                    if deposit_str and deposit_str in text:
                        warnings.append(
                            f"[수치 왜곡 주의] `{rule.rule_id}`: 단독 전세가율({deposit_str}%)은 언급되었으나 선순위 채권 합산 부채비율({combined_str}%)이 누락·축약되었습니다."
                        )
                    else:
                        warnings.append(
                            f"[핵심 수치 누락] `{rule.rule_id}`: 선순위 합산 부채비율({combined_str}%)이 생성 리포트에 포함되지 않았습니다."
                        )

        elif rule.rule_id == "WORK_HOURS" and rule.status == RuleStatus.FAIL:
            weekly = metrics.get("weekly_hours") if metrics else None
            if weekly is not None and weekly > 52.0:
                weekly_int = str(int(weekly))
                if "52" not in text and weekly_int not in text:
                    warnings.append(
                        f"[핵심 수치 누락] `{rule.rule_id}`: 주 {weekly:.1f}시간(법정 상한 52시간) 초과 근거 수치가 리포트에 누락되었습니다."
                    )

        elif rule.rule_id == "MIN_WAGE" and rule.status == RuleStatus.FAIL:
            if "최저임금" not in text:
                warnings.append(
                    f"[핵심 쟁점 누락] `{rule.rule_id}`: 최저임금 미달 위험이 리포트 본문에 명시되지 않았습니다."
                )

    # Check that any statute article cited in generated text is backed by retrieved chunks or rule evidence
    allowed_articles: set[str] = set()
    for cit in citations:
        if cit.article_id:
            allowed_articles.add(cit.article_id)
        for ref in _ARTICLE_REF_RE.findall(cit.excerpt):
            allowed_articles.add(ref)
    for rule in rules:
        for field_text in (rule.evidence.detail, rule.evidence.reference_value or ""):
            for ref in _ARTICLE_REF_RE.findall(field_text):
                allowed_articles.add(ref)

    cited_in_text = sorted(set(_ARTICLE_REF_RE.findall(text)))
    ungrounded = [art for art in cited_in_text if art not in allowed_articles]
    if ungrounded:
        warnings.append(
            f"[미검증 조문 인용] 검색된 법령 근거에 없는 조항이 언급되었습니다: {', '.join(ungrounded)}"
        )

    return GroundingCheck(passed=len(warnings) == 0, warnings=warnings)
