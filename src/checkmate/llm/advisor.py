"""Grounded explanation advisors (Template offline default + Ollama/OpenAI adapters)."""

from __future__ import annotations

from typing import Literal, Protocol

import httpx

from checkmate.schemas.analysis import Citation, RuleResult, RuleStatus, Severity


class LLMProvider(Protocol):
    """Unified interface for grounded contract analysis synthesis."""

    mode_name: str

    def generate_advice(
        self,
        domain: Literal["lease", "labor"],
        rules: list[RuleResult],
        citations: list[Citation],
    ) -> str:
        ...


class TemplateGroundedAdvisor:
    """Zero-dependency deterministic grounded advisor citing verified rules and statutes."""

    mode_name = "template"

    def generate_advice(
        self,
        domain: Literal["lease", "labor"],
        rules: list[RuleResult],
        citations: list[Citation],
    ) -> str:
        domain_label = "주택 임대차 계약" if domain == "lease" else "근로계약"
        failed = [r for r in rules if r.status == RuleStatus.FAIL]
        warned = [r for r in rules if r.status == RuleStatus.WARN]
        unknown = [r for r in rules if r.status == RuleStatus.UNKNOWN]

        if any(r.severity == Severity.HIGH for r in failed):
            grade = "고위험 (계약 전 시정·재확인 필수)"
        elif failed or any(r.severity == Severity.MEDIUM for r in warned):
            grade = "주의 필요 (일부 항목 보완 권장)"
        else:
            grade = "양호 (주요 정량 기준 충족)"

        lines = [
            "### 1. [종합 요약]",
            f"- **대상**: {domain_label}",
            f"- **진단 등급**: {grade} (위험 FAIL {len(failed)}건 / 주의 WARN {len(warned)}건 / 미확인 {len(unknown)}건)",
            "",
            "### 2. [주요 위험 및 주의 요소]",
        ]

        flagged = failed + warned
        if not flagged:
            lines.append("- 확정적 규칙 검증에서 특이 위험 요소가 발견되지 않았습니다.")
        else:
            for item in flagged:
                badge = "FAIL" if item.status == RuleStatus.FAIL else "WARN"
                lines.append(
                    f"- **[{badge}/{item.severity.value}] {item.title} (`{item.rule_id}`)**: {item.evidence.detail}"
                )

        lines.extend(["", "### 3. [관련 법령 근거]"])
        if not citations:
            lines.append("- 검색된 관련 법령 조항이 없습니다.")
        else:
            for cit in citations[:5]:
                title_part = f"({cit.article_title})" if cit.article_title else ""
                excerpt = cit.excerpt.replace("\n", " ").strip()[:140]
                lines.append(f"- **{cit.law_name} {cit.article_id}{title_part}**: {excerpt}...")

        lines.extend(["", "### 4. [행동 가이드]"])
        if domain == "lease":
            lines.extend(
                [
                    "1. 계약 당일·잔금일 직전에 최신 등기사항전부증명서를 재발급하여 갑구·을구 변동 여부를 대조하세요.",
                    "2. 선순위 근저당·보증금 합산 비율이 높다면 잔금과 동시에 말소하는 특약 또는 전세보증금 반환보증 가입 가능 여부를 확인하세요.",
                    "3. 주택 인도 + 전입신고 + 확정일자 확보를 지연시키거나 대항력을 제한하는 특약 문구는 삭제·수정하세요.",
                ]
            )
        else:
            lines.extend(
                [
                    "1. 최저임금·소정근로시간·휴게시간·임금 구성항목이 서면 계약서에 명확히 기재되었는지 확인하세요.",
                    "2. 위약금 예정, 퇴직금 사전 포기, 주 52시간 초과 또는 포괄 무제한 연장 등 강행법규 위반 조항은 서명 전 수정을 요청하세요.",
                    "3. 수습 기간 급여 감액은 1년 이상 계약·최대 3개월·90% 이상 요건을 모두 충족할 때만 제한적으로 허용됩니다.",
                ]
            )

        return "\n".join(lines)


def check_ollama_status(
    base_url: str = "http://localhost:11434",
    timeout: float = 2.0,
) -> tuple[bool, list[str]]:
    """Return (is_reachable, installed_model_names) from a local Ollama server."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        models = [
            m.get("name", "")
            for m in resp.json().get("models", [])
            if m.get("name")
        ]
        return True, models
    except Exception:
        return False, []


class OllamaAdvisor:
    """Local open-source LLM adapter via Ollama REST API with automatic fallback."""

    mode_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "exaone3.5:2.4b",
        timeout: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.last_used_fallback: bool = False
        self.last_error: str | None = None
        self._fallback = TemplateGroundedAdvisor()

    def generate_advice(
        self,
        domain: Literal["lease", "labor"],
        rules: list[RuleResult],
        citations: list[Citation],
    ) -> str:
        prompt = _build_grounded_prompt(domain, rules, citations)
        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "당신은 한국 부동산 임대차 및 노동법 계약 검토 전문가입니다. 주어진 규칙 결과와 법령 근거만 인용해 간결히 답변하세요.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 512},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "").strip()
            if content:
                self.last_used_fallback = False
                self.last_error = None
                return content
            self.last_used_fallback = True
            self.last_error = "Empty response from Ollama"
            return self._fallback.generate_advice(domain, rules, citations)
        except Exception as exc:
            self.last_used_fallback = True
            self.last_error = str(exc)
            return self._fallback.generate_advice(domain, rules, citations)


class OpenAICompatibleAdvisor:
    """OpenAI-compatible /v1/chat/completions adapter (works with vLLM, OpenAI, etc.)."""

    mode_name = "openai"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._fallback = TemplateGroundedAdvisor()

    def generate_advice(
        self,
        domain: Literal["lease", "labor"],
        rules: list[RuleResult],
        citations: list[Citation],
    ) -> str:
        if not self.api_key:
            return self._fallback.generate_advice(domain, rules, citations)
        prompt = _build_grounded_prompt(domain, rules, citations)
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "당신은 한국 계약 검토 전문가입니다. 아래 검증 결과와 법령 조문만 근거로 답변하세요.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()
            return content or self._fallback.generate_advice(domain, rules, citations)
        except Exception:
            return self._fallback.generate_advice(domain, rules, citations)


def _build_grounded_prompt(
    domain: Literal["lease", "labor"],
    rules: list[RuleResult],
    citations: list[Citation],
) -> str:
    rule_lines = "\n".join(
        f"- [{r.status.value}/{r.severity.value}] {r.rule_id} ({r.title}): {r.evidence.detail}"
        for r in rules
    )
    cit_lines = "\n".join(
        f"- {c.law_name} {c.article_id} ({c.article_title}): {c.excerpt[:220]}"
        for c in citations[:6]
    )
    return (
        f"[도메인] {domain}\n\n"
        f"[확정적 규칙 검증 결과]\n{rule_lines}\n\n"
        f"[검색된 근거 법령]\n{cit_lines}\n\n"
        "위 사실만을 바탕으로 [종합 요약], [주요 위험 요소], [행동 가이드] 3개 섹션으로 간결히 작성하세요."
    )
