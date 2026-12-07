"""Lightweight Streamlit Demo UI for CheckMate v2."""

from __future__ import annotations

import time
from pathlib import Path

import pymupdf
import streamlit as st

from checkmate.config import get_settings
from checkmate.ingestion.build_index import load_hybrid_retriever
from checkmate.llm.advisor import OllamaAdvisor, TemplateGroundedAdvisor, check_ollama_status
from checkmate.llm.verifier import verify_advice_grounding
from checkmate.pipeline.analyzer import CheckMateAnalyzer
from checkmate.privacy.redactor import redact_pdf
from checkmate.schemas.documents import (
    LaborContract,
    LeaseContract,
    MarketPriceInput,
    Registry,
    RegistryRight,
)


@st.cache_resource
def _get_retriever():
    return load_hybrid_retriever(enable_reranker=True)


def _make_demo_contract_pdf() -> tuple[bytes, str]:
    target_address = "서울특별시 강남구 역삼동 123-45 101동 502호"
    doc = pymupdf.open()
    page = doc.new_page()
    malgun = Path("C:/Windows/Fonts/malgun.ttf")
    if malgun.exists():
        page.insert_font(fontname="malgun", fontfile=str(malgun))
        fontname = "malgun"
    else:
        fontname = "helv"

    lines = [
        "주택임대차 표준계약서 (데모)",
        f"소재지: {target_address}",
        "임대인: 홍길동 (010-1234-5678)",
        "임차인: 김철수 (주민번호: 900101-1234567)",
        "임차인 연락처: 010-9876-5432 / tenant.kim@example.com",
    ]
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=12, fontname=fontname)
        y += 24
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes, target_address


def _render_grounding_status(warnings: list[str]) -> None:
    if not warnings:
        st.success("Numeric/Citation Grounding 검증 통과 (수치·조항 왜곡/누락 0건)")
    else:
        for w in warnings:
            st.warning(w)


def main() -> None:
    st.set_page_config(page_title="CheckMate v2 Demo", layout="wide")
    st.title("CheckMate v2 — Legal RAG · Risk Engine · Physical PDF Redaction")
    st.caption(
        "Local Open-Source Pipeline (Kiwi BM25 + multilingual-e5-small + RRF + mmarco Reranker + PyMuPDF)"
    )

    retriever = _get_retriever()
    tab_search, tab_analyze, tab_redact = st.tabs(
        ["1. Hybrid Legal Search", "2. Contract Risk Analyzer", "3. True PDF Redaction"]
    )

    with tab_search:
        st.subheader("Compare Retrieval Modes Side-by-Side")
        query = st.text_input(
            "법률 질의 입력",
            value="집주인이 바뀌어도 세입자가 보증금을 지킬 수 있는 대항력 요건이 뭔가요?",
        )
        col1, col2 = st.columns([2, 1])
        with col1:
            domain = st.selectbox("도메인 필터", ["전체", "lease", "labor"])
        with col2:
            top_k = st.slider("Top-K", min_value=1, max_value=10, value=3)

        if st.button("검색 비교 실행", type="primary"):
            dom = None if domain == "전체" else domain
            cols = st.columns(4)
            for col, mode in zip(cols, ["bm25", "dense", "hybrid", "hybrid_rerank"], strict=True):
                resp = retriever.search(query, mode=mode, top_k=top_k, domain=dom)  # type: ignore[arg-type]
                with col:
                    st.markdown(f"**`{mode}`** ({resp.latency_ms.get('total_ms', 0)} ms)")
                    for rank, hit in enumerate(resp.hits, start=1):
                        c = hit.chunk
                        st.info(
                            f"**#{rank} {c.law_name} {c.article_id}** ({c.article_title})\n\n"
                            f"score={hit.score:.4f}\n\n{c.text[:220]}..."
                        )

    with tab_analyze:
        st.subheader("Deterministic Rule Engine + Grounded Legal RAG")
        cfg = get_settings()
        ollama_up, installed_models = check_ollama_status(cfg.ollama_base_url)

        if ollama_up and installed_models:
            st.success(
                f"로컬 Ollama 연결됨 (`{cfg.ollama_base_url}`) · 설치된 모델: {', '.join(installed_models)}"
            )
        elif ollama_up:
            st.warning(
                f"로컬 Ollama 연결됨 (`{cfg.ollama_base_url}`) · 설치된 모델 없음 (`ollama pull {cfg.ollama_model}` 필요)"
            )
        else:
            st.info(
                f"로컬 Ollama 미실행 (`{cfg.ollama_base_url}`) · 오프라인 템플릿 모드로 동작합니다."
            )

        c_adv1, c_adv2 = st.columns([2, 1])
        with c_adv1:
            advisor_choice = st.radio(
                "리포트 생성 방식",
                [
                    "오프라인 템플릿 (TemplateGroundedAdvisor)",
                    "로컬 오픈소스 LLM (Ollama)",
                    "템플릿 vs 로컬 LLM 나란히 비교",
                ],
                horizontal=True,
            )
        with c_adv2:
            model_options = installed_models if installed_models else [cfg.ollama_model]
            default_idx = (
                model_options.index(cfg.ollama_model) if cfg.ollama_model in model_options else 0
            )
            selected_model = st.selectbox("Ollama 모델", model_options, index=default_idx)

        mode = st.radio("검색 모드", ["hybrid_rerank", "hybrid", "bm25", "dense"], horizontal=True)
        contract_type = st.selectbox(
            "계약서 프리셋 (아래 입력값에서 직접 수정 가능)",
            [
                "임대차 고위험 샘플 (선순위 근저당 + 특약)",
                "근로계약 고위험 샘플 (수습감액 + 초과근로 + 위약금)",
            ],
        )

        is_lease = "임대차" in contract_type
        with st.expander("계약서 · 등기부 입력값 직접 수정하기", expanded=False):
            if is_lease:
                f1, f2 = st.columns(2)
                with f1:
                    c_addr = st.text_input("계약서 소재지", value="서울특별시 강남구 역삼동 100-1 302호")
                    c_lessor = st.text_input("계약서 임대인", value="홍길동")
                    c_deposit = st.number_input("보증금 (원)", min_value=0, value=220_000_000, step=10_000_000)
                    c_terms_raw = st.text_area(
                        "임대차 특약사항 (줄바꿈 구분)",
                        value="전입신고는 잔금 후 3개월 뒤에 진행하기로 한다.",
                    )
                with f2:
                    r_addr = st.text_input("등기부 표제부 소재지", value="서울 강남구 역삼동 100-1 302호")
                    r_owner = st.text_input("등기부 갑구 소유자", value="홍길동")
                    r_issue_date = st.text_input("등기부 발급일 (YYYY-MM-DD)", value="2026-10-01")
                    r_prior_amt = st.number_input("선순위 근저당 채권최고액 (원)", min_value=0, value=150_000_000, step=10_000_000)
                    m_price_str = st.text_input("시세 (예: 4억원, 2억 5,000만원)", value="4억원")
            else:
                f1, f2 = st.columns(2)
                with f1:
                    l_employer = st.text_input("사업주(상호)", value="(주)샘플테크")
                    l_start = st.text_input("근로개시일 (YYYY-MM-DD)", value="2026-01-01")
                    l_end = st.text_input("근로종료일 (정규/무기면 빈칸)", value="2026-06-30")
                    l_salary = st.number_input("급여 (원)", min_value=0, value=2_156_880, step=50_000)
                    l_salary_type = st.selectbox("급여 기준", ["monthly", "hourly"])
                with f2:
                    l_hours = st.text_input("소정근로시간", value="1일 10시간, 주 6일")
                    l_prob_months = st.number_input("수습 기간 (개월)", min_value=0, value=3, step=1)
                    l_prob_ratio = st.slider("수습 급여 비율", min_value=0.5, max_value=1.0, value=0.9, step=0.05)
                    l_terms_raw = st.text_area(
                        "근로계약 특약사항 (줄바꿈 구분)",
                        value="중도 퇴사 시 위약금 200만원을 배상한다.\n퇴직금은 월급에 포함한다.",
                    )

        if st.button("계약서 분석 실행", type="primary"):
            if advisor_choice == "로컬 오픈소스 LLM (Ollama)":
                chosen_advisor = OllamaAdvisor(base_url=cfg.ollama_base_url, model=selected_model)
            else:
                chosen_advisor = TemplateGroundedAdvisor()

            analyzer = CheckMateAnalyzer(retriever=retriever, advisor=chosen_advisor)
            with st.spinner("규칙 검증, 법령 검색 및 리포트를 생성 중입니다..."):
                if is_lease:
                    contract = LeaseContract(
                        address=c_addr,
                        lessor_name=c_lessor,
                        deposit_amount=int(c_deposit),
                        special_terms=[t.strip() for t in c_terms_raw.splitlines() if t.strip()],
                    )
                    rights = (
                        [RegistryRight(type="근저당권", rank=1, amount=int(r_prior_amt), holder_name="OO은행")]
                        if r_prior_amt > 0
                        else []
                    )
                    registry = Registry(
                        property_address=r_addr,
                        owner_name=r_owner,
                        issue_date=r_issue_date,
                        rights=rights,
                    )
                    market = MarketPriceInput(price=m_price_str) if m_price_str.strip() else None
                    res = analyzer.analyze_lease(
                        contract,
                        registry,
                        market_price=market,
                        search_mode=mode,  # type: ignore[arg-type]
                    )
                else:
                    contract_labor = LaborContract(
                        employer_name=l_employer,
                        start_date=l_start,
                        end_date=l_end.strip() or None,
                        salary=int(l_salary),
                        salary_type=l_salary_type,
                        work_hours=l_hours,
                        probation_months=int(l_prob_months),
                        probation_pay_ratio=float(l_prob_ratio),
                        special_terms=[t.strip() for t in l_terms_raw.splitlines() if t.strip()],
                    )
                    res = analyzer.analyze_labor(contract_labor, search_mode=mode)  # type: ignore[arg-type]

                ollama_advice: str | None = None
                ollama_ms = 0.0
                ollama_mode_label = ""
                ollama_error: str | None = None
                ollama_warnings: list[str] = []
                if advisor_choice == "템플릿 vs 로컬 LLM 나란히 비교":
                    ollama_adv = OllamaAdvisor(base_url=cfg.ollama_base_url, model=selected_model)
                    t_llm = time.perf_counter()
                    ollama_advice = ollama_adv.generate_advice(
                        domain=res.domain, rules=res.rules, citations=res.citations
                    )
                    ollama_ms = round((time.perf_counter() - t_llm) * 1000, 2)
                    ollama_mode_label = (
                        "template (ollama fallback)"
                        if ollama_adv.last_used_fallback
                        else f"ollama:{selected_model}"
                    )
                    ollama_error = ollama_adv.last_error
                    ollama_warnings = verify_advice_grounding(
                        advice=ollama_advice, rules=res.rules, citations=res.citations
                    ).warnings

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Advisor 모드", res.advisor_mode)
            m2.metric("규칙 검증", f"{res.latency_ms.get('rules_ms', 0)} ms")
            m3.metric("법령 RAG 검색", f"{res.latency_ms.get('rag_ms', 0)} ms")
            m4.metric("리포트 생성", f"{res.latency_ms.get('advisor_ms', 0)} ms")

            for r in res.rules:
                st.write(
                    f"- **[{r.status.value}/{r.severity.value}] {r.title}** (`{r.rule_id}`): {r.evidence.detail}"
                )
            st.markdown("---")

            if advisor_choice == "템플릿 vs 로컬 LLM 나란히 비교" and ollama_advice is not None:
                col_t, col_o = st.columns(2)
                with col_t:
                    st.markdown(
                        f"#### 오프라인 템플릿 (`template` · {res.latency_ms.get('advisor_ms', 0)} ms)"
                    )
                    _render_grounding_status(res.grounding_warnings)
                    st.markdown(res.advice)
                with col_o:
                    st.markdown(f"#### 로컬 오픈소스 LLM (`{ollama_mode_label}` · {ollama_ms} ms)")
                    if ollama_error:
                        st.warning(f"Ollama fallback 발생: {ollama_error}")
                    _render_grounding_status(ollama_warnings)
                    st.markdown(ollama_advice)
            else:
                if isinstance(chosen_advisor, OllamaAdvisor) and chosen_advisor.last_error:
                    st.warning(f"Ollama fallback 발생: {chosen_advisor.last_error}")
                _render_grounding_status(res.grounding_warnings)
                st.markdown(res.advice)

    with tab_redact:
        st.subheader("PyMuPDF Physical PDF Redaction & Zero-Leak Verification")
        uploaded = st.file_uploader("PDF 업로드 (비워두면 내장 샘플 PDF 사용)", type=["pdf"])
        names_input = st.text_input("추가 마스킹 대상 성명 (쉼표 구분)", value="홍길동, 김철수")
        addrs_input = st.text_area(
            "추가 마스킹 대상 개인 주소 (줄바꿈 구분, 비워도 '임대인/임차인 주소'는 자동 탐지)",
            value="",
            height=68,
        )
        target_addr = st.text_input(
            "분석용 보존 주소 (Target Address)",
            value="서울특별시 강남구 역삼동 123-45 101동 502호",
        )

        if st.button("물리 Redaction 실행 및 텍스트 검증"):
            if uploaded is not None:
                pdf_bytes = uploaded.read()
            else:
                pdf_bytes, target_addr = _make_demo_contract_pdf()

            before_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            before_txt = "\n".join(p.get_text("text") for p in before_doc)
            before_doc.close()

            names = [n.strip() for n in names_input.split(",") if n.strip()]
            extra_addrs = [a.strip() for a in addrs_input.splitlines() if a.strip()]
            res_red = redact_pdf(
                pdf_bytes,
                known_names=names,
                known_addresses=extra_addrs,
                target_address=target_addr,
            )

            after_doc = pymupdf.open(stream=res_red.pdf_bytes, filetype="pdf")
            after_txt = "\n".join(p.get_text("text") for p in after_doc)
            after_doc.close()

            c1, c2 = st.columns(2)
            c1.text_area("Before Redaction (PDF Text Layer)", before_txt, height=220)
            c2.text_area("After Redaction (PDF Text Layer)", after_txt, height=220)
            st.success(
                f"Redacted boxes: {res_red.redacted_boxes} | Categories: {res_red.categories} | Leaked PII count: {res_red.leaked_items_count}"
            )
            st.download_button(
                "Redacted PDF 다운로드",
                data=res_red.pdf_bytes,
                file_name="redacted_v2.pdf",
                mime="application/pdf",
            )


if __name__ == "__main__":
    main()
