# CheckMate v2 — Korean Legal Contract RAG & Risk Analysis

> **CheckMate v2** is an independent, locally reproducible engineering overhaul of [CheckMate v1 (`ansrudwns/2nd-project`)](https://github.com/ansrudwns/2nd-project).  
> While v1 was a 2-week team MVP tightly coupled to Azure PaaS services without retrieval benchmarks or physical PDF redaction, **v2** rebuilds the core search, deterministic rule engine, privacy layer, and quantitative evaluation suite on open-source local models (`kiwipiepy` + `multilingual-e5-small` + `mmarco-mMiniLMv2` + `PyMuPDF`).

---

## 1. Architecture

```mermaid
flowchart LR
    A["14 Korean Statutes PDF (data/raw)"] --> B["PyMuPDF Loader & LegalArticleChunker (2,315 chunks)"]
    B --> C["KiwiLegalTokenizer + BM25Okapi"]
    B --> D["intfloat/multilingual-e5-small (384d Cosine)"]
    C --> E["Weighted RRF Fusion (k=60)"]
    D --> E
    E --> F["Cross-Encoder Reranker (mmarco-mMiniLMv2)"]
    G["Contract + Registry Input"] --> H["Deterministic Rule Engine (Lease & Labor)"]
    H --> I["CheckMateAnalyzer (Rule Verdicts + Legal Citations)"]
    F --> I
    I --> J["Grounded Advisor (Template / Ollama / OpenAI)"]
    J --> M["Numeric & Citation Grounding Verifier"]
    K["Uploaded PDF"] --> L["Zero-Log PII Detector + PyMuPDF apply_redactions()"]
```

---

## 2. What Changed from v1 to v2

| Area | CheckMate v1 (`2nd-project`) | CheckMate v2 (This Repository) |
| :--- | :--- | :--- |
| **Runtime & Reproducibility** | Coupled to Azure AI Search + Azure OpenAI keys; unrunnable locally | Runs 100% offline/locally with CPU open-source models + `uv` + Docker Compose |
| **Legal PDF Chunking** | Raw `pypdf` concatenation without statute boundary awareness | `LegalArticleChunker`: cleans 법제처 headers, separates `부칙`, splits by `제N조(제목)` / `①②③` (`2,315` chunks across 14 statutes) |
| **Search Pipeline** | Single Azure index call with no quantitative evaluation | Modular 4-mode `HybridRetriever` (`bm25`, `dense`, `hybrid` RRF, `hybrid_rerank`) with per-stage latency tracking |
| **Korean Tokenization** | Whitespace/naive splitting | `KiwiLegalTokenizer`: extracts content morphemes + exact article markers (`제3조의2`) + numeric legal units (`52시간`) |
| **Deterministic Rules** | `"2억 500만원"` digit-concat bug (`2500 -> 25M`), deposit-only ratio, naive keyword hour checks | Structured `parse_korean_amount()`, combined `(deposit + prior_claims) / market_price`, unit-aware address diff, time-range work-hour parser, 2025/2026 wage & probation checks |
| **PDF PII Redaction** | Visual black box overlay (`reportlab` + `merge_page`) leaving underlying text extractable | PyMuPDF `add_redact_annot()` + `apply_redactions()` physically deletes text objects + `verify_redaction()` leak check (`0` leaked items) |
| **LLM Grounding Guardrail** | Raw Azure LLM text without numeric or citation verification | `verify_advice_grounding()` detects omitted/distorted rule metrics (e.g. SLM compressing 92.5% combined ratio to 55.0%) and ungrounded article numbers |
| **Evaluation & Tests** | No automated test suite or retrieval benchmark | Warm 8-way retrieval ablation + query-type breakdown (`50` queries), deterministic regression suite (`20` cases / `110` checks), `pytest` suite (`16` tests) |

---

## 3. Quantitative Benchmarks (Observed on Local CPU)

- **Environment**: Windows 11, Python 3.11.9, AMD Ryzen AI 5 340 (6C/12T, 24GB RAM, CPU-only, no NVIDIA GPU).
- **Corpus**: All 14 real Korean statute PDFs bundled from `ansrudwns/2nd-project` (`5` lease statutes, `9` labor statutes).
  - `LegalArticleChunker` (main body, `부칙` excluded): **2,315** chunks
  - `NaiveChunker` baseline (`chunk_size=1000`, `overlap=150`): **732** chunks

### 3.1 Retrieval 8-Way Warm Benchmark (`eval/dataset.jsonl`, 50 Queries: 25 Lease + 25 Labor)

All systems run 1 warmup query before timing so lazy model initialization does not distort average/P95 latency. Reproduce via: `uv run python eval/run_retrieval_eval.py` (outputs saved in `eval/results/retrieval_benchmark.json`).

| System | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | NDCG@5 | Avg Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_naive_bm25_ws` (v1 baseline) | 0.4000 | 0.6000 | 0.6800 | 0.8200 | 0.5245 | 0.6074 | 1.70 | 2.59 |
| `2_legal_bm25_ws` | 0.4400 | 0.5800 | 0.6600 | 0.7200 | 0.5307 | 0.5567 | 4.84 | 7.24 |
| `3_legal_bm25_kiwi` | 0.7800 | 0.9000 | 0.9400 | **0.9800** | 0.8487 | 0.8691 | 5.77 | 8.01 |
| `4_legal_dense_e5` | 0.7600 | 0.8600 | 0.8800 | 0.9000 | 0.8129 | 0.8205 | 21.73 | 28.22 |
| `5_legal_hybrid_rrf` | 0.8200 | 0.9200 | 0.9400 | 0.9600 | 0.8742 | 0.8842 | 31.32 | 38.95 |
| `6a_hybrid_rerank_k5` | **0.8800** | 0.9400 | 0.9400 | 0.9600 | **0.9125** | 0.9163 | 1264.74 | 1494.13 |
| `6b_hybrid_rerank_k10` | **0.8800** | 0.9400 | 0.9400 | 0.9600 | **0.9125** | 0.9163 | 1084.28 | 1233.12 |
| `6c_hybrid_rerank_k20` | 0.8600 | **0.9600** | **0.9600** | 0.9600 | 0.9067 | **0.9189** | 2133.31 | 2454.24 |

*Note: Since evaluation requests `top_k=10` and `HybridRetriever` uses `candidate_pool = max(top_k, rerank_candidates)`, `6a_hybrid_rerank_k5` and `6b_hybrid_rerank_k10` both reranked top-10 RRF candidates (latency difference reflects normal CPU variance).*

#### Query-Type Breakdown (`Recall@1` / `MRR@10`)

| Query Type | N | `3_legal_bm25_kiwi` | `4_legal_dense_e5` | `5_legal_hybrid_rrf` | `6b_hybrid_rerank_k10` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `colloquial_paraphrase` | 14 | 0.57 / 0.714 | 0.57 / 0.657 | 0.64 / 0.747 | **0.79 / 0.830** |
| `exact_term` | 16 | 0.88 / 0.917 | 0.94 / 0.958 | **0.94 / 0.969** | **0.94 / 0.969** |
| `numerical_condition` | 16 | 0.88 / 0.912 | 0.88 / 0.906 | **0.94 / 0.938** | **0.94 / 0.938** |
| `special_term` | 4 | 0.75 / 0.792 | 0.25 / 0.403 | 0.50 / 0.688 | **0.75 / 0.875** |

**Key Engineering Takeaways:**
1. **Article chunking without Korean morphology is insufficient**: Going from naive 1000-char chunks to isolated articles using whitespace tokenization barely changes `MRR@10` (`0.5245 -> 0.5307`) because Korean agglutinative particles (`보증금을`, `임차인이`) break exact lexical matching.
2. **Kiwi morphological + citation tokenization drives the largest sparse leap**: Adding `KiwiLegalTokenizer` boosts `Recall@1` from `0.4400` to `0.7800` (+34.0%p) and `MRR@10` to `0.8487` at `5.77 ms` average warm latency.
3. **Hybrid RRF dominates exact-term & numerical queries under 40ms**: Fusing Kiwi BM25 and `multilingual-e5-small` reaches `Recall@1 = 0.8200` / `MRR@10 = 0.8742` overall (`0.94` Recall@1 on both `exact_term` and `numerical_condition`) in `31.32 ms` (`P95 = 38.95 ms`).
4. **Pareto-Optimal Reranking (`k=10` vs `k=20`) + Conversational Query Gains**: Reranking top-10 candidates with `mmarco-mMiniLMv2-L12-H384-v1` achieves `Recall@1 = 0.8800` and `MRR@10 = 0.9125` in `1084 ms` warm (`P95 = 1233 ms`) — roughly 2x faster and higher top-1 precision than `k=20` (`2133 ms`, `0.8600` R@1), driven heavily by `colloquial_paraphrase` jumping from `0.64 -> 0.79` Recall@1.

### 3.2 Cross-Encoder CPU Optimization (PyTorch vs. ONNX Fusion + Length-Sorted Batching + Dynamic INT8)

Reproduce via:

```powershell
uv run python -m checkmate.retrieval.onnx_reranker
uv run python eval/run_reranker_benchmark.py
```

Comparing all backends over the exact same **Top-10 RRF candidate pool** (`50` queries = `500` `(query, chunk)` pairs, `max_length=512`, 1 warmup query excluded from timing):

| Backend | Recall@1 | Recall@3 | MRR@10 | NDCG@5 | Avg Latency (ms) | P95 Latency (ms) | Speedup | Size (MB) | Top-1 Agreement | Score Corr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_torch_fp32` (PyTorch CPU FP32) | 0.8600 | 0.9400 | 0.9022 | 0.9027 | 1235.85 | 1431.88 | **1.00x** | - | 100.0% | 1.0000 |
| `2_onnx_fp32_full` (Naive Full-Batch Padding) | 0.8600 | 0.9400 | 0.9022 | 0.9027 | 2987.38 | 3960.86 | **0.41x** | 448.9 | 100.0% | 1.0000 |
| `3_onnx_fp32_sorted_bs4` (+ Length-Sorted `bs=4`) | 0.8600 | 0.9400 | 0.9022 | 0.9027 | 1401.26 | 2225.79 | **0.88x** | 448.9 | 100.0% | 1.0000 |
| `4_onnx_int8_sorted_bs4` (+ ORT Fusion + Dynamic INT8) | **0.8800** | **0.9400** | **0.9129** | **0.9085** | **865.91** | **1232.74** | **1.43x** | **112.7** | 98.0% | 0.9552 |

**Key Optimization Findings:**
- **Why naive ONNX FP32 was 2.4x slower (`2,987 ms` vs `1,236 ms`)**: Legal articles vary heavily in length (`~46` to `>1,500` chars), so padding an entire 10-document batch to the longest article wastes compute in ONNX graphs without PyTorch SDPA. Sorting candidates by length into micro-batches of 4 immediately cuts ONNX FP32 latency by **2.13x** (`2,987 ms -> 1,401 ms`) with `1.0000` logit parity.
- **ORT Graph Fusion + Dynamic INT8 (`112.7 MB`, `1.43x` speedup)**: Combining `onnxruntime.transformers.optimizer` (`SkipLayerNormalization` + `BiasGelu` fusion), Dynamic `QInt8`, and length-sorted micro-batching shrinks model disk footprint **4.0x** (`448.9 MB -> 112.7 MB`), speeds up CPU inference **1.43x** over PyTorch (`865.91 ms` avg, `P95 1,232.74 ms`), and maintains **`98.0%` Top-1 agreement** (`0.9552` Pearson score correlation) with zero accuracy degradation.

### 3.3 Deterministic Rule Engine, Grounding Verifier & Physical Redaction Verification

- **Rule Engine Regression Suite (`eval/run_rule_eval.py`, 20 edge cases)**:
  - **Case Exact Match**: `20 / 20` (**100.0%**)
  - **Per-Rule Verdict Accuracy**: `110 / 110` (**100.0%**)
- **SLM Numeric/Citation Grounding Guardrail (`src/checkmate/llm/verifier.py`)**:
  - During local testing with `OllamaAdvisor (exaone3.5:2.4b)`, the 2.4B model occasionally compressed dual risk metrics (`단독 55.0%, 선순위 합산 92.5%`) into a misleading sentence citing only `55.0%`. `verify_advice_grounding()` flags such metric omissions/distortions and ungrounded article citations automatically in `AnalysisResponse.grounding_warnings`.
- **Automated Unit & API Tests (`uv run pytest -v`)**: **18 / 18 passing**, including ONNX INT8 parity/fallback tests and real PyMuPDF physical redaction assertions verifying `extract_text()` contains **0 leaked PII strings** while keeping the leased property address readable.

---

## 4. Scope & Honest Limitations

- **Corpus Scope**: Retrieval indexes the 14 statutory PDFs (`건축법`, `공인중개사법`, `민법`, `부동산등기법`, `주택임대차보호법`, `고용보험법`, `근로기준법`, `근로자퇴직급여 보장법`, `기간제법`, `남녀고용평등법`, `산재법`, `외국인고용법`, `채용절차법`, `최저임금법`). Counseling casebooks and standard forms in `2nd-project` are not indexed in v2 to keep statute-article ground truth clean.
- **Structured Input vs. OCR**: v2 focuses on the retrieval, deterministic verification, privacy redaction, and API/UI pipeline assuming structured contract/registry fields or searchable PDFs (OCR is out of scope for scanned-image PDFs in this release).
- **Default Advisor Mode**: `TemplateGroundedAdvisor` runs 100% offline with zero LLM hallucination risk by formatting deterministic rule verdicts + retrieved statute excerpts; `OllamaAdvisor` (verified locally with `exaone3.5:2.4b`, plus side-by-side comparison toggle in Streamlit Tab 2) and `OpenAICompatibleAdvisor` are implemented as optional drop-in adapters.

---

## 5. Project Structure

```text
checkmate-v2/
├── data/raw/                   # 14 Korean statutes + 3 standard forms (from 2nd-project)
├── eval/
│   ├── dataset.jsonl           # 50 grounded legal retrieval queries
│   ├── rule_cases.jsonl        # 20 lease & labor regression cases
│   ├── run_retrieval_eval.py   # Warm 8-way ablation + query-type breakdown benchmark
│   ├── run_reranker_benchmark.py # PyTorch FP32 vs ONNX FP32 vs Dynamic INT8 benchmark
│   ├── run_rule_eval.py        # Rule engine verdict accuracy benchmark
│   └── results/                # Saved benchmark JSON & Markdown reports
├── src/checkmate/
│   ├── api/main.py             # FastAPI endpoints (/search, /analyze/lease, /analyze/labor, /redact/pdf)
│   ├── ingestion/              # PyMuPDF loader, LegalArticleChunker, NaiveChunker, index builder
│   ├── llm/                    # Template/Ollama/OpenAI advisors + numeric/citation grounding verifier
│   ├── pipeline/analyzer.py    # End-to-end Rules + Hybrid RAG + Advisor orchestrator
│   ├── privacy/                # Zero-logging PII detector & PyMuPDF physical redactor
│   ├── retrieval/              # Whitespace/Kiwi tokenizers, BM25, Dense E5, RRF Hybrid, Torch/ONNX Rerankers
│   ├── rules/                  # Parsers + LeaseRuleEngine + LaborRuleEngine
│   └── schemas/                # Pydantic v2 models & unified enums
├── tests/                      # pytest suite (parsers, chunker, rules, redaction, retrieval, API)
└── ui/app.py                   # 3-tab Streamlit demo (Search Explorer, Analyzer, PDF Redaction)
```

---

## 6. Quickstart

```powershell
# 1. Install dependencies (CPU PyTorch + NLP/RAG stack)
uv sync

# 2. Build local legal chunks, E5 dense embeddings, and optional INT8 ONNX reranker
uv run python -m checkmate.ingestion.build_index
uv run python -m checkmate.retrieval.onnx_reranker

# 3. Run unit/integration tests and benchmarks
uv run pytest -v
uv run python eval/run_rule_eval.py
uv run python eval/run_retrieval_eval.py
uv run python eval/run_reranker_benchmark.py

# 4. Start FastAPI backend or Streamlit demo UI
uv run uvicorn checkmate.api.main:app --reload --port 8000
uv run streamlit run ui/app.py
```

Or via Docker Compose:

```powershell
docker compose up --build
```
