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
    E --> F["Cross-Encoder Reranker (mmarco-mMiniLMv2 top-20)"]
    G["Contract + Registry Input"] --> H["Deterministic Rule Engine (Lease & Labor)"]
    H --> I["CheckMateAnalyzer (Rule Verdicts + Legal Citations)"]
    F --> I
    I --> J["Grounded Advisor (Template / Ollama / OpenAI)"]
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
| **Evaluation & Tests** | No automated test suite or retrieval benchmark | 6-way controlled retrieval ablation (`50` queries), deterministic regression suite (`20` cases / `110` checks), `pytest` suite (`13` tests) |

---

## 3. Quantitative Benchmarks (Observed on Local CPU)

- **Environment**: Windows 11, Python 3.11.9, AMD Ryzen AI 5 340 (6C/12T, 24GB RAM, CPU-only, no NVIDIA GPU).
- **Corpus**: All 14 real Korean statute PDFs bundled from `ansrudwns/2nd-project` (`5` lease statutes, `9` labor statutes).
  - `LegalArticleChunker` (main body, `부칙` excluded): **2,315** chunks
  - `NaiveChunker` baseline (`chunk_size=1000`, `overlap=150`): **732** chunks

### 3.1 Retrieval 6-Way Ablation (`eval/dataset.jsonl`, 50 Queries: 25 Lease + 25 Labor)

Reproduce via: `uv run python eval/run_retrieval_eval.py` (outputs saved in `eval/results/retrieval_benchmark.json`).

| System | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | NDCG@5 | Avg Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_naive_bm25_ws` (v1 baseline) | 0.4000 | 0.6000 | 0.6800 | 0.8200 | 0.5245 | 0.6074 | 1.77 | 2.82 |
| `2_legal_bm25_ws` | 0.4400 | 0.5800 | 0.6600 | 0.7200 | 0.5307 | 0.5567 | 4.31 | 6.58 |
| `3_legal_bm25_kiwi` | 0.7800 | 0.9000 | 0.9400 | **0.9800** | 0.8487 | 0.8691 | 6.30 | 8.26 |
| `4_legal_dense_e5` | 0.7600 | 0.8600 | 0.8800 | 0.9000 | 0.8129 | 0.8205 | 20.80 | 31.71 |
| `5_legal_hybrid_rrf` | 0.8200 | 0.9200 | 0.9400 | 0.9600 | 0.8742 | 0.8842 | 32.92 | 38.67 |
| `6_legal_hybrid_rerank` | **0.8600** | **0.9600** | **0.9600** | 0.9600 | **0.9067** | **0.9189** | 4761.78 | 3254.14 |

**Key Engineering Takeaways:**
1. **Article chunking without Korean morphology is insufficient**: Going from naive 1000-char chunks to isolated articles using whitespace tokenization barely changes `MRR@10` (`0.5245 -> 0.5307`) because Korean agglutinative particles (`보증금을`, `임차인이`) break exact lexical matching.
2. **Kiwi morphological + citation tokenization drives the largest sparse leap**: Adding `KiwiLegalTokenizer` boosts `Recall@1` from `0.4400` to `0.7800` (+34.0%p) and `MRR@10` to `0.8487` at `6.30 ms` average latency.
3. **Hybrid RRF beats both sparse and dense solo baselines**: Fusing Kiwi BM25 and `multilingual-e5-small` reaches `Recall@1 = 0.8200` and `MRR@10 = 0.8742` in `32.92 ms` (`P95 = 38.67 ms`).
4. **Latency vs. Precision Tradeoff with Cross-Encoder Reranking**: Adding `mmarco-mMiniLMv2-L12-H384-v1` over top-20 RRF candidates yields the highest accuracy (`Recall@1 = 0.8600`, `Recall@3 = 0.9600`, `MRR@10 = 0.9067`, `NDCG@5 = 0.9189`), at a warm `~3.25s` P95 CPU cost (`4.76s` average including lazy cold-load on the first query). Both `hybrid` (interactive `<40 ms`) and `hybrid_rerank` (high-precision batch) remain selectable per request.

### 3.2 Deterministic Rule Engine & Physical Redaction Verification

- **Rule Engine Regression Suite (`eval/run_rule_eval.py`, 20 edge cases)**:
  - **Case Exact Match**: `20 / 20` (**100.0%**)
  - **Per-Rule Verdict Accuracy**: `110 / 110` (**100.0%**)
- **Automated Unit & API Tests (`uv run pytest -v`)**: **13 / 13 passing**, including real PyMuPDF physical redaction assertions verifying `extract_text()` contains **0 leaked PII strings** while keeping the leased property address readable.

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
│   ├── run_retrieval_eval.py   # 6-way controlled ablation benchmark
│   ├── run_rule_eval.py        # Rule engine verdict accuracy benchmark
│   └── results/                # Saved benchmark JSON & Markdown reports
├── src/checkmate/
│   ├── api/main.py             # FastAPI endpoints (/search, /analyze/lease, /analyze/labor, /redact/pdf)
│   ├── ingestion/              # PyMuPDF loader, LegalArticleChunker, NaiveChunker, index builder
│   ├── llm/advisor.py          # Template / Ollama / OpenAI-compatible grounded advisors
│   ├── pipeline/analyzer.py    # End-to-end Rules + Hybrid RAG + Advisor orchestrator
│   ├── privacy/                # Zero-logging PII detector & PyMuPDF physical redactor
│   ├── retrieval/              # Whitespace/Kiwi tokenizers, BM25, Dense E5, RRF Hybrid, Reranker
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

# 2. Build local legal chunks and E5 dense embeddings
uv run python -m checkmate.ingestion.build_index

# 3. Run unit/integration tests and benchmarks
uv run pytest -v
uv run python eval/run_rule_eval.py
uv run python eval/run_retrieval_eval.py

# 4. Start FastAPI backend or Streamlit demo UI
uv run uvicorn checkmate.api.main:app --reload --port 8000
uv run streamlit run ui/app.py
```

Or via Docker Compose:

```powershell
docker compose up --build
```
