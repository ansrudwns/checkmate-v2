# Cross-Encoder Reranker CPU Optimization Benchmark (Top-10 RRF Pool, 50 Queries)

| Backend | Recall@1 | Recall@3 | MRR@10 | NDCG@5 | Avg Latency (ms) | P95 Latency (ms) | Speedup | Size (MB) | Top-1 Agreement | Score Corr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_torch_fp32` | 0.8600 | 0.9400 | 0.9022 | 0.9027 | 1235.85 | 1431.88 | **1.00x** | - | 100.0% | 1.0000 |
| `2_onnx_fp32_full` | 0.8600 | 0.9400 | 0.9022 | 0.9027 | 2987.38 | 3960.86 | **0.41x** | 448.9 | 100.0% | 1.0000 |
| `3_onnx_fp32_sorted_bs4` | 0.8600 | 0.9400 | 0.9022 | 0.9027 | 1401.26 | 2225.79 | **0.88x** | 448.9 | 100.0% | 1.0000 |
| `4_onnx_int8_sorted_bs4` | 0.8800 | 0.9400 | 0.9129 | 0.9085 | 865.91 | 1232.74 | **1.43x** | 112.7 | 98.0% | 0.9552 |
