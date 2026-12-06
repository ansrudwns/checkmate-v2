# Deterministic Rule Engine Benchmark (20 Cases)

- **Case Exact Match**: 20/20 (100.0%)
- **Per-Rule Verdict Accuracy**: 110/110 (100.0%)

| Case ID | Domain | Description | Exact Match |
| :--- | :---: | :--- | :---: |
| `RL01` | lease | All lease rules pass cleanly | PASS |
| `RL02` | lease | v1 Korean price parsing bug regression (2억 500만원 vs 2.05억 + prior mortgage) | PASS |
| `RL03` | lease | Ho unit mismatch between contract and registry | PASS |
| `RL04` | lease | Owner mismatch + trust/seizure encumbrance | PASS |
| `RL05` | lease | Co-owned property requires majority consent warning | PASS |
| `RL06` | lease | Registry issued 8 days ago (WARN) + 74% combined jeonse ratio (WARN) | PASS |
| `RL07` | lease | Stale registry > 30 days + illegal moving-in restriction special term | PASS |
| `RL08` | lease | Deposit below 40% suspicious warning without monthly rent | PASS |
| `RL09` | lease | No market price provided -> JEONSE_RATIO UNKNOWN | PASS |
| `RL10` | lease | Auction entry detected on registry + medium-risk restoration clause | PASS |
| `RW01` | labor | Fully compliant standard 40h labor contract (2026 min wage) | PASS |
| `RW02` | labor | Monthly salary below 2026 statutory minimum (2,156,880 KRW) | PASS |
| `RW03` | labor | Illegal probation deduction on <1 year fixed-term contract | PASS |
| `RW04` | labor | Excessive work hours (1일 10시간, 주 6일 = 60h > 52h limit) | PASS |
| `RW05` | labor | 48h/week triggers WARN for overtime allowance check | PASS |
| `RW06` | labor | Uncapped work hours phrase + missing start_date | PASS |
| `RW07` | labor | Fixed-term over 2 years WARN + legal probation 3m 90% on high salary | PASS |
| `RW08` | labor | Penalty clause & severance waiver special terms | PASS |
| `RW09` | labor | Hourly part-time worker below 2026 minimum hourly wage | PASS |
| `RW10` | labor | 4대보험 미가입 강요 + 4개월 수습 85% 불법 감액 | PASS |
