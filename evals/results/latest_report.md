# Phase 5 Evaluation Report

- **Primary LLM:** `openai/gpt-oss-120b` (Fallback: `gemini-3.5-flash-lite`)
- **Embeddings:** `gemini-embedding-001` (768-dim, ChromaDB cosine)
- **Total Cases:** `16` (13 answerable, 3 out-of-scope)

## Aggregate Metrics
| Metric | Measured Value |
| :--- | :--- |
| Retrieval Hit@5 | 100.0% |
| Retrieval Recall@5 | 96.2% |
| Citation Verification Rate | 93.8% |
| Answer Correctness Pass Rate | 93.8% (avg 4.88/5) |
| Latency (p50 / p95) | 6.64s / 17.5s |
| Avg Tool Steps | 2.81 |

## Per-Case Breakdown
| ID | Repo | Category | Recall@5 | Verified | Judge | Steps | Latency |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| its_01 | pallets/itsdangerous | architecture | 1.00 | PASS | 5/5 (PASS) | 4 | 17.5s |
| its_02 | pallets/itsdangerous | symbol_impact | 1.00 | PASS | 5/5 (PASS) | 2 | 6.86s |
| its_03 | pallets/itsdangerous | module_detail | 1.00 | PASS | 5/5 (PASS) | 2 | 6.03s |
| its_04 | pallets/itsdangerous | out_of_scope | N/A | PASS | 5/5 (PASS) | 2 | 5.49s |
| mk_01 | pallets/markupsafe | module_detail | 1.00 | PASS | 5/5 (PASS) | 4 | 8.84s |
| mk_02 | pallets/markupsafe | symbol_impact | 1.00 | PASS | 5/5 (PASS) | 2 | 3.09s |
| mk_03 | pallets/markupsafe | module_detail | 1.00 | PASS | 5/5 (PASS) | 3 | 5.18s |
| mk_04 | pallets/markupsafe | out_of_scope | N/A | FAIL | 5/5 (PASS) | 3 | 11.95s |
| asy_01 | tiangolo/asyncer | symbol_impact | 1.00 | PASS | 5/5 (PASS) | 4 | 9.72s |
| asy_02 | tiangolo/asyncer | architecture | 1.00 | PASS | 5/5 (PASS) | 4 | 16.64s |
| asy_03 | tiangolo/asyncer | module_detail | 1.00 | PASS | 5/5 (PASS) | 2 | 4.63s |
| asy_04 | tiangolo/asyncer | out_of_scope | N/A | PASS | 5/5 (PASS) | 3 | 7.05s |
| coa_01 | sahilgoury7/codebase-onboarding-agent- | architecture | 1.00 | PASS | 3/5 (FAIL) | 2 | 4.47s |
| coa_02 | sahilgoury7/codebase-onboarding-agent- | architecture | 1.00 | PASS | 5/5 (PASS) | 3 | 5.79s |
| coa_03 | sahilgoury7/codebase-onboarding-agent- | symbol_impact | 0.50 | PASS | 5/5 (PASS) | 3 | 6.64s |
| coa_04 | sahilgoury7/codebase-onboarding-agent- | module_detail | 1.00 | PASS | 5/5 (PASS) | 2 | 7.47s |
