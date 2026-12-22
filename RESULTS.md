# Evaluation Results — Social Media Recommendation Engine

All numbers below are measured live from **`KuaiRec (small_matrix.csv)`** and saved in [eval/results/latest.json](eval/results/latest.json) and [eval/results/metrics_2026-12-22.json](eval/results/metrics_2026-12-22.json).

- **Run date:** `2026-12-22`
- **Architecture:** `Two-Tower ANN (Top-200, seen filtered) → LightGBM Ranker → MMR Diversity Re-Ranker (λ = 0.65)`
- **Environment:** Windows CPU (`Python 3.10.20`, `seed = 42`, `ann_backend = numpy`)
- **Total wall-clock:** `153.9 s` (Two-Tower `102.1 s`, LightGBM `11.8 s`)

---

## Results Summary Table

| Metric | Two-Tower (Top-200) | LightGBM Ranker | LightGBM + MMR (`λ = 0.65`) | Popularity Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **`Recall@10` / `Hit@10`** | `0.3096` / `0.4946` | — | — | `0.3496` / `0.6104` |
| **`Recall@50` / `Hit@50`** | `0.5063` / `0.8018` | — | — | `0.5394` / `0.8312` |
| **`Recall@100` / `Hit@100`** | **`0.6501`** / `0.8930` | — | — | `0.6460` / `0.8940` |
| **`Recall@200` / `Hit@200`** | **`0.8186`** / `0.9558` | — | — | `0.8095` / `0.9598` |
| **Ranking `ROC-AUC`** (`21,785` test pairs) | — | **`0.8669`** | — | — |
| **Exposed-set `NDCG@10`** (`1,019` users) | `0.5117` | **`0.5688`** | — | `0.5437` |
| **Full-pool `NDCG@10`** (`Top-200` pool) | `0.2840` | `0.4258` | **`0.4367`** | `0.3391` |
| **Intra-List Similarity (Pre-MMR → Post-MMR ILS)** | — | `0.9310` | **`0.9226` (-0.90%)** | — |
| **Latency** (`1,019` reqs, `k=10`) | — | — | **`p50 = 8.77 ms`**, **`p95 = 16.25 ms`**, `p99 = 17.25 ms`, `mean = 10.46 ms` | — |

---

## Dataset, Split & Training Diagnostics

| Field | Value |
| :--- | :--- |
| **Dataset** | KuaiRec `small_matrix.csv` |
| **Total interactions** | `4,494,578` |
| **Users / Items** | `1,411` / `3,327` |
| **Matrix density** | `0.957435` |
| **Temporal split (80/10/10)** | `3,595,662` train / `449,458` val / `449,458` test |
| **Split boundary timestamps** | train end `1597388593.391`, test start `1597977254.036` |
| **Positive rate (`watch_ratio >= 2.0`)** | `0.0460` train / `0.0547` test |
| **Warm indexed items** | `2,909` (`405` cold test items) |
| **Two-Tower training positives** | `165,450` (`8` epochs, `batch_size = 1024`) |
| **Two-Tower epoch losses** | `6.9724 → 6.8328 → 6.7955 → 6.7745 → 6.7557 → 6.7378 → 6.7179 → 6.6963` |
| **LightGBM validation AUC** | `0.7705` (`750,000` train pairs, `best_iter = 16`) |
| **Evaluated warm users** | `1,019` |
