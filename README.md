# Social Media Recommendation Engine

A clean, modular, three-stage **Social Media Recommendation Engine** evaluated end-to-end on real **KuaiRec (`small_matrix.csv`)** short-video engagement logs:

1. **Stage 1 — Two-Tower Candidate Generation (`Top-200` via ANN)**
   - Encodes users and items into a shared 64-dim L2-normalized embedding space using a PyTorch **Two-Tower** model trained with logQ-corrected in-batch sampled softmax and duplicate masking.
   - Retrieves the **Top-200** unseen items per user via `ItemANNIndex` (FAISS `IndexFlatIP` auto-detected with exact NumPy cosine fallback).
   - **No collaborative ALS / no separate collaborative channel** is used in the v2 pipeline.
2. **Stage 2 — LightGBM Engagement Ranker**
   - Trained strictly on temporal splits using real **exposed skips (`watch_ratio < 2.0`)** as negatives (`1:4` ratio, `750,000` training pairs, temporal validation early stopping).
   - Scores all 200 candidates in a single batched call using Two-Tower cosine similarity, clipped train-only item/user engagement priors, popularity, activity, and duration bucket.
3. **Stage 3 — MMR Diversity Re-Ranking (`Top-50 → Top-10`)**
   - Min-max normalizes Stage-2 LightGBM scores to `[0, 1]`.
   - Applies greedy Maximal Marginal Relevance (MMR) with `λ = 0.65`:
     $$\text{MMR}(i) = \lambda \cdot \text{norm\_score}(i) - (1 - \lambda) \max_{j \in S} \cos(\mathbf{v}_i, \mathbf{v}_j)$$
   - Measures **Pre-MMR vs. Post-MMR Intra-List Similarity (ILS)** and diversity lift.

---

## Architecture

```mermaid
flowchart LR
    U["User Request"] --> UT["User Tower\n(64-dim L2-norm)"]
    UT --> ANN["Stage 1: ItemANNIndex\n(Top-200, Seen Filtered)"]
    ANN --> L["Stage 2: LightGBM Ranker\n(Batched Scoring + Train-Only Priors)"]
    L --> N["Min-Max Normalize [0, 1]\n(Top-50 Pool)"]
    N --> MMR["Stage 3: MMR Re-Ranker\n(lambda = 0.65)"]
    MMR --> OUT["Final Top-10 Feed\n(with Pre/Post ILS)"]
```

```text
User Request
   │
   ▼
[Stage 1] Two-Tower User Encoder → ItemANNIndex (seen filtered) ──► Top-200 Candidates
   │
   ▼
[Stage 2] LightGBM Ranker (batched scoring on exposed-skip model) ──► Top-50 Ranked
   │
   ▼
[Stage 3] MMR Diversity Re-Ranker (min-max norm, λ = 0.65)        ──► Final Top-10 Feed
```

---

## Measured Results (`KuaiRec small_matrix.csv`)

All numbers below come directly from [eval/results/latest.json](eval/results/latest.json) (measured `2026-12-22`, Windows CPU, Python `3.10.20`, seed `42`, **zero fabricated numbers**). Full diagnostics live in [RESULTS.md](RESULTS.md).

- **Dataset:** `4,494,578` interactions (`1,411` users, `3,327` items, density `0.9574`)
- **Temporal Split (80/10/10):** `3,595,662` train / `449,458` val / `449,458` test (`2,909` indexed warm items, `405` cold items)
- **Positive Rate (`watch_ratio >= 2.0`):** `0.0460` train / `0.0547` test
- **Total Pipeline Wall-Clock:** `153.9 s` (Two-Tower `102.1 s`, LightGBM `11.8 s`)

| Metric | Two-Tower (Top-200) | LightGBM Ranker | LightGBM + MMR (`λ = 0.65`) | Popularity Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **`Recall@10` / `Hit@10`** | `0.3096` / `0.4946` | — | — | `0.3496` / `0.6104` |
| **`Recall@50` / `Hit@50`** | `0.5063` / `0.8018` | — | — | `0.5394` / `0.8312` |
| **`Recall@100` / `Hit@100`** | **`0.6501`** / `0.8930` | — | — | `0.6460` / `0.8940` |
| **`Recall@200` / `Hit@200`** | **`0.8186`** / `0.9558` | — | — | `0.8095` / `0.9598` |
| **Ranking `ROC-AUC`** (`21,785` test pairs) | — | **`0.8669`** | — | — |
| **Exposed-set `NDCG@10`** (`1,019` users) | `0.5117` | **`0.5688`** | — | `0.5437` |
| **Full-pool `NDCG@10`** (`Top-200` pool) | `0.2840` | `0.4258` | **`0.4367`** | `0.3391` |
| **Intra-List Similarity (ILS)** | — | `0.9310` (Pre-MMR) | **`0.9226` (-0.90%)** | — |
| **End-to-End Latency** (`1,019` reqs, `k=10`) | — | — | **`p50 = 8.77 ms`**, **`p95 = 16.25 ms`**, `p99 = 17.25 ms` | — |

### Key Takeaways
- **Top-200 Retrieval:** Seen-filtered Two-Tower ANN recovers **`81.86%`** of users' future strong engagements at `Recall@200` (`Hit@200 = 95.58%`), outperforming popularity at both `@100` and `@200`.
- **LightGBM Re-Ranking Lift:** Improves `NDCG@10` sharply over raw Two-Tower order — from `0.5117 → 0.5688` on exposed items and `0.2840 → 0.4258` on the full candidate pool, with **`ROC-AUC = 0.8669`**.
- **MMR Diversity Lift:** Reduces pairwise ILS (`0.9310 → 0.9226`, **-0.90%**) while **increasing** full-pool `NDCG@10` (`0.4258 → 0.4367`).

---

## Repository Structure

```text
Social-Media-Recommendation-Engine/
├── .github/workflows/ci.yml        # CI: pytest + legacy-reference check
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md                       # Architecture & measured results
├── RESULTS.md                      # Detailed small_matrix.csv run diagnostics
├── eval/
│   └── results/
│       ├── latest.json             # Latest measured metrics JSON
│       └── metrics_2026-12-22.json # Dated snapshot
├── recsys/
│   ├── __init__.py                 # OpenMP runtime safety guards
│   ├── config.py                   # Central config (Top-200 pool, LightGBM, MMR)
│   ├── artifacts.py                # Save/load pipeline artifacts
│   ├── data/
│   │   ├── loader.py               # Local KuaiRec CSV & PostgreSQL loader
│   │   ├── split.py                # Strict 80/10/10 temporal split + leakage guards
│   │   └── vocab.py                # Train-only IDs, categories, duration buckets
│   ├── retrieval/
│   │   ├── ann_index.py            # FAISS/NumPy cosine ANN with seen-item filter
│   │   ├── two_tower.py            # Two-Tower encoder (logQ + duplicate masking)
│   │   └── train.py                # Two-Tower trainer & embedding helpers
│   ├── ranking/
│   │   ├── features.py             # Train-only engagement priors & features
│   │   └── ranker.py               # LightGBM trainer & batched scorer
│   ├── reranking/
│   │   └── mmr.py                  # Min-max norm, greedy MMR, ILS, Coverage@10
│   ├── eval/
│   │   ├── metrics.py              # Recall@K, HitRate@K, DCG@K, NDCG@K
│   │   ├── popularity.py           # Train-only popularity baseline
│   │   └── run_eval.py             # Offline evaluation harness
│   ├── serving/
│   │   ├── service.py              # In-process RecommenderService
│   │   ├── app.py                  # FastAPI endpoints (/health, /recommend)
│   │   └── latency.py              # p50/p95/p99 latency benchmark
│   └── scripts/
│       └── run_pipeline.py         # End-to-end CLI entrypoint
└── tests/
    ├── fixtures.py
    ├── test_leakage.py
    ├── test_metrics.py
    ├── test_dual_channel_and_mmr.py
    └── test_serving.py
```

---

## Quickstart

### 1. Run Tests
```bash
pytest -v
```
Latest result: **`17 passed in 16.67s`** (Python `3.10.20`, `pytest-8.4.2`).

### 2. Start the FastAPI Server
```bash
uvicorn recsys.serving.app:app --port 8000
curl "http://127.0.0.1:8000/health"
curl "http://127.0.0.1:8000/recommend?user=14&k=10&use_mmr=true"
```
