# Social Media Recommendation Engine

A modular, three-stage **Social Media Recommendation Engine** evaluated end-to-end on real **KuaiRec (`small_matrix.csv`)** short-video engagement logs (`4.49M` interactions, strict temporal split, zero leakage).

---

## Pipeline Overview

```mermaid
flowchart LR
    U["User Request"] --> UT["User Tower<br/>(64-dim L2-norm)"]
    UT --> ANN["Stage 1: ItemANNIndex<br/>(Top-200, Seen Filtered)"]
    ANN --> L["Stage 2: LightGBM Ranker<br/>(Batched Scoring + Train-Only Priors)"]
    L --> N["Min-Max Normalize [0, 1]<br/>(Top-50 Pool)"]
    N --> MMR["Stage 3: MMR Re-Ranker<br/>(lambda = 0.65)"]
    MMR --> OUT["Final Top-10 Feed<br/>(Pre/Post ILS Tracked)"]
```

### Stage-by-Stage Breakdown

1. **Stage 1 — Two-Tower Candidate Generation (`Top-200` via ANN)**
   - PyTorch **Two-Tower** encoder maps users and items into a shared 64-dim L2-normalized embedding space using logQ-corrected in-batch sampled softmax with duplicate masking.
   - Retrieves the **Top-200** unseen items per user via `ItemANNIndex` (FAISS `IndexFlatIP` when installed, exact NumPy cosine fallback).
   - **Candidate pool source:** Two-Tower only (no collaborative ALS channel).

2. **Stage 2 — LightGBM Engagement Ranker**
   - Trained strictly on the temporal `train` split using real **exposed skips (`watch_ratio < 2.0`)** as negatives (`1:4` ratio, `750,000` training pairs, early stopping on temporal `val`).
   - Scores all 200 candidates in one batched call (`booster.predict`) using Two-Tower cosine similarity, clipped train-only item/user watch priors, log popularity, user activity, and duration bucket.

3. **Stage 3 — MMR Diversity Re-Ranking (`Top-50 → Top-10`)**
   - Min-max normalizes Stage-2 LightGBM relevance scores to `[0, 1]` over the Top-50 ranked candidates, then applies greedy Maximal Marginal Relevance (`λ = 0.65`):

$$
\text{MMR}(i) = \lambda \cdot \text{Score}_{\text{norm}}(i) - (1 - \lambda) \max_{j \in S} \cos(v_i, v_j)
$$

   - Tracks **Pre-MMR vs. Post-MMR Intra-List Similarity (ILS)** and post-MMR ranking quality.

---

## Measured Results (`KuaiRec small_matrix.csv`)

All numbers come directly from [eval/results/latest.json](eval/results/latest.json) (measured `2026-12-22`, Windows CPU, Python `3.10.20`, seed `42`). Full diagnostics are in [RESULTS.md](RESULTS.md).

### Dataset & Split Summary

| Property | Value |
| :--- | :--- |
| **Dataset** | KuaiRec `small_matrix.csv` |
| **Total interactions** | `4,494,578` (`1,411` users, `3,327` items, density `0.9574`) |
| **Temporal split (80/10/10)** | `3,595,662` train / `449,458` val / `449,458` test |
| **Warm indexed items / Cold test items** | `2,909` / `405` |
| **Positive rate (`watch_ratio >= 2.0`)** | `0.0460` train / `0.0547` test |
| **Pipeline runtime (CPU)** | `153.9 s` total (Two-Tower `102.1 s`, LightGBM `11.8 s`) |

### Stage 1 — Candidate Generation (`Top-200`, Seen Items Filtered)

| Cutoff `K` | Two-Tower `Recall@K` | Popularity `Recall@K` | Two-Tower `Hit@K` | Popularity `Hit@K` |
| :---: | :---: | :---: | :---: | :---: |
| **`10`** | `0.3096` | `0.3496` | `0.4946` | `0.6104` |
| **`50`** | `0.5063` | `0.5394` | `0.8018` | `0.8312` |
| **`100`** | **`0.6501`** | `0.6460` | `0.8930` | `0.8940` |
| **`200`** | **`0.8186`** | `0.8095` | `0.9558` | `0.9598` |

### Stage 2 — LightGBM Engagement Ranker (`750,000` Train Pairs, `best_iter = 16`)

| Metric | LightGBM Ranker | Two-Tower Only | Popularity Baseline |
| :--- | :---: | :---: | :---: |
| **Validation `ROC-AUC`** | **`0.7705`** | — | — |
| **Test `ROC-AUC`** (`21,785` exposed pairs) | **`0.8669`** | — | — |
| **Exposed-set `NDCG@10`** (`1,019` users) | **`0.5688`** | `0.5117` | `0.5437` |
| **Full-pool `NDCG@10`** (`Top-200` pool) | **`0.4258`** | `0.2840` | `0.3391` |

### Stage 3 — MMR Diversity Re-Ranking & Serving Latency (`λ = 0.65`, `Top-50 → Top-10`)

| Metric | Pre-MMR (LightGBM) | Post-MMR (`λ = 0.65`) | Change |
| :--- | :---: | :---: | :---: |
| **Full-pool `NDCG@10`** | `0.4258` | **`0.4367`** | **`+2.56%`** |
| **Intra-List Similarity (ILS)** | `0.9310` | **`0.9226`** | **`-0.90%` redundancy** |
| **Serving Latency (`1,019` reqs, `k = 10`)** | — | `p50 = 8.77 ms` / `p95 = 16.25 ms` / `p99 = 17.25 ms` | `mean = 10.46 ms` |

---

## Repository Structure

```text
Social-Media-Recommendation-Engine/
├── .github/workflows/ci.yml        # CI: pytest + legacy-reference check
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md                       # Pipeline, results & usage
├── RESULTS.md                      # Detailed small_matrix.csv diagnostics
├── eval/
│   └── results/
│       ├── latest.json             # Latest measured metrics JSON
│       └── metrics_2026-12-22.json # Dated snapshot
├── recsys/
│   ├── __init__.py                 # OpenMP runtime safety guards
│   ├── config.py                   # Central config (Top-200, LightGBM, MMR)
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

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Verification Tests
```bash
pytest -v
```
Latest result: **`17 passed in 16.82s`** (Python `3.10.20`, `pytest-8.4.2`).

### 3. Run Pipeline on Local Data
Place `small_matrix.csv` (or `big_matrix.csv`) under `data/KuaiRec/data/` (or at the repo root) and run:
```bash
python -m recsys.scripts.run_pipeline --source kuairec
```

### 4. Start the FastAPI Server
```bash
uvicorn recsys.serving.app:app --port 8000
curl "http://127.0.0.1:8000/health"
curl "http://127.0.0.1:8000/recommend?user=14&k=10&use_mmr=true"
```
