# Social Media Recommendation Engine

A clean, modular, three-stage **Social Media Recommendation Engine** combining:

1. **Stage 1 — Dual-Channel Candidate Generation (`200 + 200`)**
   - **Content-Based ANN Channel (Top-200):** Cosine/inner-product `ItemANNIndex` (FAISS `IndexFlatIP` auto-detected with exact NumPy fallback) over L2-normalized Two-Tower embeddings.
   - **Collaborative / Follow-to-Followers Channel (Top-200):** Implicit ALS latent factors (with truncated SVD fallback) fused with 1-hop (`followee`) and 2-hop (`follow-of-follow`) social graph scoring.
   - **Merge & Deduplicate:** Unions both pools, excludes already-seen items, tracks provenance (`content`, `collaborative`, `both`), and passes both channel scores downstream.
2. **Stage 2 — LightGBM Engagement Ranker**
   - Trained strictly on temporal splits using real exposed skips (`watch_ratio < 2.0`) as negatives.
   - Batched scoring (`score_batch`) over dual-channel scores, `in_both_channels`, clipped train-only engagement priors, category affinity, duration bucket, and 1-hop/2-hop follow flags.
   - Early stopping on temporal validation (`val` split).
3. **Stage 3 — MMR Diversity Re-Ranking**
   - Min-max normalizes Stage-2 LightGBM scores to `[0, 1]`.
   - Applies greedy Maximal Marginal Relevance (MMR) over the Top-50 ranked candidates to produce the final Top-K:
     $$\text{MMR}(i) = \lambda \cdot \text{norm\_score}(i) - (1 - \lambda) \max_{j \in S} \cos(\mathbf{v}_i, \mathbf{v}_j)$$
   - Logs **Pre-MMR vs. Post-MMR Intra-List Similarity (ILS)**, **ILS reduction %**, and **Category/Tag Coverage@10**.

---

## Architecture

```mermaid
flowchart LR
    U["Incoming User Request"] --> C1["Stage 1A: Content ANN\n(Top-200)"]
    U --> C2["Stage 1B: Collaborative (ALS)\n+ 1/2-Hop Follow Graph (Top-200)"]
    C1 --> M["Union, Deduplicate & Seen Filter\n(source: content | collaborative | both)"]
    C2 --> M
    M --> L["Stage 2: LightGBM Ranker\n(Batched Scoring + Train-Only Priors)"]
    L --> N["Min-Max Normalize Scores [0, 1]\n(Top-50 Pool)"]
    N --> MMR["Stage 3: MMR Diversity Re-Ranker\n(lambda = 0.65)"]
    MMR --> OUT["Final Top-K Feed\n(with ILS & Coverage Metrics)"]
```

```text
User Request
   │
   ├──► [Stage 1A] Content-Based ANN (ItemANNIndex)          ──► Top-200
   └──► [Stage 1B] Collaborative (ALS) + Follow Graph (1/2h) ──► Top-200
                                 │
                                 ▼
              [Merge, Deduplicate & Seen-Item Filter]
              source ∈ {content, collaborative, both}
                                 │
                                 ▼
              [Stage 2] LightGBM Ranker (batched scoring)
                                 │
                                 ▼
              [Stage 3] MMR Diversity Re-Ranker (Top-50 → Top-10)
              MMR(i) = λ·norm_score(i) - (1-λ)·max cos(v_i, v_j)
                                 │
                                 ▼
              Final Ranked Top-K + ILS / Coverage@10
```

---

## Repository Structure

```text
Social-Media-Recommendation-Engine/
├── .github/workflows/ci.yml        # CI: pytest + legacy-reference check (no downloads)
├── .gitignore                      # Ignore Python/Jupyter/env artifacts
├── pytest.ini                      # Pytest configuration
├── requirements.txt                # Python dependencies
├── README.md                       # Main architecture, benchmarks & usage (v2)
├── RESULTS.md                      # Detailed baseline + 3-stage/MMR comparison table
├── eval/
│   └── results/
│       └── latest.json             # Archived baseline metrics snapshot
├── social_media_v1/                # Archived v1 (PostgreSQL + pgvector + ALS + MMR notebook)
│   ├── README.md
│   ├── er_diagram.png
│   ├── queries.sql
│   ├── recommendation.ipynb
│   ├── schema.sql
│   └── table_database.sql
├── recsys/
│   ├── __init__.py                 # OpenMP runtime safety guards
│   ├── config.py                   # Central config (200+200 pools, LightGBM, MMR)
│   ├── artifacts.py                # Save/load pipeline artifacts
│   ├── data/
│   │   ├── loader.py               # Local-only loaders (KuaiRec CSVs / PostgreSQL)
│   │   ├── split.py                # Strict 80/10/10 temporal split + 3-pair leakage guards
│   │   └── vocab.py                # Train-only IDs, categories, and duration buckets
│   ├── retrieval/
│   │   ├── ann_index.py            # FAISS/NumPy cosine ANN with seen-item exclusion
│   │   ├── two_tower.py            # Two-Tower encoder (logQ + duplicate masking)
│   │   ├── train.py                # Two-Tower trainer & embedding helpers
│   │   ├── collab_social.py        # Implicit ALS + 1-hop/2-hop social graph channel
│   │   └── dual_channel.py         # 200 Content + 200 Collab/Social merge & dedupe
│   ├── ranking/
│   │   ├── features.py             # Dual-channel + clipped train priors + graph features
│   │   └── ranker.py               # LightGBM trainer (early stopping) + batched scorer
│   ├── reranking/
│   │   └── mmr.py                  # Min-max normalization, greedy MMR, ILS, Coverage@10
│   ├── eval/
│   │   ├── metrics.py              # Recall@K, HitRate@K, DCG@K, NDCG@K
│   │   ├── popularity.py           # Train-only popularity baseline
│   │   └── run_eval.py             # Full 3-stage offline evaluation harness
│   ├── serving/
│   │   ├── service.py              # In-process 3-stage RecommenderService
│   │   ├── app.py                  # FastAPI endpoints (/health, /recommend)
│   │   └── latency.py              # p50/p95/p99/mean latency benchmark
│   └── scripts/
│       └── run_pipeline.py         # End-to-end CLI entrypoint
└── tests/
    ├── fixtures.py                 # Small in-memory fixtures (pytest only)
    ├── test_leakage.py             # Temporal boundary & 3-pair overlap tests
    ├── test_metrics.py             # Unit tests for Recall@K, HitRate@K, NDCG@K
    ├── test_dual_channel_and_mmr.py# 200+200 merge, seen filtering, MMR ILS/coverage
    └── test_serving.py             # FastAPI /recommend, /health & pipeline integration
```

---

## Evaluation Results (Baseline + MMR Tracking)

Full details live in [RESULTS.md](RESULTS.md) and [eval/results/latest.json](eval/results/latest.json). Baseline metrics below come from the archived KuaiRec `big_matrix.csv` run (`2026-08-03`, seed `42`); **new 3-stage & MMR columns** are ready to populate once local data is loaded (zero fabricated numbers).

| Metric | Older Baseline (Two-Tower + LightGBM) | Popularity Baseline | New 3-Stage (200+200 + LightGBM) | New 3-Stage + MMR (`λ = 0.65`) |
| :--- | :---: | :---: | :---: | :---: |
| **Retrieval `Recall@10` / `Hit@10`** | `0.0051` / `0.0295` | `0.0001` / `0.0009` | Pending local run | Pending local run |
| **Retrieval `Recall@50` / `Hit@50`** | `0.0401` / `0.1496` | `0.0225` / `0.1208` | Pending local run | Pending local run |
| **Retrieval `Recall@100` / `Hit@100`** | `0.0879` / `0.2682` | `0.0367` / `0.1839` | Pending local run | Pending local run |
| **Retrieval `Recall@200`** | N/A | N/A | Pending local run | Pending local run |
| **Ranking `ROC-AUC`** (`252,740` pairs) | **`0.8281`** | — | Pending local run | Pending local run |
| **Exposed-set `NDCG@10`** (`5,351` users) | **`0.4511`** (Two-Tower only: `0.3548`) | `0.3053` | Pending local run | Pending local run |
| **Full-pool `NDCG@10`** (`blend_weight = 0.0`) | `0.0148` | `0.0005` | Pending local run | Pending local run |
| **Pre-MMR → Post-MMR ILS** | N/A | N/A | Pending local run | Pending local run |
| **Category Coverage@10 (MMR Lift)** | N/A | N/A | Pending local run | Pending local run |
| **Cold-start `Recall@100`** (`1,624` cold items) | `0.0004` (no-content: `0.0000`) | — | Pending local run | Pending local run |
| **Serving latency** (`k=10`, 500 reqs, NumPy) | `p50 = 1.13 ms`, `p95 = 1.32 ms`, `p99 = 1.52 ms` | — | Pending local run | Pending local run |

- **Local unit & integration verification (`pytest`):** **`17 passed in 20.35s`** (Python 3.10.20, `pytest-8.4.2`).

---

## Running Locally

### 1. Run Verification Tests (No Dataset Needed)
```bash
pytest -v
```

### 2. Run Full Pipeline on Local Data
Once local KuaiRec CSVs are placed under `data/KuaiRec/data/` (or PostgreSQL is running with the social media schema):

```bash
# Local KuaiRec CSVs
python -m recsys.scripts.run_pipeline --source kuairec

# Live PostgreSQL + pgvector database
export DATABASE_URL="postgresql://postgres:postgres@localhost:5432/social_media"
python -m recsys.scripts.run_pipeline --source postgres
```

Results are written to `eval/results/latest.json` and `eval/results/metrics_<date>.json` containing:
- Stage-1 `recall@10`, `recall@50`, `recall@200`, `hit_rate@K`, `popularity_recall@K`, and `candidate_source_counts`
- Stage-2 `roc_auc`, `lgbm_ndcg@10`, `exposed_lgbm_ndcg@10`, `exposed_popularity_ndcg@10`
- Stage-3 `pre_mmr_ils`, `post_mmr_ils`, `ils_reduction_pct`, `pre_mmr_category_coverage@10`, `post_mmr_category_coverage@10`
- Serving latency `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `latency_mean_ms`

### 3. Start the FastAPI Server
```bash
uvicorn recsys.serving.app:app --port 8000
curl "http://127.0.0.1:8000/health"
curl "http://127.0.0.1:8000/recommend?user=14&k=10&use_mmr=true"
```
