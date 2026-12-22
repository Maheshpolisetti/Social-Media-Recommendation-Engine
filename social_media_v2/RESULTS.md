# Evaluation Results — Social Media Recommendation Engine

This document tracks the **archived baseline results** from `eval/results/latest.json` (KuaiRec `big_matrix.csv`, `2026-08-03`, Apple Silicon CPU, seed `42`) alongside columns reserved for the new **3-Stage Architecture** (`Dual-Channel 200 Content ANN + 200 Collab/Social → LightGBM → MMR`).

> **Note:** New 3-stage and MMR columns are marked `Pending local run` until local KuaiRec CSVs are placed under `data/KuaiRec/data/` (or PostgreSQL is running) and `python -m recsys.scripts.run_pipeline` is executed. No unmeasured numbers are estimated or fabricated.

---

## Summary Comparison Table (Baseline vs. 3-Stage + MMR)

| Metric | Older Baseline (Two-Tower + LightGBM) | Popularity Baseline | New 3-Stage (200+200 + LightGBM) | New 3-Stage + MMR (`λ = 0.65`) |
| :--- | :---: | :---: | :---: | :---: |
| **Retrieval `Recall@10` / `Hit@10`** | `0.0051` / `0.0295` | `0.0001` / `0.0009` | Pending local run | Pending local run |
| **Retrieval `Recall@50` / `Hit@50`** | `0.0401` / `0.1496` | `0.0225` / `0.1208` | Pending local run | Pending local run |
| **Retrieval `Recall@100` / `Hit@100`** | `0.0879` / `0.2682` | `0.0367` / `0.1839` | Pending local run | Pending local run |
| **Retrieval `Recall@200`** | N/A | N/A | Pending local run | Pending local run |
| **Ranking `ROC-AUC`** (`252,740` pairs) | **`0.8281`** | — | Pending local run | Pending local run |
| **Exposed-set `NDCG@10`** (`5,351` users) | **`0.4511`** (Two-Tower only: `0.3548`) | `0.3053` | Pending local run | Pending local run |
| **Full-pool `NDCG@10`** (`blend_weight = 0.0`) | `0.0148` | `0.0005` | Pending local run | Pending local run |
| **Intra-List Similarity (Pre-MMR → Post-MMR ILS)** | N/A | N/A | Pending local run | Pending local run |
| **Category Coverage@10 (MMR Diversity Lift)** | N/A | N/A | Pending local run | Pending local run |
| **Cold-start `Recall@100`** (`1,624` cold items) | `0.0004` (no-content: `0.0000`) | — | Pending local run | Pending local run |
| **Serving latency** (`k=10`, 500 reqs, NumPy) | `p50 = 1.13 ms`, `p95 = 1.32 ms`, `p99 = 1.52 ms` | — | Pending local run | Pending local run |

---

## Dataset & Split Metadata (Baseline `eval/results/latest.json`)

| Field | Value |
| :--- | :--- |
| **Dataset** | KuaiRec `big_matrix.csv` |
| **Total interactions** | `12,530,806` |
| **Users / Items** | `7,176` / `10,728` |
| **Matrix density** | `0.1628` |
| **Temporal split (80/10/10)** | `10,024,645` train / `1,253,081` val / `1,253,080` test |
| **Positive rate (`watch_ratio >= 2.0`)** | `0.0747` train / `0.0758` test |
| **Indexed warm items** | `7,536` |
| **Total pipeline runtime** | `234.5 s` (Two-Tower `57.1 s`, LightGBM `96.9 s`) |
| **Baseline `blend_weight`** | `0.0` (val-selected) |
| **Two-Tower epoch losses (8 epochs)** | `6.9521 → 6.6334 → 6.5650 → 6.5198 → 6.4834 → 6.4534 → 6.4264 → 6.4021` |

---

## How to Refresh These Numbers

Place `big_matrix.csv` (and optionally `item_categories.csv`, `social_network.csv`) under `data/KuaiRec/data/` or start PostgreSQL, then run:

```bash
python -m recsys.scripts.run_pipeline --source kuairec
# or:
python -m recsys.scripts.run_pipeline --source postgres
```
