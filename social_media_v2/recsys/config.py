"""Central configuration for the Social Media Recommendation Engine."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

# --- Reproducibility -------------------------------------------------------
SEED: int = 42

# --- Paths -----------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = REPO_ROOT / "data"
KUAIREC_DIR: Path = DATA_DIR / "KuaiRec" / "data"
PROCESSED_DIR: Path = DATA_DIR / "processed"
ARTIFACT_DIR: Path = REPO_ROOT / "artifacts"
RESULTS_DIR: Path = REPO_ROOT / "eval" / "results"

# --- Engagement label ------------------------------------------------------
WATCH_RATIO_POSITIVE_THRESHOLD: float = 2.0
WATCH_RATIO_CLIP_MAX: float = 10.0

# --- Temporal split fractions (by global interaction time) -----------------
TRAIN_FRACTION: float = 0.80
VAL_FRACTION: float = 0.10
# test fraction is the remainder (0.10)

# --- Item filtering --------------------------------------------------------
MAX_TRAIN_POSITIVES: int = 1_500_000
MIN_ITEM_INTERACTIONS: int = 20

# --- Embedding / Two-Tower dimensions --------------------------------------
EMBEDDING_DIM: int = 64
HIDDEN_DIM: int = 128
DURATION_BUCKETS: int = 16
UNKNOWN_ID: int = 0

# --- Two-Tower training ----------------------------------------------------
BATCH_SIZE: int = 1024
EPOCHS: int = 8
LEARNING_RATE: float = 3e-3
WEIGHT_DECAY: float = 1e-6
IN_BATCH_TEMPERATURE: float = 0.05

# --- Stage 1: Dual-channel retrieval ---------------------------------------
CONTENT_POOL_SIZE: int = 200
COLLAB_POOL_SIZE: int = 200
ALS_FACTORS: int = 32
ALS_REGULARIZATION: float = 0.05
ALS_ITERATIONS: int = 15
SOCIAL_1HOP_WEIGHT: float = 1.0
SOCIAL_2HOP_WEIGHT: float = 0.45

# --- Stage 2: LightGBM ranking ---------------------------------------------
RANKER_NEGATIVES_PER_POSITIVE: int = 4
MAX_RANKER_POSITIVES: int = 300_000
LGBM_PARAMS: dict = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
    "seed": SEED,
    "num_threads": 1,
}
LGBM_NUM_BOOST_ROUND: int = 300
LGBM_EARLY_STOPPING_ROUNDS: int = 30

# --- Stage 3: MMR diversity re-ranking -------------------------------------
MMR_CANDIDATE_POOL: int = 50
MMR_LAMBDA: float = 0.65

# --- Evaluation / Serving --------------------------------------------------
TOP_K_VALUES: tuple[int, ...] = (10, 50, 200)
MAX_EVAL_USERS: int = 6000
DEFAULT_RECOMMEND_K: int = 10


@dataclass(frozen=True)
class Paths:
    """Immutable snapshot of the directory layout used by a pipeline run."""

    processed: Path = PROCESSED_DIR
    artifacts: Path = ARTIFACT_DIR
    results: Path = RESULTS_DIR

    def ensure(self) -> "Paths":
        for p in (self.processed, self.artifacts, self.results):
            p.mkdir(parents=True, exist_ok=True)
        return self


def set_seeds(seed: int = SEED) -> None:
    """Seed python, numpy, and torch (when installed) for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
