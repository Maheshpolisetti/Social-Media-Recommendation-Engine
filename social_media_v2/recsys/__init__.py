"""Social Media Recommendation Engine.

Set OpenMP duplicate-runtime guards before importing heavy numerical libraries
(torch, lightgbm, implicit, faiss, scipy).
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
