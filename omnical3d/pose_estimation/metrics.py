"""6D pose metrics (Hinterstoisser et al. ADD / ADD-S)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.se3 import transform_points


def add_metric(T_est: np.ndarray, T_gt: np.ndarray, model: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(transform_points(T_est, model) - transform_points(T_gt, model), axis=1)))


def adds_metric(T_est: np.ndarray, T_gt: np.ndarray, model: np.ndarray) -> float:
    """Symmetric variant: closest-point distance, appropriate for symmetric objects."""
    a = transform_points(T_est, model)
    b = transform_points(T_gt, model)
    d, _ = cKDTree(a).query(b)
    return float(np.mean(d))


def model_diameter(model: np.ndarray) -> float:
    from scipy.spatial.distance import pdist

    sub = model if len(model) < 2000 else model[:: len(model) // 2000]
    return float(pdist(sub).max())
