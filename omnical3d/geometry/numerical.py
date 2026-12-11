"""Numerical helpers shared by all estimators."""
from __future__ import annotations

from typing import Callable

import numpy as np


def hartley_normalize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic normalisation: centroid at origin, mean distance sqrt(2) (2D) or sqrt(3) (3D).

    Returns the normalised points and the similarity transform T with x_n = T x.
    """
    x = np.asarray(x, dtype=float)
    d = x.shape[1]
    c = x.mean(axis=0)
    mean_dist = np.mean(np.linalg.norm(x - c, axis=1))
    s = np.sqrt(d) / max(mean_dist, 1e-12)
    T = np.eye(d + 1)
    T[:d, :d] *= s
    T[:d, d] = -s * c
    xn = (x - c) * s
    return xn, T


def nullspace_vector(A: np.ndarray) -> np.ndarray:
    """Unit vector minimising |A x| (right singular vector of the smallest singular value)."""
    _, _, Vt = np.linalg.svd(A)
    return Vt[-1]


def numerical_jacobian(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of a vector function."""
    x = np.asarray(x, dtype=float)
    f0 = np.asarray(f(x))
    J = np.zeros((f0.size, x.size))
    for i in range(x.size):
        dx = np.zeros_like(x)
        dx[i] = eps
        J[:, i] = (np.asarray(f(x + dx)).ravel() - np.asarray(f(x - dx)).ravel()) / (2 * eps)
    return J


def solve_linear_least_squares(A: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """(Weighted) linear least squares via QR-backed lstsq."""
    if w is not None:
        sw = np.sqrt(np.asarray(w, dtype=float))
        A = A * sw[:, None]
        b = b * sw
    return np.linalg.lstsq(A, b, rcond=None)[0]


def condition_number(A: np.ndarray) -> float:
    s = np.linalg.svd(A, compute_uv=False)
    return float(s[0] / max(s[-1], 1e-300))
