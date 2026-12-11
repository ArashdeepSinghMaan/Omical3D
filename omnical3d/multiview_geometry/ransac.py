"""Generic RANSAC with adaptive iteration count, plus F / E wrappers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .epipolar import eight_point, five_point, sampson_distance


@dataclass
class RansacResult:
    model: object
    inliers: np.ndarray
    iterations: int


def ransac(
    n: int,
    sample_size: int,
    fit: Callable[[np.ndarray], list],
    score: Callable[[object], np.ndarray],
    threshold: float,
    rng: np.random.Generator,
    max_iter: int = 2000,
    confidence: float = 0.999,
    refit: Callable[[np.ndarray], object] | None = None,
) -> RansacResult:
    """``fit`` returns a list of candidate models for a minimal sample; ``score`` returns per-point errors."""
    best_model, best_inl, best_cnt = None, np.zeros(n, bool), -1
    needed = max_iter
    it = 0
    while it < min(needed, max_iter):
        it += 1
        idx = rng.choice(n, sample_size, replace=False)
        for m in fit(idx):
            inl = score(m) < threshold
            c = int(inl.sum())
            if c > best_cnt:
                best_model, best_inl, best_cnt = m, inl, c
                w = c / n
                denom = np.log(max(1 - w**sample_size, 1e-12))
                needed = int(np.ceil(np.log(1 - confidence) / denom)) if denom < 0 else max_iter
    if refit is not None and best_cnt >= sample_size:
        best_model = refit(np.flatnonzero(best_inl))
        best_inl = score(best_model) < threshold
    return RansacResult(best_model, best_inl, it)


def ransac_fundamental(x1, x2, rng, threshold_px: float = 1.0, max_iter: int = 2000) -> RansacResult:
    th = threshold_px**2
    return ransac(
        len(x1), 8,
        fit=lambda i: [eight_point(x1[i], x2[i])],
        score=lambda F: sampson_distance(F, x1, x2),
        threshold=th, rng=rng, max_iter=max_iter,
        refit=lambda i: eight_point(x1[i], x2[i]),
    )


def ransac_essential(x1n, x2n, rng, threshold: float = 1e-3, max_iter: int = 500) -> RansacResult:
    """Threshold is a Sampson distance in normalised coordinates (roughly px / f)."""
    th = threshold**2
    return ransac(
        len(x1n), 5,
        fit=lambda i: five_point(x1n[i], x2n[i]),
        score=lambda E: sampson_distance(E, x1n, x2n),
        threshold=th, rng=rng, max_iter=max_iter,
    )
