"""Robust loss functions rho(s) on the squared residual norm s = |r|^2.

``weight(s) = rho'(s)`` is the IRLS weight. Conventions match Ceres Solver.
"""
from __future__ import annotations

import numpy as np


class RobustLoss:
    def rho(self, s: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def weight(self, s: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class TrivialLoss(RobustLoss):
    def rho(self, s):
        return s

    def weight(self, s):
        return np.ones_like(s)


class HuberLoss(RobustLoss):
    def __init__(self, delta: float = 1.0):
        self.d2 = delta**2
        self.d = delta

    def rho(self, s):
        return np.where(s <= self.d2, s, 2 * self.d * np.sqrt(s) - self.d2)

    def weight(self, s):
        return np.where(s <= self.d2, 1.0, self.d / np.sqrt(np.maximum(s, 1e-300)))


class CauchyLoss(RobustLoss):
    def __init__(self, c: float = 1.0):
        self.c2 = c**2

    def rho(self, s):
        return self.c2 * np.log1p(s / self.c2)

    def weight(self, s):
        return 1.0 / (1.0 + s / self.c2)


class TukeyLoss(RobustLoss):
    """Tukey biweight; completely rejects residuals with |r| > c."""

    def __init__(self, c: float = 4.685):
        self.c2 = c**2

    def rho(self, s):
        inside = s <= self.c2
        val = np.full_like(s, self.c2 / 3.0, dtype=float)
        val[inside] = self.c2 / 3.0 * (1 - (1 - s[inside] / self.c2) ** 3)
        return val

    def weight(self, s):
        return np.where(s <= self.c2, (1 - s / self.c2) ** 2, 0.0)


LOSSES = {"none": TrivialLoss, "huber": HuberLoss, "cauchy": CauchyLoss, "tukey": TukeyLoss}
