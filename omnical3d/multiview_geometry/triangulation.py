"""Linear (DLT) and nonlinear multi-view triangulation."""
from __future__ import annotations

import numpy as np


def triangulate_linear(P1: np.ndarray, P2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Vectorised two-view DLT triangulation. x1/x2 are (N,2) in the coordinates P1/P2 expect."""
    return triangulate_multiview([P1, P2], [x1, x2])


def triangulate_multiview(Ps: list[np.ndarray], xs: list[np.ndarray]) -> np.ndarray:
    n = len(xs[0])
    A = np.zeros((n, 2 * len(Ps), 4))
    for k, (P, x) in enumerate(zip(Ps, xs)):
        A[:, 2 * k] = x[:, 0:1] * P[2] - P[0]
        A[:, 2 * k + 1] = x[:, 1:2] * P[2] - P[1]
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[:, -1, :]
    return Xh[:, :3] / Xh[:, 3:4]


def refine_points(Ps: list[np.ndarray], xs: list[np.ndarray], X0: np.ndarray, iters: int = 10) -> np.ndarray:
    """Per-point Gauss-Newton minimising reprojection error across all views (analytic Jacobian)."""
    X = X0.copy()
    for _ in range(iters):
        JtJ = np.zeros((len(X), 3, 3))
        Jtr = np.zeros((len(X), 3))
        for P, x in zip(Ps, xs):
            Xh = np.hstack([X, np.ones((len(X), 1))])
            p = Xh @ P.T
            w = p[:, 2:3]
            uv = p[:, :2] / w
            r = uv - x
            # d(uv)/dX = (P[:2,:3] - uv * P[2,:3]) / w
            J = (P[None, :2, :3] - uv[:, :, None] * P[None, 2:3, :3]) / w[:, :, None]
            JtJ += np.einsum("nij,nik->njk", J, J)
            Jtr += np.einsum("nij,ni->nj", J, r)
        dX = -np.linalg.solve(JtJ + 1e-12 * np.eye(3), Jtr[..., None])[..., 0]
        X += dX
        if np.max(np.abs(dX)) < 1e-12:
            break
    return X
