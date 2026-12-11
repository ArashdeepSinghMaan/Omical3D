"""Perspective-n-Point: DLT, EPnP, Gauss-Newton refinement and RANSAC.

All solvers take 3D object points ``X`` (N,3) and pixel observations ``uv``
(N,2) and return (R, t) such that uv ~ K (R X + t).
"""
from __future__ import annotations

import numpy as np

from ..geometry.numerical import hartley_normalize, nullspace_vector
from ..geometry.projection import pixels_to_normalized, project
from ..geometry.so3 import exp_so3, project_to_so3, skew_batch
from ..pointcloud.registration import kabsch


def pnp_dlt(X: np.ndarray, uv: np.ndarray, K: np.ndarray, dist=None):
    """Linear 12-parameter DLT on normalised image coordinates (N >= 6, non-planar)."""
    x = pixels_to_normalized(uv, K, dist)
    Xn, TX = hartley_normalize(X)
    n = len(X)
    A = np.zeros((2 * n, 12))
    Xh = np.hstack([Xn, np.ones((n, 1))])
    A[0::2, 0:4] = Xh
    A[0::2, 8:12] = -x[:, :1] * Xh
    A[1::2, 4:8] = Xh
    A[1::2, 8:12] = -x[:, 1:2] * Xh
    P = nullspace_vector(A).reshape(3, 4) @ TX
    M = P[:, :3]
    scale = np.cbrt(np.linalg.det(M))
    P = P / scale
    R = project_to_so3(P[:, :3])
    t = P[:, 3]
    if np.mean((X @ R.T + t)[:, 2]) < 0:
        R, t = project_to_so3(-P[:, :3]), -t
    return R, t


# ----------------------------------------------------------------------------
# EPnP (Lepetit, Moreno-Noguer, Fua, IJCV 2009)
# ----------------------------------------------------------------------------

_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def _control_points(X):
    c0 = X.mean(axis=0)
    A = X - c0
    w, V = np.linalg.eigh(A.T @ A / len(X))
    w = np.maximum(w, 1e-12)
    return np.vstack([c0, c0 + np.sqrt(w)[None, :] * V.T])  # 4x3; rows 1..3 along principal axes


def _barycentric(X, C):
    Cm = np.vstack([C.T, np.ones(4)])
    Xh = np.vstack([X.T, np.ones(len(X))])
    return np.linalg.solve(Cm, Xh).T  # (N,4)


def _L6x10(V):
    """V: 4 null vectors (each 12) -> 6x10 matrix of beta-product coefficients."""
    dv = np.zeros((4, 6, 3))
    for k in range(4):
        v = V[k].reshape(4, 3)
        for p, (a, b) in enumerate(_PAIRS):
            dv[k, p] = v[a] - v[b]
    L = np.zeros((6, 10))
    for p in range(6):
        d = dv[:, p]
        L[p] = [
            d[0] @ d[0], 2 * d[0] @ d[1], d[1] @ d[1], 2 * d[0] @ d[2], 2 * d[1] @ d[2],
            d[2] @ d[2], 2 * d[0] @ d[3], 2 * d[1] @ d[3], 2 * d[2] @ d[3], d[3] @ d[3],
        ]
    return L


def _rho(C):
    return np.array([np.sum((C[a] - C[b]) ** 2) for a, b in _PAIRS])


def _gauss_newton_betas(L, rho, betas, iters=5):
    for _ in range(iters):
        b = betas
        bb = np.array([b[0]*b[0], b[0]*b[1], b[1]*b[1], b[0]*b[2], b[1]*b[2], b[2]*b[2], b[0]*b[3], b[1]*b[3], b[2]*b[3], b[3]*b[3]])
        r = rho - L @ bb
        J = np.zeros((6, 4))
        J[:, 0] = 2*L[:, 0]*b[0] + L[:, 1]*b[1] + L[:, 3]*b[2] + L[:, 6]*b[3]
        J[:, 1] = L[:, 1]*b[0] + 2*L[:, 2]*b[1] + L[:, 4]*b[2] + L[:, 7]*b[3]
        J[:, 2] = L[:, 3]*b[0] + L[:, 4]*b[1] + 2*L[:, 5]*b[2] + L[:, 8]*b[3]
        J[:, 3] = L[:, 6]*b[0] + L[:, 7]*b[1] + L[:, 8]*b[2] + 2*L[:, 9]*b[3]
        betas = betas + np.linalg.lstsq(J, r, rcond=None)[0]
    return betas


def epnp(X: np.ndarray, uv: np.ndarray, K: np.ndarray, dist=None, refine_betas: bool = True):
    x = pixels_to_normalized(uv, K, dist)
    Cw = _control_points(X)
    alpha = _barycentric(X, Cw)
    n = len(X)
    M = np.zeros((2 * n, 12))
    for j in range(4):
        M[0::2, 3 * j] = alpha[:, j]
        M[0::2, 3 * j + 2] = -alpha[:, j] * x[:, 0]
        M[1::2, 3 * j + 1] = alpha[:, j]
        M[1::2, 3 * j + 2] = -alpha[:, j] * x[:, 1]
    w, U = np.linalg.eigh(M.T @ M)
    V = U[:, :4].T  # V[0] = smallest eigenvalue
    L = _L6x10(V)
    rho = _rho(Cw)
    candidates = []
    # N = 1
    B = np.linalg.lstsq(L[:, [0, 1, 3, 6]], rho, rcond=None)[0]
    b1 = np.sqrt(abs(B[0]))
    if B[0] < 0:
        b1, B = b1, -B
    candidates.append(np.array([b1, B[1] / b1, B[2] / b1, B[3] / b1]))
    # N = 2
    B = np.linalg.lstsq(L[:, [0, 1, 2]], rho, rcond=None)[0]
    if B[0] < 0:
        B = -B
    b = np.array([np.sqrt(abs(B[0])), np.sqrt(abs(B[2])) * np.sign(B[1]) if B[1] != 0 else 0.0, 0, 0])
    candidates.append(b)
    # N = 3
    B = np.linalg.lstsq(L[:, [0, 1, 2, 3, 4]], rho, rcond=None)[0]
    if B[0] < 0:
        B = -B
    b0 = np.sqrt(abs(B[0]))
    candidates.append(np.array([b0, np.sqrt(abs(B[2])) * np.sign(B[1]), B[3] / b0, 0.0]))

    best = (np.inf, None, None)
    for betas in candidates:
        if refine_betas:
            betas = _gauss_newton_betas(L, rho, betas)
        Cc = sum(betas[k] * V[k] for k in range(4)).reshape(4, 3)
        Xc = alpha @ Cc
        if np.mean(Xc[:, 2]) < 0:
            Xc, Cc = -Xc, -Cc
        T = kabsch(X, Xc)
        R, t = T[:3, :3], T[:3, 3]
        err = np.mean(np.sum((project(X, K, R, t, dist) - uv) ** 2, axis=1))
        if err < best[0]:
            best = (err, R, t)
    return best[1], best[2]


def reprojection_jacobian(X, K, R, t) -> np.ndarray:
    """Analytic (2N, 6) Jacobian of pinhole pixel residuals w.r.t. a left SE(3) perturbation [rho, phi]."""
    fx, fy = K[0, 0], K[1, 1]
    Pc = X @ R.T + t
    x, y, z = Pc[:, 0], Pc[:, 1], Pc[:, 2]
    Jp = np.zeros((len(X), 2, 3))
    Jp[:, 0, 0] = fx / z
    Jp[:, 0, 2] = -fx * x / z**2
    Jp[:, 1, 1] = fy / z
    Jp[:, 1, 2] = -fy * y / z**2
    Jx = np.concatenate([np.broadcast_to(np.eye(3), (len(X), 3, 3)), -skew_batch(Pc)], axis=2)
    return np.einsum("nij,njk->nik", Jp, Jx).reshape(-1, 6)


def refine_pose_gn(X, uv, K, R, t, dist=None, iters: int = 20, weights=None):
    """Gauss-Newton on SE(3) (left perturbation) minimising pixel reprojection error.

    The Jacobian ignores lens distortion (residuals are exact), which only slows
    convergence slightly for strongly distorted lenses.
    """
    for _ in range(iters):
        r = (project(X, K, R, t, dist) - uv).ravel()
        J = reprojection_jacobian(X, K, R, t)
        if weights is not None:
            sw = np.repeat(np.sqrt(weights), 2)
            J, r = J * sw[:, None], r * sw
        dx = -np.linalg.solve(J.T @ J + 1e-9 * np.eye(6), J.T @ r)
        dR = exp_so3(dx[3:])
        R, t = dR @ R, dR @ t + dx[:3]
        if np.linalg.norm(dx) < 1e-12:
            break
    return R, t


def is_planar(X: np.ndarray, ratio: float = 1e-3) -> bool:
    w = np.linalg.eigvalsh(np.cov((X - X.mean(0)).T))
    return bool(w[0] < ratio * w[2])


def pnp_planar(X: np.ndarray, uv: np.ndarray, K: np.ndarray, dist=None):
    """Planar targets: homography from the target plane to normalised image coordinates."""
    from ..camera_calibration.zhang import estimate_homography, extrinsics_from_homography

    c = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - c)
    Rp = Vt.T  # columns: in-plane axes, normal  (X = c + Rp @ [a, b, 0])
    if np.linalg.det(Rp) < 0:
        Rp[:, 2] *= -1
    ab = (X - c) @ Rp[:, :2]
    x = pixels_to_normalized(uv, K, dist)
    H = estimate_homography(ab, x)
    Rpl, tpl = extrinsics_from_homography(np.eye(3), H)
    R = Rpl @ Rp.T
    t = tpl - R @ c
    return R, t


def solve_pnp(X, uv, K, dist=None, method: str = "auto", refine: bool = True):
    """``method``: ``auto`` (planar -> homography, else EPnP), ``epnp``, ``dlt`` or ``planar``."""
    if method == "auto":
        method = "planar" if is_planar(X) else "epnp"
    R, t = {"epnp": epnp, "dlt": pnp_dlt, "planar": pnp_planar}[method](X, uv, K, dist)
    if refine:
        R, t = refine_pose_gn(X, uv, K, R, t, dist)
    return R, t


def solve_pnp_ransac(X, uv, K, rng, dist=None, threshold_px: float = 3.0, max_iter: int = 500, confidence: float = 0.999, sample: int = 5):
    """RANSAC over minimal EPnP samples with a local-optimisation step (LO-RANSAC).

    Returns (R, t, inlier_mask, iterations). If no consensus of at least 6 points is
    found, R and t are None and the mask is all False.
    """
    n = len(X)

    def count(R, t):
        Pc = X @ R.T + t
        err = np.full(n, np.inf)
        ok = Pc[:, 2] > 0
        err[ok] = np.linalg.norm(project(X[ok], K, R, t, dist) - uv[ok], axis=1)
        return err < threshold_px

    best_inl, best_cnt = np.zeros(n, bool), 0
    needed, it = max_iter, 0
    while it < min(needed, max_iter):
        it += 1
        idx = rng.choice(n, sample, replace=False)
        try:
            R, t = epnp(X[idx], uv[idx], K, dist)
        except np.linalg.LinAlgError:
            continue
        if R is None or not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            continue
        inl = count(R, t)
        c = int(inl.sum())
        if c > best_cnt and c >= 6:
            # Local optimisation: re-estimate from the consensus set and re-score.
            try:
                R2, t2 = refine_pose_gn(X[inl], uv[inl], K, *epnp(X[inl], uv[inl], K, dist), dist=dist, iters=5)
                inl2 = count(R2, t2)
                if inl2.sum() > c:
                    inl, c = inl2, int(inl2.sum())
            except np.linalg.LinAlgError:
                pass
        if c > best_cnt:
            best_cnt, best_inl = c, inl
            w = c / n
            den = np.log(max(1 - w**sample, 1e-12))
            needed = int(np.ceil(np.log(1 - confidence) / den)) if den < 0 else max_iter
    if best_cnt < 6:
        return None, None, np.zeros(n, bool), it
    R, t = solve_pnp(X[best_inl], uv[best_inl], K, dist)
    return R, t, count(R, t), it
