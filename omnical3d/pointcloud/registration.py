"""Point-cloud processing and registration, from scratch on NumPy + scipy.spatial.cKDTree.

* voxel downsampling, statistical outlier removal, PCA normals
* closed-form Kabsch / Umeyama alignment (rigid and similarity)
* ICP: point-to-point, point-to-plane, Generalized-ICP (plane-to-plane)
* FPFH descriptors + RANSAC global registration
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.se3 import make_T, transform_points
from ..geometry.so3 import exp_so3, skew_batch


# ----------------------------------------------------------------------------
# Filtering and features
# ----------------------------------------------------------------------------

def voxel_downsample(P: np.ndarray, voxel: float) -> np.ndarray:
    keys = np.floor(P / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    out = np.zeros((len(counts), 3))
    np.add.at(out, inv.ravel(), P)
    return out / counts[:, None]


def remove_statistical_outliers(P: np.ndarray, k: int = 16, std_ratio: float = 2.0):
    d, _ = cKDTree(P).query(P, k + 1)
    m = d[:, 1:].mean(axis=1)
    keep = m < m.mean() + std_ratio * m.std()
    return P[keep], keep


def estimate_normals(P: np.ndarray, k: int = 16, viewpoint: np.ndarray | None = None, tree=None):
    tree = tree or cKDTree(P)
    _, idx = tree.query(P, k)
    nb = P[idx] - P[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    w, v = np.linalg.eigh(cov)
    n = v[:, :, 0]
    if viewpoint is not None:
        flip = np.sum((viewpoint - P) * n, axis=1) < 0
        n[flip] *= -1
    return n, cov


def fpfh(P: np.ndarray, N: np.ndarray, radius: float, bins: int = 11) -> np.ndarray:
    """Fast Point Feature Histograms (Rusu et al., ICRA 2009), 3 x ``bins`` dims."""
    tree = cKDTree(P)
    neigh = tree.query_ball_point(P, radius)
    n = len(P)
    spfh = np.zeros((n, 3 * bins))
    for i, nb in enumerate(neigh):
        nb = [j for j in nb if j != i]
        if not nb:
            continue
        nb = np.asarray(nb)
        d = P[nb] - P[i]
        dist = np.linalg.norm(d, axis=1)
        d = d / np.maximum(dist[:, None], 1e-12)
        u = np.broadcast_to(N[i], d.shape)
        v = np.cross(u, d)
        vn = np.linalg.norm(v, axis=1, keepdims=True)
        v = v / np.maximum(vn, 1e-12)
        w = np.cross(u, v)
        nt = N[nb]
        alpha = np.sum(v * nt, axis=1)
        phi = np.sum(u * d, axis=1)
        theta = np.arctan2(np.sum(w * nt, axis=1), np.sum(u * nt, axis=1))
        h = []
        for val, lo, hi in ((alpha, -1, 1), (phi, -1, 1), (theta, -np.pi, np.pi)):
            hist, _ = np.histogram(val, bins=bins, range=(lo, hi))
            h.append(hist)
        spfh[i] = np.concatenate(h) / len(nb)
    out = spfh.copy()
    for i, nb in enumerate(neigh):
        nb = [j for j in nb if j != i]
        if not nb:
            continue
        nb = np.asarray(nb)
        wts = 1.0 / np.maximum(np.linalg.norm(P[nb] - P[i], axis=1), 1e-9)
        out[i] += (wts[:, None] * spfh[nb]).sum(axis=0) / len(nb)
    s = out.reshape(n, 3, bins).sum(axis=2, keepdims=True)
    return (out.reshape(n, 3, bins) / np.maximum(s, 1e-12)).reshape(n, -1) * 100


# ----------------------------------------------------------------------------
# Closed-form alignment
# ----------------------------------------------------------------------------

def kabsch(src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Rigid T minimising sum w |T src - dst|^2 (Arun / Kabsch with reflection fix)."""
    w = np.ones(len(src)) if w is None else w
    ws = w / w.sum()
    cs, cd = ws @ src, ws @ dst
    H = (src - cs).T @ ((dst - cd) * ws[:, None])
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return make_T(R, cd - R @ cs)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Similarity (s, R, t) minimising |s R src + t - dst|^2 (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(axis=0).sum() if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


# ----------------------------------------------------------------------------
# ICP family
# ----------------------------------------------------------------------------

@dataclass
class ICPResult:
    T: np.ndarray
    fitness: float  # fraction of source points with a correspondence within max_dist
    rmse: float  # RMSE over those correspondences
    iterations: int
    history: list


def icp(
    src: np.ndarray,
    dst: np.ndarray,
    T0: np.ndarray | None = None,
    method: str = "point_to_plane",
    max_dist: float = 0.5,
    max_iter: int = 60,
    tol: float = 1e-7,
    dst_normals: np.ndarray | None = None,
    k_normals: int = 16,
) -> ICPResult:
    """ICP variants: ``point_to_point``, ``point_to_plane`` or ``gicp``."""
    T = np.eye(4) if T0 is None else T0.copy()
    tree = cKDTree(dst)
    if method in ("point_to_plane", "gicp"):
        if dst_normals is None:
            dst_normals, cov_d = estimate_normals(dst, k_normals, tree=tree)
        else:
            cov_d = None
    if method == "gicp":
        cov_d = _plane_cov(dst, k_normals, tree)
        cov_s = _plane_cov(src, k_normals, cKDTree(src))
    hist = []
    it = 0
    for it in range(1, max_iter + 1):
        P = transform_points(T, src)
        d, j = tree.query(P, distance_upper_bound=max_dist)
        m = np.isfinite(d)
        if m.sum() < 6:
            break
        p, q = P[m], dst[j[m]]
        hist.append(float(np.sqrt(np.mean(d[m] ** 2))))
        if method == "point_to_point":
            dT = kabsch(p, q)
        elif method == "point_to_plane":
            n = dst_normals[j[m]]
            A = np.hstack([n, np.cross(p, n)])  # twist ordering [rho, phi]
            b = -np.sum((p - q) * n, axis=1)
            xi = np.linalg.lstsq(A, b, rcond=None)[0]
            dT = make_T(exp_so3(xi[3:]), xi[:3])
        else:  # GICP: one Gauss-Newton step on the Mahalanobis plane-to-plane cost
            R = T[:3, :3]
            Cs = R @ cov_s[m] @ R.T
            M = np.linalg.inv(Cs + cov_d[j[m]])
            r = p - q
            J = np.concatenate([np.broadcast_to(np.eye(3), (len(p), 3, 3)), -skew_batch(p)], axis=2)
            H = np.einsum("nki,nkl,nlj->ij", J, M, J)
            g = np.einsum("nki,nkl,nl->i", J, M, r)
            xi = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
            dT = make_T(exp_so3(xi[3:]), xi[:3])
        T = dT @ T
        if np.linalg.norm(dT[:3, 3]) < tol and np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)) < tol:
            break
    P = transform_points(T, src)
    d, _ = tree.query(P, distance_upper_bound=max_dist)
    m = np.isfinite(d)
    return ICPResult(T, float(m.mean()), float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else np.inf, it, hist)


def _plane_cov(P, k, tree, eps=1e-3):
    """GICP covariances: each local surface modelled as a plane with thickness eps."""
    _, cov = estimate_normals(P, k, tree=tree)
    w, v = np.linalg.eigh(cov)
    D = np.array([eps, 1.0, 1.0])
    return np.einsum("nij,j,nkj->nik", v, D, v)


# ----------------------------------------------------------------------------
# Global registration
# ----------------------------------------------------------------------------

def ransac_feature_registration(
    src, dst, f_src, f_dst, rng, max_dist: float, iters: int = 20000, mutual: bool = True,
):
    """Correspondences from FPFH nearest neighbours; 3-point RANSAC with edge-length pruning."""
    tf = cKDTree(f_dst)
    _, j = tf.query(f_src)
    corr = np.stack([np.arange(len(src)), j], axis=1)
    if mutual:
        _, i_back = cKDTree(f_src).query(f_dst)
        corr = corr[i_back[corr[:, 1]] == corr[:, 0]]
    best_T, best_inl = np.eye(4), -1
    a, b = src[corr[:, 0]], dst[corr[:, 1]]
    for _ in range(iters):
        s = rng.choice(len(corr), 3, replace=False)
        da = np.linalg.norm(a[s] - a[np.roll(s, 1)], axis=1)
        db = np.linalg.norm(b[s] - b[np.roll(s, 1)], axis=1)
        if np.any(np.abs(da - db) > 0.1 * np.maximum(da, db)):
            continue
        T = kabsch(a[s], b[s])
        inl = int(np.sum(np.linalg.norm(transform_points(T, a) - b, axis=1) < max_dist))
        if inl > best_inl:
            best_inl, best_T = inl, T
    m = np.linalg.norm(transform_points(best_T, a) - b, axis=1) < max_dist
    if m.sum() >= 3:
        best_T = kabsch(a[m], b[m])
    return best_T, int(m.sum()), len(corr)
