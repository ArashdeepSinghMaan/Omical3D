"""Zhang's planar camera calibration, implemented from first principles.

Pipeline
--------
1. Per-view homography H (normalised DLT).
2. Closed-form intrinsics from the image of the absolute conic B = K^-T K^-1.
3. Per-view extrinsics from K^-1 H.
4. Linear least-squares initialisation of radial distortion (k1, k2).
5. Joint Levenberg-Marquardt refinement of K, distortion and all poses,
   with a block-sparse finite-difference Jacobian.

Reference: Z. Zhang, "A flexible new technique for camera calibration", TPAMI 2000.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.numerical import hartley_normalize, nullspace_vector
from ..geometry.projection import project
from ..geometry.so3 import exp_so3, log_so3, project_to_so3


# ----------------------------------------------------------------------------
# Homography
# ----------------------------------------------------------------------------

def estimate_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Normalised DLT homography mapping 2D ``src`` -> ``dst`` (N >= 4)."""
    s, Ts = hartley_normalize(src)
    d, Td = hartley_normalize(dst)
    n = len(s)
    A = np.zeros((2 * n, 9))
    for i, ((x, y), (u, v)) in enumerate(zip(s, d)):
        A[2 * i] = [-x, -y, -1, 0, 0, 0, u * x, u * y, u]
        A[2 * i + 1] = [0, 0, 0, -x, -y, -1, v * x, v * y, v]
    Hn = nullspace_vector(A).reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply_homography(H: np.ndarray, x: np.ndarray) -> np.ndarray:
    xh = np.hstack([x, np.ones((len(x), 1))]) @ H.T
    return xh[:, :2] / xh[:, 2:3]


# ----------------------------------------------------------------------------
# Closed-form intrinsics
# ----------------------------------------------------------------------------

def _v(H: np.ndarray, i: int, j: int) -> np.ndarray:
    h_i, h_j = H[:, i], H[:, j]
    return np.array(
        [
            h_i[0] * h_j[0],
            h_i[0] * h_j[1] + h_i[1] * h_j[0],
            h_i[1] * h_j[1],
            h_i[2] * h_j[0] + h_i[0] * h_j[2],
            h_i[2] * h_j[1] + h_i[1] * h_j[2],
            h_i[2] * h_j[2],
        ]
    )


def intrinsics_from_homographies(Hs: list[np.ndarray], zero_skew: bool = True) -> np.ndarray:
    rows = []
    for H in Hs:
        rows.append(_v(H, 0, 1))
        rows.append(_v(H, 0, 0) - _v(H, 1, 1))
    V = np.array(rows)
    if zero_skew:
        V = np.vstack([V, [0, 1, 0, 0, 0, 0]])
    b = nullspace_vector(V)
    B11, B12, B22, B13, B23, B33 = b
    if B11 < 0:  # b is defined up to sign; B must be positive definite
        B11, B12, B22, B13, B23, B33 = -b
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12**2)
    lam = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11
    alpha = np.sqrt(lam / B11)
    beta = np.sqrt(lam * B11 / (B11 * B22 - B12**2))
    gamma = -B12 * alpha**2 * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha**2 / lam
    return np.array([[alpha, gamma, u0], [0, beta, v0], [0, 0, 1]])


def extrinsics_from_homography(K: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Kinv = np.linalg.inv(K)
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
    lam = 1.0 / np.linalg.norm(Kinv @ h1)
    r1 = lam * Kinv @ h1
    r2 = lam * Kinv @ h2
    t = lam * Kinv @ h3
    if t[2] < 0:  # the target must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    R = project_to_so3(np.stack([r1, r2, np.cross(r1, r2)], axis=1))
    return R, t


def init_radial_distortion(K, obj, img_pts, poses) -> np.ndarray:
    """Linear LS for (k1, k2) given K and poses (Zhang, section 3.3)."""
    A, b = [], []
    u0, v0 = K[0, 2], K[1, 2]
    for X, uv, (R, t) in zip(obj, img_pts, poses):
        Pc = X @ R.T + t
        xn = Pc[:, :2] / Pc[:, 2:3]
        r2 = np.sum(xn**2, axis=1)
        uv_ideal = project(X, K, R, t)
        for k in range(len(X)):
            du, dv = uv_ideal[k, 0] - u0, uv_ideal[k, 1] - v0
            A.append([du * r2[k], du * r2[k] ** 2])
            A.append([dv * r2[k], dv * r2[k] ** 2])
            b.append(uv[k, 0] - uv_ideal[k, 0])
            b.append(uv[k, 1] - uv_ideal[k, 1])
    k12 = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    return np.array([k12[0], k12[1], 0.0, 0.0, 0.0])


# ----------------------------------------------------------------------------
# Joint refinement
# ----------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    K: np.ndarray
    dist: np.ndarray
    rvecs: list[np.ndarray]
    tvecs: list[np.ndarray]
    rms: float
    per_view_rms: np.ndarray
    std_intrinsics: np.ndarray  # 1-sigma of [fx, fy, cx, cy, k1, k2, p1, p2, k3]
    iterations: int
    K_init: np.ndarray


def _pack(K, dist, rvecs, tvecs):
    head = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist])
    poses = np.concatenate([np.concatenate([r, t]) for r, t in zip(rvecs, tvecs)])
    return np.concatenate([head, poses])


def _unpack(x, n_views):
    fx, fy, cx, cy = x[:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    dist = x[4:9]
    p = x[9:].reshape(n_views, 6)
    return K, dist, p[:, :3], p[:, 3:]


def _view_residual(intr, pose, X, uv):
    fx, fy, cx, cy = intr[:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    R = exp_so3(pose[:3])
    return (project(X, K, R, pose[3:], intr[4:9]) - uv).ravel()


def refine_calibration(x0, obj, img, max_iter=100, tol=1e-12, eps=1e-7):
    """LM over [fx fy cx cy k1 k2 p1 p2 k3 | (r,t) per view] with block-sparse numeric Jacobian."""
    n = len(obj)
    x = x0.copy()
    sizes = [2 * len(X) for X in obj]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    m = offs[-1]

    def residuals(x):
        return np.concatenate([_view_residual(x[:9], x[9 + 6 * i: 15 + 6 * i], obj[i], img[i]) for i in range(n)])

    def jacobian(x):
        J = np.zeros((m, x.size))
        for i in range(n):
            intr, pose = x[:9].copy(), x[9 + 6 * i: 15 + 6 * i].copy()
            sl = slice(offs[i], offs[i + 1])
            for j in range(9):
                h = eps * max(1.0, abs(intr[j]))
                ip, im = intr.copy(), intr.copy()
                ip[j] += h
                im[j] -= h
                J[sl, j] = (_view_residual(ip, pose, obj[i], img[i]) - _view_residual(im, pose, obj[i], img[i])) / (2 * h)
            for j in range(6):
                h = eps
                pp, pm = pose.copy(), pose.copy()
                pp[j] += h
                pm[j] -= h
                J[sl, 9 + 6 * i + j] = (_view_residual(intr, pp, obj[i], img[i]) - _view_residual(intr, pm, obj[i], img[i])) / (2 * h)
        return J

    r = residuals(x)
    cost = r @ r
    lam, nu = 1e-3, 2.0
    J = jacobian(x)
    it = 0
    for it in range(1, max_iter + 1):
        H = J.T @ J
        g = J.T @ r
        D = np.diag(np.maximum(np.diag(H), 1e-9))
        dx = -np.linalg.solve(H + lam * D, g)
        xn = x + dx
        rn = residuals(xn)
        cn = rn @ rn
        if cn < cost:
            rel = (cost - cn) / cost
            x, r, cost = xn, rn, cn
            J = jacobian(x)
            lam = max(lam / 3, 1e-12)
            nu = 2.0
            if rel < tol:
                break
        else:
            lam *= nu
            nu *= 2
            if lam > 1e12:
                break
    return x, r, J, it


def calibrate_camera(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    refine: bool = True,
) -> CalibrationResult:
    """Full Zhang calibration. ``object_points`` lie on z=0 in the target frame."""
    obj = [np.asarray(o, dtype=float) for o in object_points]
    img = [np.asarray(i, dtype=float) for i in image_points]
    Hs = [estimate_homography(o[:, :2], i) for o, i in zip(obj, img)]
    K0 = intrinsics_from_homographies(Hs)
    K0[0, 1] = 0.0
    poses = [extrinsics_from_homography(K0, H) for H in Hs]
    dist0 = init_radial_distortion(K0, obj, img, poses)
    rvecs = [log_so3(R) for R, _ in poses]
    tvecs = [t for _, t in poses]
    x0 = _pack(K0, dist0, rvecs, tvecs)
    if refine:
        x, r, J, it = refine_calibration(x0, obj, img)
    else:
        x, it = x0, 0
        r = np.concatenate([_view_residual(x[:9], x[9 + 6 * i: 15 + 6 * i], obj[i], img[i]) for i in range(len(obj))])
        J = None
    K, dist, rv, tv = _unpack(x, len(obj))
    sq = (r.reshape(-1, 2) ** 2).sum(axis=1)
    rms = float(np.sqrt(sq.mean()))
    counts = [len(o) for o in obj]
    per_view = np.array([np.sqrt(s.mean()) for s in np.split(sq, np.cumsum(counts)[:-1])])
    if J is not None:
        dof = max(r.size - x.size, 1)
        sigma2 = (r @ r) / dof
        cov = sigma2 * np.linalg.pinv(J.T @ J)
        std = np.sqrt(np.diag(cov)[:9])
    else:
        std = np.full(9, np.nan)
    return CalibrationResult(K, dist, list(rv), list(tv), rms, per_view, std, it, K0)
