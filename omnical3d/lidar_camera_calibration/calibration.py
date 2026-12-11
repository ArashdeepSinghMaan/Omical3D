"""Camera-LiDAR extrinsic calibration.

Target-based (planar board)
    The camera measures each board plane (n_i, d_i) through PnP on its corners;
    the LiDAR measures points on the same plane. With X_c = R X_l + t:
        n_i . (R p_ij + t) = d_i
    Rotation is initialised by aligning LiDAR-plane normals with camera-plane
    normals (Kabsch), translation by linear least squares on plane offsets,
    then all point-to-plane residuals are refined jointly with LM.

Targetless (mutual information)
    Maximise MI between LiDAR reflectivity and image intensity sampled at the
    projected LiDAR points (Pandey et al., JFR 2015), with a coarse-to-fine
    pattern search over the 6-DoF perturbation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.projection import project
from ..geometry.se3 import make_T
from ..geometry.so3 import exp_so3, log_so3
from ..optimization import HuberLoss, levenberg_marquardt


# ----------------------------------------------------------------------------
# Plane fitting
# ----------------------------------------------------------------------------

def fit_plane_svd(P: np.ndarray) -> tuple[np.ndarray, float]:
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c)
    n = Vt[-1]
    return n, float(n @ c)


def fit_plane_ransac(P: np.ndarray, rng: np.random.Generator, threshold: float = 0.02, iters: int = 300):
    best, best_cnt = None, -1
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        inl = np.abs(P @ n - n @ s[0]) < threshold
        if inl.sum() > best_cnt:
            best, best_cnt = inl, int(inl.sum())
    n, d = fit_plane_svd(P[best])
    return n, d, best


def board_plane_in_camera(R_c_b: np.ndarray, t_c_b: np.ndarray) -> tuple[np.ndarray, float]:
    """Board lies on z=0 of its frame -> camera-frame plane n.X = d with d > 0."""
    n = R_c_b[:, 2]
    d = float(n @ t_c_b)
    if d < 0:
        n, d = -n, -d
    return n, d


# ----------------------------------------------------------------------------
# Target-based
# ----------------------------------------------------------------------------

@dataclass
class PlaneCalibResult:
    T_c_l: np.ndarray
    T_init: np.ndarray
    rms_point_to_plane: float
    iterations: int


def calibrate_planes(cam_planes, lidar_points, rng=None, refine: bool = True, robust: bool = True,
                     equal_board_weight: bool = True) -> PlaneCalibResult:
    """cam_planes: list of (n_i, d_i); lidar_points: list of (M_i, 3) board points in the LiDAR frame.

    With ``equal_board_weight`` each board's residuals are scaled by 1/sqrt(M_i): the dominant
    error is per board (the camera-side plane estimate), so a close board with thousands of
    LiDAR returns should not outvote the others.
    """
    rng = rng or np.random.default_rng(0)
    lid_planes = []
    clean = []
    for P in lidar_points:
        m, e, inl = fit_plane_ransac(P, rng)
        clean.append(P[inl])
        lid_planes.append((m, e))
    # Orient LiDAR normals consistently with the camera normals: both point away from the sensor.
    N_c = np.array([n for n, _ in cam_planes])
    N_l = np.array([m if e > 0 else -m for m, e in lid_planes])
    E_l = np.array([abs(e) for _, e in lid_planes])
    D_c = np.array([d for _, d in cam_planes])
    # R m_i = n_i  ->  Kabsch on normals
    H = N_l.T @ N_c
    U, _, Vt = np.linalg.svd(H)
    S = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R0 = Vt.T @ S @ U.T
    t0 = np.linalg.lstsq(N_c, D_c - E_l, rcond=None)[0]
    T0 = make_T(R0, t0)

    wts = [1.0 / np.sqrt(len(P)) if equal_board_weight else 1.0 for P in clean]

    def residual(x):
        R = exp_so3(x[:3])
        return np.concatenate([w * (P @ (R.T @ n) + n @ x[3:] - d) for (n, d), P, w in zip(cam_planes, clean, wts)])

    x0 = np.concatenate([log_so3(R0), t0])
    if refine:
        out = levenberg_marquardt(residual, x0, loss=HuberLoss(0.02 * min(wts)) if robust else None)
        x, it = out.x, out.iterations
    else:
        x, it = x0, 0
    R = exp_so3(x[:3])
    r = np.concatenate([P @ (R.T @ n) + n @ x[3:] - d for (n, d), P in zip(cam_planes, clean)])
    return PlaneCalibResult(make_T(exp_so3(x[:3]), x[3:]), T0, float(np.sqrt(np.mean(r**2))), it)


def calibrate_joint(
    K: np.ndarray,
    board_points: np.ndarray,
    corners_uv: list[np.ndarray],
    board_poses_init: list[tuple[np.ndarray, np.ndarray]],
    lidar_points: list[np.ndarray],
    T_init: np.ndarray,
    sigma_px: float = 0.3,
    sigma_range: float = 0.01,
    rng=None,
) -> PlaneCalibResult:
    """Joint maximum-likelihood refinement.

    Unknowns: T_c_l and every board pose T_c_b. Residuals: corner reprojection errors
    (/ sigma_px) and LiDAR point-to-board-plane distances (/ sigma_range), so the camera's
    plane uncertainty is modelled instead of being treated as exact.
    """
    rng = rng or np.random.default_rng(0)
    clean = [P[fit_plane_ransac(P, rng)[2]] for P in lidar_points]
    nb = len(corners_uv)

    def unpack(x):
        T = make_T(exp_so3(x[:3]), x[3:6])
        boards = [(exp_so3(x[6 + 6 * i: 9 + 6 * i]), x[9 + 6 * i: 12 + 6 * i]) for i in range(nb)]
        return T, boards

    def residual(x):
        T, boards = unpack(x)
        R, t = T[:3, :3], T[:3, 3]
        out = []
        for (Rb, tb), uv, P in zip(boards, corners_uv, clean):
            out.append(((project(board_points, K, Rb, tb) - uv) / sigma_px).ravel())
            n = Rb[:, 2]
            out.append((P @ (R.T @ n) + n @ (t - tb)) / sigma_range)
        return np.concatenate(out)

    x0 = np.concatenate([log_so3(T_init[:3, :3]), T_init[:3, 3]] + [np.r_[log_so3(Rb), tb] for Rb, tb in board_poses_init])
    out = levenberg_marquardt(residual, x0, loss=HuberLoss(3.0))
    T, boards = unpack(out.x)
    R, t = T[:3, :3], T[:3, 3]
    r = np.concatenate([P @ (R.T @ Rb[:, 2]) + Rb[:, 2] @ (t - tb) for (Rb, tb), P in zip(boards, clean)])
    return PlaneCalibResult(T, T_init, float(np.sqrt(np.mean(r**2))), out.iterations)


# ----------------------------------------------------------------------------
# Targetless: mutual information
# ----------------------------------------------------------------------------

def _bilinear(img, uv):
    H, W = img.shape
    x, y = uv[:, 0], uv[:, 1]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    ax, ay = x - x0, y - y0
    f = img.astype(float)
    return (
        f[y0, x0] * (1 - ax) * (1 - ay) + f[y0, x0 + 1] * ax * (1 - ay)
        + f[y0 + 1, x0] * (1 - ax) * ay + f[y0 + 1, x0 + 1] * ax * ay
    )


def mutual_information(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
    """MI (nats) of two samples in [0,1] with a joint histogram."""
    h, _, _ = np.histogram2d(a, b, bins=bins, range=[[0, 1], [0, 1]])
    p = h / max(h.sum(), 1)
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / (pa @ pb)[nz])))


def mi_cost(T_c_l, P_l, refl, img, K, bins=32, min_points=500):
    Pc = P_l @ T_c_l[:3, :3].T + T_c_l[:3, 3]
    front = Pc[:, 2] > 0.5
    uv = project(Pc[front], K)
    H, W = img.shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
    if ok.sum() < min_points:
        return 0.0
    intensity = _bilinear(img, uv[ok]) / 255.0
    return mutual_information(refl[front][ok], intensity, bins)


@dataclass
class MICalibResult:
    T_c_l: np.ndarray
    mi: float
    mi_init: float
    evaluations: int


def calibrate_mutual_information(
    P_l, refl, img, K, T_init,
    rot_steps_deg=(2.0, 1.0, 0.5, 0.25, 0.1, 0.05),
    trans_steps=(0.08, 0.04, 0.02, 0.01, 0.005, 0.0025),
    bins: int = 32,
) -> MICalibResult:
    """Coarse-to-fine coordinate pattern search over a left-multiplied 6-DoF perturbation."""
    x = np.zeros(6)

    def T_of(x):
        return make_T(exp_so3(x[:3]), x[3:]) @ T_init

    best = mi_cost(T_init, P_l, refl, img, K, bins)
    mi0 = best
    evals = 1
    for rs, ts in zip(rot_steps_deg, trans_steps):
        step = np.array([np.deg2rad(rs)] * 3 + [ts] * 3)
        improved = True
        while improved:
            improved = False
            for k in range(6):
                for s in (+1, -1):
                    xn = x.copy()
                    xn[k] += s * step[k]
                    v = mi_cost(T_of(xn), P_l, refl, img, K, bins)
                    evals += 1
                    if v > best + 1e-6:
                        best, x, improved = v, xn, True
    return MICalibResult(T_of(x), best, mi0, evals)
