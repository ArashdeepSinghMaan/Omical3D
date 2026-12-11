"""Monocular feature-based visual odometry with keyframe bundle adjustment.

Pipeline (known data association from track ids, as a feature tracker provides):
  1. Two-view initialisation: 5-point RANSAC essential matrix -> R, t (unit scale)
  2. Triangulate the initial map, refine points
  3. Track each new frame with RANSAC-EPnP + Gauss-Newton refinement against the map
  4. Triangulate newly observed tracks once they have enough parallax
  5. Optional full bundle adjustment (Schur complement) over all frames
Plus trajectory metrics: ATE after Sim(3) Umeyama alignment and RPE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry.projection import pixels_to_normalized, project
from ..geometry.se3 import inv_T, look_at, make_T
from ..multiview_geometry import ransac_essential, recover_pose, refine_points, triangulate_multiview
from ..optimization import HuberLoss, bundle_adjust
from ..pointcloud.registration import umeyama
from ..pose_estimation import solve_pnp_ransac


# ----------------------------------------------------------------------------
# Synthetic sequence
# ----------------------------------------------------------------------------

@dataclass
class Sequence:
    K: np.ndarray
    T_w_c: np.ndarray  # (F,4,4) ground-truth camera poses
    landmarks: np.ndarray  # (L,3)
    obs: list  # per frame: (ids (M,), uv (M,2))
    size: tuple = (1280, 720)


def make_sequence(rng, n_frames=60, n_landmarks=1500, radius=6.0, arc_deg=120.0, noise_px=0.5, outlier_ratio=0.05, K=None):
    """Camera moving on an arc, looking at a landmark cloud around the origin."""
    from ..synthetic import DEFAULT_K

    K = DEFAULT_K if K is None else K
    W, H = 1280, 720
    L = np.c_[rng.uniform(-4, 4, n_landmarks), rng.uniform(-2, 2, n_landmarks), rng.uniform(-4, 4, n_landmarks)]
    poses, obs = [], []
    for f in range(n_frames):
        a = np.deg2rad(-arc_deg / 2 + arc_deg * f / (n_frames - 1))
        eye = np.array([radius * np.sin(a), -1.0 + 0.4 * np.sin(3 * a), -radius * np.cos(a)])
        T = look_at(eye, np.array([0.3 * np.sin(2 * a), 0.0, 0.0]), up=np.array([0.0, -1.0, 0.0]))
        poses.append(T)
        Tcw = inv_T(T)
        Pc = L @ Tcw[:3, :3].T + Tcw[:3, 3]
        front = Pc[:, 2] > 0.5
        uv = np.full((len(L), 2), -1.0)
        uv[front] = project(L[front], K, Tcw[:3, :3], Tcw[:3, 3])
        vis = front & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
        ids = np.flatnonzero(vis)
        z = uv[ids] + rng.normal(scale=noise_px, size=(len(ids), 2))
        n_out = int(outlier_ratio * len(ids))
        o = rng.choice(len(ids), n_out, replace=False)
        z[o] = rng.uniform([0, 0], [W, H], size=(n_out, 2))  # gross mismatches
        obs.append((ids, z))
    return Sequence(K, np.array(poses), L, obs)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def align_sim3(est_pos: np.ndarray, gt_pos: np.ndarray):
    s, R, t = umeyama(est_pos, gt_pos, with_scale=True)
    return s, R, t, (s * est_pos @ R.T + t)


def ate_rmse(est_T_w_c: np.ndarray, gt_T_w_c: np.ndarray) -> float:
    _, _, _, aligned = align_sim3(est_T_w_c[:, :3, 3], gt_T_w_c[:, :3, 3])
    return float(np.sqrt(np.mean(np.sum((aligned - gt_T_w_c[:, :3, 3]) ** 2, axis=1))))


def rpe(est_T_w_c: np.ndarray, gt_T_w_c: np.ndarray, delta: int = 1):
    """Relative pose error (rotation deg, translation after scale alignment)."""
    s, _, _, _ = align_sim3(est_T_w_c[:, :3, 3], gt_T_w_c[:, :3, 3])
    rot, tr = [], []
    for i in range(len(gt_T_w_c) - delta):
        dg = inv_T(gt_T_w_c[i]) @ gt_T_w_c[i + delta]
        de = inv_T(est_T_w_c[i]) @ est_T_w_c[i + delta]
        de[:3, 3] *= s
        E = inv_T(dg) @ de
        rot.append(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
        tr.append(np.linalg.norm(E[:3, 3]))
    return float(np.sqrt(np.mean(np.square(rot)))), float(np.sqrt(np.mean(np.square(tr))))


# ----------------------------------------------------------------------------
# VO
# ----------------------------------------------------------------------------

@dataclass
class VOResult:
    T_c_w: np.ndarray
    points: dict
    n_inliers: list = field(default_factory=list)


def run_vo(seq: Sequence, rng, init_gap: int = 5, min_views_tri: int = 2, min_parallax_deg: float = 2.0, px_thresh: float = 2.0, max_tri_attempts: int = 3):
    K = seq.K
    F = len(seq.obs)
    T_c_w = np.zeros((F, 4, 4))
    track_obs: dict[int, list] = {}  # landmark id -> list of (frame, uv)
    for f, (ids, uv) in enumerate(seq.obs):
        for i, z in zip(ids, uv):
            track_obs.setdefault(int(i), []).append((f, z))

    # 1. Two-view initialisation between frame 0 and init_gap
    ids0, uv0 = seq.obs[0]
    ids1, uv1 = seq.obs[init_gap]
    common, a, b = np.intersect1d(ids0, ids1, return_indices=True)
    x0 = pixels_to_normalized(uv0[a], K)
    x1 = pixels_to_normalized(uv1[b], K)
    res = ransac_essential(x0, x1, rng, threshold=px_thresh / K[0, 0])
    inl = res.inliers
    R, t, _ = recover_pose(res.model, x0[inl], x1[inl])
    T_c_w[0] = np.eye(4)
    T_c_w[init_gap] = make_T(R, t)
    P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = np.hstack([R, t.reshape(3, 1)])
    X = triangulate_multiview([P0, P1], [x0[inl], x1[inl]])
    X = refine_points([P0, P1], [x0[inl], x1[inl]], X)
    points = {int(i): Xi for i, Xi in zip(common[inl], X) if np.isfinite(Xi).all()}
    done = {0, init_gap}

    # 2. Interleaved frames between 0 and init_gap, then forward
    order = list(range(1, init_gap)) + list(range(init_gap + 1, F))
    n_inl = []
    failures: dict[int, int] = {}
    for f in order:
        ids, uv = seq.obs[f]
        known = np.array([i in points for i in ids])
        Xk = np.array([points[int(i)] for i in ids[known]])
        Rf, tf, inl, _ = solve_pnp_ransac(Xk, uv[known], K, rng, threshold_px=px_thresh * 2)
        T_c_w[f] = make_T(Rf, tf)
        n_inl.append(int(inl.sum()))
        done.add(f)
        # 3. Triangulate new tracks seen in >= min_views_tri processed frames with parallax
        for i, z in zip(ids[~known], uv[~known]):
            if failures.get(int(i), 0) >= max_tri_attempts:
                continue  # persistent failure: probably a track contaminated by a mismatch
            views = [(g, zz) for g, zz in track_obs[int(i)] if g in done]
            if len(views) < min_views_tri:
                continue
            Ps = [T_c_w[g][:3] for g, _ in views]
            xs = [pixels_to_normalized(zz[None], K) for _, zz in views]
            Xi = triangulate_multiview(Ps, xs)[0]
            centers = [inv_T(T_c_w[g])[:3, 3] for g, _ in views]
            r1, r2 = Xi - centers[0], Xi - centers[-1]
            ang = np.degrees(np.arccos(np.clip(r1 @ r2 / (np.linalg.norm(r1) * np.linalg.norm(r2)), -1, 1)))
            if not np.isfinite(ang) or ang < min_parallax_deg:
                continue  # cheap linear check first; refine only promising tracks
            Xi = refine_points(Ps, xs, Xi[None])[0]
            ok = True
            for (g, zz), P in zip(views, Ps):
                pc = P[:, :3] @ Xi + P[:, 3]
                if pc[2] <= 0 or np.linalg.norm(project(Xi[None], K, P[:, :3], P[:, 3])[0] - zz) > px_thresh * 2:
                    ok = False
                    break
            if ok:
                points[int(i)] = Xi
            else:
                failures[int(i)] = failures.get(int(i), 0) + 1
    return VOResult(T_c_w, points, n_inl)


def run_full_ba(seq: Sequence, vo: VOResult, robust: bool = True, max_iter: int = 30, gate_px: float = 20.0):
    """Full BA over all frames. Observations with an initial reprojection error above
    ``gate_px`` (gross mismatches) or behind the camera are dropped before optimisation."""
    ids_sorted = np.array(sorted(vo.points))
    pidx = {int(i): k for k, i in enumerate(ids_sorted)}
    pts = np.array([vo.points[int(i)] for i in ids_sorted])
    cam, pt, uv = [], [], []
    for f, (ids, z) in enumerate(seq.obs):
        for i, zz in zip(ids, z):
            if int(i) in pidx:
                cam.append(f)
                pt.append(pidx[int(i)])
                uv.append(zz)
    cam, pt, uv = np.array(cam), np.array(pt), np.array(uv)
    Xc = np.einsum("nij,nj->ni", vo.T_c_w[cam, :3, :3], pts[pt]) + vo.T_c_w[cam, :3, 3]
    ok = Xc[:, 2] > 1e-3
    err = np.full(len(cam), np.inf)
    err[ok] = np.linalg.norm(Xc[ok, :2] / Xc[ok, 2:3] @ np.diag([seq.K[0, 0], seq.K[1, 1]]) + seq.K[:2, 2] - uv[ok], axis=1)
    keep = err < gate_px
    cam, pt, uv = cam[keep], pt[keep], uv[keep]
    return bundle_adjust(vo.T_c_w, pts, cam, pt, uv, seq.K, fixed_cams=(0,), loss=HuberLoss(2.0) if robust else None, max_iter=max_iter)
