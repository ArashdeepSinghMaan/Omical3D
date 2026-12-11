"""Flagship demonstration: unified robotic 3D perception with every calibration estimated.

A robot arm carries a camera + LiDAR head (eye-in-hand). The pipeline:
  1. Zhang camera calibration                         -> K, distortion
  2. Camera-LiDAR extrinsics (joint ML, planar board)  -> T_c_l
  3. Hand-eye calibration (Park-Martin + LM)           -> X = T_g_c
  4. Object pose from image keypoints (EPnP + GN)      -> T_c_o (initial)
  5. Refinement against LiDAR returns (point-to-plane ICP in the camera frame)
  6. Transform to the robot base: T_b_o = T_b_g X T_c_o
  7. Validate against ground truth and build an error budget by swapping each estimated
     component for its true value.
"""
from _common import SERIES, plt, save_results, savefig

import json
from pathlib import Path

import numpy as np

from omnical3d.camera_calibration import calibrate_camera
from omnical3d.geometry import (
    exp_so3, inv_T, make_T, pixels_to_normalized, pose_error, project, random_rotation, rotmat_to_quat, transform_points,
)
from omnical3d.hand_eye_calibration import calibrate_hand_eye
from omnical3d.lidar_camera_calibration import (
    R_CAM_FROM_LIDAR_NOMINAL, board_plane_in_camera, calibrate_joint, calibrate_planes, random_board_pose_lidar, scan_board,
)
from omnical3d.optimization import HuberLoss, levenberg_marquardt
from omnical3d.pointcloud import icp
from omnical3d.pose_estimation import add_metric, solve_pnp
from omnical3d.synthetic import DEFAULT_DIST, DEFAULT_K, add_pixel_noise, checkerboard_points, random_board_views

rng = np.random.default_rng(2026)
K_gt, D_gt = DEFAULT_K, DEFAULT_DIST
T_c_l_gt = make_T(exp_so3([0.02, -0.03, 0.015]) @ R_CAM_FROM_LIDAR_NOMINAL, [0.08, -0.12, -0.05])
X_gt = make_T(exp_so3([0.05, -0.04, 1.57]), [0.03, -0.06, 0.09])  # T_g_c
SIG_PX = 0.3

# --- 1. Camera calibration -----------------------------------------------------------------------
board_s = checkerboard_points(7, 10, 0.03)


def calibrate(lateral, n=20):
    views = random_board_views(rng, board_s, n, lateral=lateral, distance=(0.3, 0.7))
    return calibrate_camera([board_s] * n, [add_pixel_noise(rng, project(board_s, K_gt, R, t, D_gt), SIG_PX) for R, t in views])


def max_undistortion_error_px(K, D):
    """Worst disagreement with the true lens model over a full-image pixel grid."""
    p2n = pixels_to_normalized
    uu, vv = np.meshgrid(np.linspace(0, 1279, 33), np.linspace(0, 719, 19))
    g = np.c_[uu.ravel(), vv.ravel()]
    return float(np.max(np.linalg.norm(p2n(g, K, D) - p2n(g, K_gt, D_gt), axis=1)) * K_gt[0, 0])


cal_narrow = calibrate((0.12, 0.08))  # boards only near the image centre
cal = calibrate((0.45, 0.28))  # boards pushed into the corners as well
K, D = cal.K, cal.dist
coverage = {"narrow_coverage_max_undistortion_err_px": max_undistortion_error_px(cal_narrow.K, cal_narrow.dist),
            "full_coverage_max_undistortion_err_px": max_undistortion_error_px(K, D),
            "narrow_coverage_k3": float(cal_narrow.dist[4]), "full_coverage_k3": float(D[4]), "true_k3": float(D_gt[4])}


# --- 2. Camera-LiDAR extrinsics -----------------------------------------------------------------
board_l = checkerboard_points(6, 8, 0.1) + [0.1, 0.1, 0]
cams, lid, uvs, poses = [], [], [], []
while len(cams) < 12:
    R, o = random_board_pose_lidar(rng)
    T_c_b = T_c_l_gt @ make_T(R, o)
    uv = project(board_l, K_gt, T_c_b[:3, :3], T_c_b[:3, 3], D_gt)
    if not np.all((uv > 10) & (uv < [1270, 710])):
        continue
    uv = add_pixel_noise(rng, uv, SIG_PX)
    # undistort with the *estimated* intrinsics before the pinhole solvers
    uv_u = pixels_to_normalized(uv, K, D) @ K[:2, :2].T + K[:2, 2]
    Rb, tb = solve_pnp(board_l, uv_u, K)
    cams.append(board_plane_in_camera(Rb, tb)); lid.append(scan_board(make_T(R, o), (0.9, 0.7), rng)); uvs.append(uv_u); poses.append((Rb, tb))
init = calibrate_planes(cams, lid, rng)
T_c_l = calibrate_joint(K, board_l, uvs, poses, lid, init.T_init, rng=rng).T_c_l

# --- 3. Hand-eye --------------------------------------------------------------------------------
T_b_t = make_T(exp_so3([0.0, np.pi, 0.0]), [0.7, 0.0, 0.0])  # calibration board on the table
board_he = checkerboard_points(7, 10, 0.03) - [0.135, 0.09, 0]
stations = []  # (measured gripper pose, distorted board corners) -- shared by both calibrations below
while len(stations) < 15:
    eye = np.array([0.7, 0.0, 0.0]) + np.r_[rng.uniform(-0.12, 0.12, 2), rng.uniform(0.35, 0.5)]
    G = make_T(random_rotation(rng, np.deg2rad(25)) @ exp_so3([np.pi, 0, 0]), eye - X_gt[:3, 3])
    T_c_t = inv_T(G @ X_gt) @ T_b_t
    uv = project(board_he, K_gt, T_c_t[:3, :3], T_c_t[:3, 3], D_gt)
    if T_c_t[2, 3] < 0.1 or not np.all((uv > 10) & (uv < [1270, 710])):
        continue
    G_meas = make_T(exp_so3(rng.normal(scale=np.deg2rad(0.02), size=3)), rng.normal(scale=0.0002, size=3)) @ G  # encoder noise
    stations.append((G_meas, add_pixel_noise(rng, uv, SIG_PX)))


def hand_eye_with(Kx, Dx):
    Tct = []
    for _, uv in stations:
        uv_u = pixels_to_normalized(uv, Kx, Dx) @ Kx[:2, :2].T + Kx[:2, 2]
        Tct.append(make_T(*solve_pnp(board_he, uv_u, Kx)))
    return calibrate_hand_eye([g for g, _ in stations], Tct, "park_martin", refine=True)


X_narrow = hand_eye_with(cal_narrow.K, cal_narrow.dist)
coverage["hand_eye_err_with_narrow_calibration_deg_mm"] = [pose_error(X_narrow, X_gt)[0], 1000 * pose_error(X_narrow, X_gt)[1]]
X = hand_eye_with(K, D)

# --- 4-6. Object localisation ------------------------------------------------------------------
sx, sy, sz = 0.10, 0.06, 0.04


def box_surface(n, rng):
    face = rng.integers(0, 6, n)
    u, v = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    P = np.zeros((n, 3)); N = np.zeros((n, 3))
    ext = np.array([sx, sy, sz])
    for f in range(6):
        m = face == f
        ax_, sgn = f // 2, 1 if f % 2 == 0 else -1
        o1, o2 = [a for a in range(3) if a != ax_]
        P[m, ax_] = sgn * ext[ax_]; P[m, o1] = u[m] * ext[o1]; P[m, o2] = v[m] * ext[o2]
        N[m, ax_] = sgn
    return P, N


kp = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)] + [[0, 0, sz], [sx, 0, 0], [-sx, 0, 0], [0, sy, 0], [0, -sy, 0]])
model, model_n = box_surface(20000, rng)
trials = []
for k in range(40):
    T_b_o = make_T(exp_so3([0, 0, rng.uniform(-np.pi, np.pi)]), [rng.uniform(0.55, 0.85), rng.uniform(-0.15, 0.15), sz])
    G = make_T(exp_so3(rng.normal(scale=0.1, size=3)) @ exp_so3([np.pi, 0, 0]), T_b_o[:3, 3] + [0, 0, 0.55] - X_gt[:3, 3])
    G_meas = make_T(exp_so3(rng.normal(scale=np.deg2rad(0.02), size=3)), rng.normal(scale=0.0002, size=3)) @ G
    T_c_o_gt = inv_T(G @ X_gt) @ T_b_o
    # camera: keypoint detections (1 px), distorted image
    uv = project(transform_points(T_c_o_gt, kp), K_gt, dist=D_gt) + rng.normal(scale=1.0, size=(len(kp), 2))
    uv_u = pixels_to_normalized(uv, K, D) @ K[:2, :2].T + K[:2, 2]
    Rp, tp = solve_pnp(kp, uv_u, K)
    T_c_o_pnp = make_T(Rp, tp)
    # LiDAR: visible box surface with 8 mm range noise, expressed in the LiDAR frame
    Pl_gt = transform_points(inv_T(T_c_l_gt) @ T_c_o_gt, model)
    Nl = model_n @ (inv_T(T_c_l_gt) @ T_c_o_gt)[:3, :3].T
    vis = np.sum(Nl * Pl_gt, axis=1) < 0
    rays = Pl_gt[vis] / np.linalg.norm(Pl_gt[vis], axis=1, keepdims=True)
    Pl = Pl_gt[vis] + rays * rng.normal(scale=0.008, size=(vis.sum(), 1))
    P_cam = transform_points(T_c_l, Pl)  # into the camera frame with the *estimated* extrinsics
    # Data-to-model registration: every LiDAR return lies on the object surface, so align the
    # returns onto the dense model with its true normals (point-to-plane). The opposite
    # direction would let model points the LiDAR never saw snap onto edges and bias the pose.
    def refine(P_c):
        r = icp(P_c, model, T0=inv_T(T_c_o_pnp), method="point_to_plane", max_dist=0.03, max_iter=40, dst_normals=model_n)
        return inv_T(r.T)

    T_c_o = refine(P_cam)

    # Fused ML estimate: keypoint pixels (sigma 1 px) + LiDAR distance-to-surface (sigma 8 mm),
    # using the box's exact signed distance function as the surface model.
    def box_sdf(P):
        q = np.abs(P) - [sx, sy, sz]
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.max(q, axis=1), 0)

    def fuse(P_c):
        def fused_res(x):
            T = make_T(exp_so3(x[:3]), x[3:]) @ T_c_o_pnp
            r_px = (project(transform_points(T, kp), K) - uv_u).ravel() / 1.0
            r_l = box_sdf(transform_points(inv_T(T), P_c)) / 0.008
            return np.r_[r_px, r_l]

        xf = levenberg_marquardt(fused_res, np.zeros(6), loss=HuberLoss(3.0)).x
        return make_T(exp_so3(xf[:3]), xf[3:]) @ T_c_o_pnp

    T_c_o_fused = fuse(P_cam)
    T_c_o_fused_gtext = fuse(transform_points(T_c_l_gt, Pl))
    T_b_o_est = G_meas @ X @ T_c_o
    T_b_o_pnp = G_meas @ X @ T_c_o_pnp
    # error budget: same measurements, swapping one estimated component for its true value
    T_c_o_gtext = refine(transform_points(T_c_l_gt, Pl))
    trials.append({
        "ADD_mm_full": 1000 * add_metric(T_b_o_est, T_b_o, model[::10]),
        "ADD_mm_pnp_only": 1000 * add_metric(T_b_o_pnp, T_b_o, model[::10]),
        "ADD_mm_true_handeye": 1000 * add_metric(G_meas @ X_gt @ T_c_o, T_b_o, model[::10]),
        "ADD_mm_true_lidar_extrinsics": 1000 * add_metric(G_meas @ X @ T_c_o_gtext, T_b_o, model[::10]),
        "ADD_mm_fused": 1000 * add_metric(G_meas @ X @ T_c_o_fused, T_b_o, model[::10]),
        "ADD_mm_fused_true_lidar_extrinsics": 1000 * add_metric(G_meas @ X @ T_c_o_fused_gtext, T_b_o, model[::10]),
        "ADD_mm_camera_frame_lidar": 1000 * add_metric(T_c_o, T_c_o_gt, model[::10]),
        "ADD_mm_camera_frame_pnp": 1000 * add_metric(T_c_o_pnp, T_c_o_gt, model[::10]),
        "pose_err_full": pose_error(T_b_o_est, T_b_o),
    })

agg = lambda key: float(np.median([t[key] for t in trials]))
res = {
    "calibration_coverage_ablation": coverage,
    "calibration": {
        "camera_fx_err_px": abs(K[0, 0] - K_gt[0, 0]), "camera_cx_err_px": abs(K[0, 2] - K_gt[0, 2]), "camera_rms_px": cal.rms,
        "lidar_extrinsics_err_deg_cm": [pose_error(T_c_l, T_c_l_gt)[0], 100 * pose_error(T_c_l, T_c_l_gt)[1]],
        "hand_eye_err_deg_mm": [pose_error(X, X_gt)[0], 1000 * pose_error(X, X_gt)[1]],
    },
    "object_localisation_40_trials": {
        "ADD_mm_median_full_pipeline": agg("ADD_mm_full"),
        "ADD_mm_median_camera_only_pnp": agg("ADD_mm_pnp_only"),
        "ADD_mm_median_fused_pixels_plus_lidar": agg("ADD_mm_fused"),
        "ADD_mm_median_fused_with_true_lidar_extrinsics": agg("ADD_mm_fused_true_lidar_extrinsics"),
        "ADD_mm_median_with_true_hand_eye": agg("ADD_mm_true_handeye"),
        "ADD_mm_median_with_true_lidar_extrinsics": agg("ADD_mm_true_lidar_extrinsics"),
        "rot_err_deg_median_full": float(np.median([t["pose_err_full"][0] for t in trials])),
        "trans_err_mm_median_full": float(1000 * np.median([t["pose_err_full"][1] for t in trials])),
        "ADD_mm_p90_full": float(np.percentile([t["ADD_mm_full"] for t in trials], 90)),
    },
}
print(json.dumps(res, indent=1, default=float))
save_results("exp10_unified_demo", res)

# ROS 2-style output message for the last trial (what omnical_pose_estimation would publish)
q = rotmat_to_quat(T_b_o_est[:3, :3])
msg = {"header": {"frame_id": "base_link"}, "pose": {"position": dict(zip("xyz", T_b_o_est[:3, 3].round(4).tolist())),
                                                     "orientation": dict(zip("wxyz", q.round(5).tolist()))}}
(Path(__file__).resolve().parents[1] / "results" / "exp10_example_pose_msg.json").write_text(json.dumps(msg, indent=2))

fig, ax = plt.subplots(figsize=(6.2, 3.2))
labels = ["PnP only", "PnP → LiDAR\nICP", "Fused\n(px + LiDAR)", "LiDAR ICP,\ntrue T_c_l", "Fused,\ntrue T_c_l"]
vals = [agg("ADD_mm_pnp_only"), agg("ADD_mm_full"), agg("ADD_mm_fused"), agg("ADD_mm_true_lidar_extrinsics"), agg("ADD_mm_fused_true_lidar_extrinsics")]
bars = ax.bar(labels, vals, color=SERIES[0], width=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("median ADD, robot base frame (mm)"); ax.set_title("Object localisation error by estimator (40 trials)")
ax.grid(axis="x", visible=False)
savefig(fig, "exp10_error_budget")
