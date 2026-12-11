"""Camera-LiDAR extrinsics: planar-target calibration vs number of boards, targetless MI recovery
from perturbed extrinsics, and sensitivity of the image overlay to extrinsic errors."""
from _common import plain_log, SERIES, Timer, plt, save_results, savefig

import numpy as np

from omnical3d.geometry import exp_so3, make_K, make_T, pose_error, project, transform_points
from omnical3d.lidar_camera_calibration import (
    R_CAM_FROM_LIDAR_NOMINAL, board_plane_in_camera, calibrate_joint, calibrate_mutual_information, calibrate_planes, mi_cost,
    random_board_pose_lidar, scan_board,
)
from omnical3d.pose_estimation import solve_pnp
from omnical3d.synthetic import DEFAULT_K, checkerboard_points
from omnical3d.synthetic.render import Scene, lidar_scan, render

T_c_l = make_T(exp_so3([0.02, -0.03, 0.015]) @ R_CAM_FROM_LIDAR_NOMINAL, [0.08, -0.12, -0.05])
board = checkerboard_points(6, 8, 0.1) + [0.1, 0.1, 0]
res = {}


def board_obs(rng, sigma_px=0.3):
    while True:
        R, o = random_board_pose_lidar(rng)
        T_l_b = make_T(R, o)
        T_c_b = T_c_l @ T_l_b
        uv = project(board, DEFAULT_K, T_c_b[:3, :3], T_c_b[:3, 3])
        if np.all((uv > 10) & (uv < [1270, 710])):
            break
    uv = uv + rng.normal(scale=sigma_px, size=uv.shape)
    Rb, tb = solve_pnp(board, uv, DEFAULT_K)
    return board_plane_in_camera(Rb, tb), scan_board(T_l_b, (0.9, 0.7), rng), uv, (Rb, tb)


# 1. Target-based vs number of boards --------------------------------------------------------
rows = []
for nb in [3, 4, 6, 8, 12, 16]:
    e_init, e_fin, e_joint, tt, ttj = [], [], [], [], []
    for k in range(10):
        rng = np.random.default_rng(100 * nb + k)
        obs = [board_obs(rng) for _ in range(nb)]
        with Timer() as tm:
            r = calibrate_planes([o[0] for o in obs], [o[1] for o in obs], rng)
        tt.append(tm.dt)
        with Timer() as tm:
            rj = calibrate_joint(DEFAULT_K, board, [o[2] for o in obs], [o[3] for o in obs], [o[1] for o in obs], r.T_init, rng=rng)
        ttj.append(tm.dt)
        e_init.append(pose_error(r.T_init, T_c_l))
        e_fin.append(pose_error(r.T_c_l, T_c_l))
        e_joint.append(pose_error(rj.T_c_l, T_c_l))
    e_init, e_fin, e_joint = np.array(e_init), np.array(e_fin), np.array(e_joint)
    rows.append({"boards": nb, "init_rot_deg_median": np.median(e_init[:, 0]), "init_trans_cm_median": 100 * np.median(e_init[:, 1]),
                 "refined_rot_deg_median": np.median(e_fin[:, 0]), "refined_trans_cm_median": 100 * np.median(e_fin[:, 1]),
                 "refined_rot_deg_p90": np.percentile(e_fin[:, 0], 90), "refined_trans_cm_p90": 100 * np.percentile(e_fin[:, 1], 90),
                 "joint_rot_deg_median": np.median(e_joint[:, 0]), "joint_trans_cm_median": 100 * np.median(e_joint[:, 1]),
                 "joint_rot_deg_p90": np.percentile(e_joint[:, 0], 90), "joint_trans_cm_p90": 100 * np.percentile(e_joint[:, 1], 90),
                 "runtime_s": np.mean(tt), "joint_runtime_s": np.mean(ttj)})
    print(rows[-1])
res["target_based"] = rows

# 2. Targetless MI ---------------------------------------------------------------------------
rng = np.random.default_rng(0)
scene = Scene.default(rng)
K = make_K(500, 500, 320, 240)
img, _ = render(scene, K, np.eye(4), (640, 480))
P_l, refl = lidar_scan(scene, T_c_l, rng, n_rings=64, n_azimuth=2048, azimuth_limits_deg=(-50, 50), v_fov_deg=(-30, 25))
mrows = []
for k in range(10):
    g = np.random.default_rng(900 + k)
    ax_r = g.normal(size=3); ax_r /= np.linalg.norm(ax_r)
    ax_t = g.normal(size=3); ax_t /= np.linalg.norm(ax_t)
    T_p = make_T(exp_so3(ax_r * np.deg2rad(2.0)), ax_t * 0.08) @ T_c_l
    with Timer() as tm:
        r = calibrate_mutual_information(P_l, refl, img, K, T_p)
    e0, e1 = pose_error(T_p, T_c_l), pose_error(r.T_c_l, T_c_l)
    mrows.append({"init_rot_deg": e0[0], "init_trans_cm": 100 * e0[1], "final_rot_deg": e1[0], "final_trans_cm": 100 * e1[1],
                  "mi_init": r.mi_init, "mi_final": r.mi, "evaluations": r.evaluations, "runtime_s": tm.dt})
    print(mrows[-1])
res["targetless_mi"] = mrows
res["targetless_mi_summary"] = {
    "final_rot_deg_median": np.median([m["final_rot_deg"] for m in mrows]),
    "final_trans_cm_median": np.median([m["final_trans_cm"] for m in mrows]),
    "mi_at_ground_truth": mi_cost(T_c_l, P_l, refl, img, K),
}
print(res["targetless_mi_summary"])

# 3. Sensitivity: overlay displacement caused by extrinsic errors ----------------------------
front = transform_points(T_c_l, P_l)
front = front[(front[:, 2] > 0.5)]
uv0 = project(front, K)
inside = np.all((uv0 >= 0) & (uv0 < [640, 480]), axis=1)
front, uv0 = front[inside], uv0[inside]
srows = []
for rot in [0.1, 0.25, 0.5, 1.0, 2.0]:
    dT = make_T(exp_so3([0, np.deg2rad(rot), 0]), [0, 0, 0])
    srows.append({"error": f"{rot} deg yaw", "median_shift_px": np.median(np.linalg.norm(project(transform_points(dT, front), K) - uv0, axis=1))})
for tr in [0.01, 0.02, 0.05, 0.1]:
    dT = make_T(np.eye(3), [tr, 0, 0])
    srows.append({"error": f"{tr * 100:.0f} cm lateral", "median_shift_px": np.median(np.linalg.norm(project(transform_points(dT, front), K) - uv0, axis=1))})
res["overlay_sensitivity"] = srows
print(srows)
save_results("exp05_lidar_camera", res)

# Figures --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3))
nb = [r["boards"] for r in rows]
ax[0].plot(nb, [r["init_rot_deg_median"] for r in rows], "o--", label="closed-form init", color=SERIES[1])
ax[0].plot(nb, [r["refined_rot_deg_median"] for r in rows], "o-", label="LiDAR-only refinement", color=SERIES[0])
ax[0].plot(nb, [r["joint_rot_deg_median"] for r in rows], "o-", label="joint ML (camera + LiDAR)", color=SERIES[2])
plain_log(ax[0]); ax[0].set_xlabel("board poses"); ax[0].set_ylabel("median rotation error (deg)")
ax[0].set_title("Planar-target calibration: rotation")
ax[1].plot(nb, [r["init_trans_cm_median"] for r in rows], "o--", label="closed-form init", color=SERIES[1])
ax[1].plot(nb, [r["refined_trans_cm_median"] for r in rows], "o-", label="LiDAR-only refinement", color=SERIES[0])
ax[1].plot(nb, [r["joint_trans_cm_median"] for r in rows], "o-", label="joint ML (camera + LiDAR)", color=SERIES[2])
plain_log(ax[1]); ax[1].set_xlabel("board poses"); ax[1].set_ylabel("median translation error (cm)")
ax[1].set_title("Planar-target calibration: translation")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14))
savefig(fig, "exp05_target_based")

# Overlay before/after MI for trial 0
g = np.random.default_rng(900)
ax_r = g.normal(size=3); ax_r /= np.linalg.norm(ax_r)
ax_t = g.normal(size=3); ax_t /= np.linalg.norm(ax_t)
T_p = make_T(exp_so3(ax_r * np.deg2rad(2.0)), ax_t * 0.08) @ T_c_l
T_f = calibrate_mutual_information(P_l, refl, img, K, T_p).T_c_l
from omnical3d.lidar_camera_calibration.calibration import _bilinear

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), gridspec_kw={"width_ratios": [1.35, 1, 1]})
sub = np.random.default_rng(1).choice(len(P_l), 6000, replace=False)
# Panel 1: depth-coloured LiDAR overlay on a zoomed crop around the spheres (before vs after as two marker styles)
axs[0].imshow(img, cmap="gray"); axs[0].grid(False); axs[0].axis("off")
for T, col, lab in ((T_p, SERIES[1], "perturbed"), (T_f, SERIES[0], "after MI")):
    Pc = transform_points(T, P_l)
    # LiDAR depth edges: points whose range jumps relative to the next point in the scan line
    rng_ = np.linalg.norm(P_l, axis=1)
    edge = np.abs(np.diff(rng_, append=rng_[-1])) > 0.5
    m = edge & (Pc[:, 2] > 0.5)
    uv = project(Pc[m], K)
    axs[0].scatter(uv[:, 0], uv[:, 1], s=4, color=col, label=lab)
axs[0].set_xlim(200, 620); axs[0].set_ylim(400, 90); axs[0].legend(loc="lower left", markerscale=3, frameon=True, facecolor="white", framealpha=0.9)
axs[0].set_title("LiDAR depth-edge points on the image")
for a, T, title in ((axs[1], T_p, "Perturbed: intensity vs reflectivity"), (axs[2], T_f, "After MI calibration")):
    Pc = transform_points(T, P_l[sub])
    m = Pc[:, 2] > 0.5
    uv = project(Pc[m], K)
    ok = np.all((uv >= 0) & (uv < [639, 479]), axis=1)
    I = _bilinear(img, uv[ok]) / 255
    a.scatter(refl[sub][m][ok], I, s=2, alpha=0.25, color=SERIES[0])
    c = np.corrcoef(refl[sub][m][ok], I)[0, 1]
    a.set_title(f"{title}\nPearson r = {c:.2f}")
    a.set_xlabel("LiDAR reflectivity"); a.set_ylabel("image intensity"); a.set_xlim(0, 1); a.set_ylim(0, 1)
savefig(fig, "exp05_mi_overlay")
