"""Monocular VO + full bundle adjustment (ATE/RPE before and after), and SE(3) pose-graph loop
closure on a drifting odometry chain."""
from _common import SERIES, Timer, plt, save_results, savefig

import numpy as np

from omnical3d.geometry import exp_se3, inv_T, make_T, rot_z
from omnical3d.optimization import Edge, optimize_pose_graph
from omnical3d.visual_slam import align_sim3, ate_rmse, make_sequence, rpe, run_full_ba, run_vo

res = {}

# 1. VO + BA under different pixel noise ---------------------------------------------------------
rows = []
keep = None
for noise in [0.5, 1.0]:
    rng = np.random.default_rng(int(noise * 10))
    seq = make_sequence(rng, n_frames=60, noise_px=noise, outlier_ratio=0.05)
    with Timer() as tv:
        vo = run_vo(seq, rng)
    est_vo = np.array([inv_T(T) for T in vo.T_c_w])
    with Timer() as tb:
        ba = run_full_ba(seq, vo)
    est_ba = np.array([inv_T(T) for T in ba.poses])
    # Inlier reprojection RMSE (excluding the injected 5% gross mismatches)
    from omnical3d.geometry import project
    errs = []
    ids_sorted = sorted(vo.points)
    pidx = {i: k for k, i in enumerate(ids_sorted)}
    for f, (ids, z) in enumerate(seq.obs):
        for i, zz in zip(ids, z):
            if int(i) in pidx:
                e = np.linalg.norm(project(ba.points[pidx[int(i)]][None], seq.K, ba.poses[f][:3, :3], ba.poses[f][:3, 3])[0] - zz)
                errs.append(e)
    errs = np.array(errs)
    r_vo, r_ba = rpe(est_vo, seq.T_w_c), rpe(est_ba, seq.T_w_c)
    traj_len = float(np.sum(np.linalg.norm(np.diff(seq.T_w_c[:, :3, 3], axis=0), axis=1)))
    rows.append({"pixel_noise": noise, "frames": len(seq.obs), "landmarks_mapped": len(vo.points), "trajectory_length_m": traj_len,
                 "ATE_vo_m": ate_rmse(est_vo, seq.T_w_c), "ATE_ba_m": ate_rmse(est_ba, seq.T_w_c),
                 "RPE_rot_vo_deg": r_vo[0], "RPE_rot_ba_deg": r_ba[0], "RPE_trans_vo_m": r_vo[1], "RPE_trans_ba_m": r_ba[1],
                 "BA_inlier_reproj_rmse_px": float(np.sqrt(np.mean(errs[errs < 5] ** 2))),
                 "BA_iterations": ba.iterations, "vo_runtime_s": tv.dt, "ba_runtime_s": tb.dt})
    print(rows[-1])
    if keep is None:
        keep = (seq, est_vo, est_ba)
res["vo_ba"] = rows

# 2. Pose-graph loop closure -----------------------------------------------------------------------
N = 100
gt = np.array([make_T(rot_z(2 * np.pi * i / N), [6 * np.cos(2 * np.pi * i / N), 4 * np.sin(2 * np.pi * i / N), 0.3 * np.sin(4 * np.pi * i / N)]) for i in range(N)])
prow = []
pg_keep = None
for sig_r_deg in [0.25, 0.5, 1.0]:
    rng = np.random.default_rng(int(sig_r_deg * 100))
    sig_t, sig_r = 0.02, np.deg2rad(sig_r_deg)
    Lsq = np.diag([1 / sig_t] * 3 + [1 / sig_r] * 3)
    edges = []
    for i in range(N - 1):
        Z = exp_se3(np.r_[rng.normal(scale=sig_t, size=3), rng.normal(scale=sig_r, size=3)]) @ inv_T(gt[i]) @ gt[i + 1]
        edges.append(Edge(i, i + 1, Z, Lsq))
    init = [gt[0]]
    for e in edges:
        init.append(init[-1] @ e.Z)
    init = np.array(init)
    Zl = exp_se3(np.r_[rng.normal(scale=sig_t, size=3), rng.normal(scale=sig_r, size=3)]) @ inv_T(gt[N - 1]) @ gt[0]
    with Timer() as tm:
        out = optimize_pose_graph(init, edges + [Edge(N - 1, 0, Zl, Lsq)])
    err = lambda P: float(np.sqrt(np.mean(np.sum((P[:, :3, 3] - gt[:, :3, 3]) ** 2, 1))))
    prow.append({"odometry_rot_noise_deg": sig_r_deg, "odometry_trans_noise_m": sig_t, "position_rmse_before_m": err(init),
                 "position_rmse_after_m": err(out.poses), "end_point_drift_before_m": float(np.linalg.norm(init[-1, :3, 3] - gt[-1, :3, 3])),
                 "chi2_before": out.chi2_init, "chi2_after": out.chi2, "dof": 6, "iterations": out.iterations, "runtime_s": tm.dt})
    print(prow[-1])
    if sig_r_deg == 0.5:
        pg_keep = (init, out.poses)
res["pose_graph"] = prow
save_results("exp09_visual_slam", res)

seq, est_vo, est_ba = keep
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
_, _, _, a_vo = align_sim3(est_vo[:, :3, 3], seq.T_w_c[:, :3, 3])
_, _, _, a_ba = align_sim3(est_ba[:, :3, 3], seq.T_w_c[:, :3, 3])
ax[0].plot(seq.T_w_c[:, 0, 3], seq.T_w_c[:, 2, 3], color="#666666", lw=4, alpha=0.35, label="ground truth")
ax[0].plot(a_vo[:, 0], a_vo[:, 2], color=SERIES[1], label=f"VO (ATE {rows[0]['ATE_vo_m'] * 1000:.0f} mm)")
ax[0].plot(a_ba[:, 0], a_ba[:, 2], "--", color=SERIES[0], label=f"VO + BA (ATE {rows[0]['ATE_ba_m'] * 1000:.1f} mm)")
ax[0].set_aspect("equal"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("z (m)"); ax[0].set_title("Monocular VO, 60 frames, Sim(3)-aligned"); ax[0].legend(fontsize=7)
init, opt = pg_keep
ax[1].plot(gt[:, 0, 3], gt[:, 1, 3], color="#666666", lw=4, alpha=0.35, label="ground truth")
ax[1].plot(init[:, 0, 3], init[:, 1, 3], color=SERIES[1], label="odometry (drift)")
ax[1].plot(opt[:, 0, 3], opt[:, 1, 3], "--", color=SERIES[0], label="after loop closure")
ax[1].set_aspect("equal"); ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("y (m)"); ax[1].set_title("Pose graph, 100 nodes, σr=0.5°/step"); ax[1].legend(fontsize=7)
savefig(fig, "exp09_trajectories")
