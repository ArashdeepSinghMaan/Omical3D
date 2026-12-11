"""PnP accuracy vs noise and point count (ours vs OpenCV), RANSAC-PnP under outliers, and the
robotic object-localisation pipeline: RGB-D keypoints -> 6D pose -> robot base frame (ADD)."""
from _common import SERIES, Timer, plt, save_results, savefig

import cv2
import numpy as np

from omnical3d.geometry import backproject, exp_so3, inv_T, make_T, pose_error, project, random_rotation, transform_points
from omnical3d.pointcloud import kabsch
from omnical3d.pose_estimation import add_metric, epnp, model_diameter, pnp_dlt, refine_pose_gn, solve_pnp, solve_pnp_ransac
from omnical3d.synthetic import DEFAULT_K as K

res = {}

def scene(rng, n):
    X = rng.uniform(-0.15, 0.15, (n, 3))
    R = random_rotation(rng)
    t = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1), rng.uniform(0.8, 1.5)])
    return X, R, t

def cv_pose(X, uv, flag):
    ok, rv, tv = cv2.solvePnP(X, uv, K, None, flags=flag)
    return make_T(exp_so3(rv.ravel()), tv.ravel())

# 1. Noise sweep --------------------------------------------------------------------------------
methods = {
    "DLT (ours)": lambda X, uv: make_T(*pnp_dlt(X, uv, K)),
    "EPnP (ours)": lambda X, uv: make_T(*epnp(X, uv, K)),
    "EPnP + GN (ours)": lambda X, uv: make_T(*solve_pnp(X, uv, K, method="epnp")),
    "OpenCV EPnP": lambda X, uv: cv_pose(X, uv, cv2.SOLVEPNP_EPNP),
    "OpenCV ITERATIVE": lambda X, uv: cv_pose(X, uv, cv2.SOLVEPNP_ITERATIVE),
}
rows = []
for s in [0.0, 0.5, 1.0, 2.0, 4.0]:
    errs = {m: [] for m in methods}
    times = {m: [] for m in methods}
    for k in range(100):
        rng = np.random.default_rng(int(s * 10) * 1000 + k)
        X, R, t = scene(rng, 20)
        uv = project(X, K, R, t) + rng.normal(scale=s, size=(20, 2))
        for m, f in methods.items():
            with Timer() as tm:
                T = f(X, uv)
            times[m].append(tm.dt)
            errs[m].append(pose_error(T, make_T(R, t)))
    row = {"sigma_px": s}
    for m in methods:
        e = np.array(errs[m])
        row[m] = {"rot_deg_median": np.median(e[:, 0]), "trans_mm_median": 1000 * np.median(e[:, 1]),
                  "ms": 1000 * np.median(times[m])}
    rows.append(row)
    print(s, {m: round(row[m]["rot_deg_median"], 4) for m in methods})
res["noise_sweep_n20"] = rows

# 2. Point-count sweep at 1 px ---------------------------------------------------------------
crow = []
for n in [6, 10, 20, 50, 100, 200]:
    errs = {m: [] for m in ["EPnP (ours)", "EPnP + GN (ours)", "OpenCV EPnP", "OpenCV ITERATIVE"]}
    for k in range(100):
        rng = np.random.default_rng(n * 1000 + k)
        X, R, t = scene(rng, n)
        uv = project(X, K, R, t) + rng.normal(scale=1.0, size=(n, 2))
        for m in errs:
            errs[m].append(pose_error(methods[m](X, uv), make_T(R, t))[0])
    crow.append({"n_points": n, **{m: np.median(v) for m, v in errs.items()}})
    print(crow[-1])
res["points_sweep_1px"] = crow

# 3. RANSAC-PnP under outliers ---------------------------------------------------------------
orow = []
for outl in [0.1, 0.3, 0.5, 0.7]:
    eo, ec, to, tc = [], [], [], []
    for k in range(30):
        rng = np.random.default_rng(int(outl * 100) * 100 + k)
        X, R, t = scene(rng, 150)
        uv = project(X, K, R, t) + rng.normal(scale=1.0, size=(150, 2))
        m = rng.random(150) < outl
        uv[m] = rng.uniform([0, 0], [1280, 720], size=(m.sum(), 2))
        with Timer() as tm:
            Re, te, inl, _ = solve_pnp_ransac(X, uv, K, rng, threshold_px=4.0, max_iter=2000)
        to.append(tm.dt)
        eo.append(pose_error(make_T(Re, te), make_T(R, t)) if Re is not None else (180.0, np.inf))
        with Timer() as tm:
            ok, rv, tv, _ = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=2000, reprojectionError=4.0)
        tc.append(tm.dt)
        ec.append(pose_error(make_T(exp_so3(rv.ravel()), tv.ravel()), make_T(R, t)) if ok else (180.0, np.inf))
    eo, ec = np.array(eo), np.array(ec)
    orow.append({"outlier_ratio": outl, "ours_rot_deg_median": np.median(eo[:, 0]), "ours_trans_mm_median": 1000 * np.median(eo[:, 1]),
                 "ours_success_rate": float(np.mean(eo[:, 0] < 1)), "opencv_rot_deg_median": np.median(ec[:, 0]),
                 "opencv_trans_mm_median": 1000 * np.median(ec[:, 1]), "opencv_success_rate": float(np.mean(ec[:, 0] < 1)),
                 "ours_ms": 1000 * np.median(to), "opencv_ms": 1000 * np.median(tc)})
    print(orow[-1])
res["ransac_outliers"] = orow

# 4. Robotic object localisation pipeline ------------------------------------------------------
# Object: a 20x12x8 cm box with 16 distinctive keypoints (corners + face centres + edge midpoints).
sx, sy, sz = 0.10, 0.06, 0.04
corners = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
faces = np.array([[sx, 0, 0], [-sx, 0, 0], [0, sy, 0], [0, -sy, 0], [0, 0, sz], [0, 0, -sz]])
mids = np.array([[0, sy, sz], [0, -sy, sz]])
kp_model = np.vstack([corners, faces, mids])
g = np.random.default_rng(3)
model_cloud = np.c_[g.uniform(-sx, sx, 3000), g.uniform(-sy, sy, 3000), g.uniform(-sz, sz, 3000)]
diam = model_diameter(np.vstack([corners]))
T_b_c = make_T(exp_so3([2.4, 0.0, 0.0]), [0.6, 0.0, 0.9])  # camera above the table looking down (from hand-eye)
prow = []
for depth_sigma in [0.001, 0.003, 0.006]:
    add_rgbd, add_pnp, add_fused = [], [], []
    for k in range(100):
        rng = np.random.default_rng(int(depth_sigma * 1e4) * 1000 + k)
        T_b_o = make_T(exp_so3([0, 0, rng.uniform(-np.pi, np.pi)]) @ exp_so3(rng.normal(scale=0.2, size=3)),
                       [rng.uniform(0.4, 0.8), rng.uniform(-0.2, 0.2), 0.05])
        T_c_o = inv_T(T_b_c) @ T_b_o
        Xc = transform_points(T_c_o, kp_model)
        visible = Xc[:, 2] > 0
        uv = project(Xc, K) + rng.normal(scale=1.0, size=(len(Xc), 2))  # 2D keypoint detector noise
        z = Xc[:, 2] + rng.normal(scale=depth_sigma, size=len(Xc))  # depth sensor noise
        P = backproject(uv, z, K)  # depth back-projection -> 3D keypoints
        T_rgbd = kabsch(kp_model, P)  # registration-based 6D pose
        T_pnp = make_T(*solve_pnp(kp_model, uv, K))  # image-only pose

        T_fused = make_T(*refine_pose_gn(kp_model, uv, K, T_rgbd[:3, :3], T_rgbd[:3, 3]))
        for lst, T in ((add_rgbd, T_rgbd), (add_pnp, T_pnp), (add_fused, T_fused)):
            lst.append(add_metric(T_b_c @ T, T_b_o, model_cloud))  # error measured in the robot base frame
    to_mm = lambda a: 1000 * np.median(a)
    prow.append({"depth_sigma_mm": depth_sigma * 1000, "ADD_mm_rgbd_kabsch": to_mm(add_rgbd), "ADD_mm_pnp": to_mm(add_pnp),
                 "ADD_mm_rgbd_init_pnp_refine": to_mm(add_fused),
                 "ADD_0.1d_accuracy_rgbd": float(np.mean(np.array(add_rgbd) < 0.1 * diam)),
                 "ADD_0.1d_accuracy_pnp": float(np.mean(np.array(add_pnp) < 0.1 * diam)), "object_diameter_mm": 1000 * diam})
    print(prow[-1])
res["object_localisation_pipeline"] = prow
save_results("exp07_pose_estimation", res)

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3))
sig = [r["sigma_px"] for r in rows][1:]
for k, m in enumerate(methods):
    ax[0].plot(sig, [r[m]["rot_deg_median"] for r in rows][1:], "o-" if "ours" in m else "s--", color=SERIES[k], label=m)
ax[0].set_xlabel("pixel noise σ (px)"); ax[0].set_ylabel("median rotation error (deg)"); ax[0].set_title("PnP, 20 points, 100 trials"); ax[0].legend(fontsize=7)
o = [r["outlier_ratio"] * 100 for r in orow]
ax[1].plot(o, [r["ours_rot_deg_median"] for r in orow], "o-", label="RANSAC-EPnP + GN (ours)")
ax[1].plot(o, [r["opencv_rot_deg_median"] for r in orow], "s--", color=SERIES[1], label="OpenCV solvePnPRansac")
ax[1].set_xlabel("outliers (%)"); ax[1].set_ylabel("median rotation error (deg)"); ax[1].set_title("RANSAC-PnP, 150 points, σ=1 px"); ax[1].legend(fontsize=7)
savefig(fig, "exp07_pnp")
