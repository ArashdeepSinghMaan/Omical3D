"""Module 3 experiments: BM / SGM (NumPy and C++) vs OpenCV on a rendered pair with exact
ground truth, rectification of a non-parallel rig vs OpenCV, and depth error vs baseline."""
from _common import SERIES, Timer, plt, save_results, savefig

import cv2
import numpy as np

from omnical3d.geometry import exp_so3, inv_T, make_K, make_T, project
from omnical3d.stereo_vision import (
    block_matching, depth_uncertainty, disparity_metrics, disparity_to_depth, rectify_maps, sgm, stereo_rectify,
)
from omnical3d.synthetic.render import Scene, render

rng = np.random.default_rng(0)
scene = Scene.default(rng)
K = make_K(500, 500, 320, 240)
size = (640, 480)
res = {}

# 1. Matcher comparison on a rectified pair -------------------------------------------------
B = 0.2
L, depth = render(scene, K, np.eye(4), size)
R, _ = render(scene, K, make_T(np.eye(3), [B, 0, 0]), size)
gt = 500 * B / depth
gt[~np.isfinite(gt)] = 0
mask = np.zeros_like(gt, bool)
mask[:, 64:] = True  # ignore the left band where matches fall outside the right image
methods = {
    "BM (ours, SAD 9x9)": lambda: block_matching(L, R, 64, 9),
    "SGM (ours, NumPy, 8 paths)": lambda: sgm(L, R, 64, use_cpp=False),
    "SGM (ours, C++ aggregation)": lambda: sgm(L, R, 64, use_cpp=True),
    "OpenCV StereoBM": lambda: cv2.StereoBM_create(64, 9).compute(L, R).astype(np.float32) / 16,
    "OpenCV StereoSGBM (HH)": lambda: cv2.StereoSGBM_create(0, 64, 5, P1=8 * 25, P2=32 * 25, uniquenessRatio=5,
                                                            mode=cv2.STEREO_SGBM_MODE_HH).compute(L, R).astype(np.float32) / 16,
}
rows, disps = [], {}
for name, fn in methods.items():
    with Timer() as tm:
        d = fn()
    d = np.where(d < 0, -1, d)
    m1 = disparity_metrics(d, gt, mask, 1.0)
    m2 = disparity_metrics(d, gt, mask, 2.0)
    Zh = disparity_to_depth(np.where(d > 0, d, 0), 500, B)
    valid = (d > 0) & mask & (gt > 0)
    rows.append({"method": name, "bad1": m1["bad_ratio"], "bad2": m2["bad_ratio"], "epe_valid_px": m2["epe_valid"],
                 "density": m2["density"], "depth_abs_rel": float(np.median(np.abs(Zh[valid] - depth[valid]) / depth[valid])),
                 "runtime_s": tm.dt})
    disps[name] = d
    print(rows[-1])
res["matchers"] = rows

# 2. Rectification of a verged rig vs OpenCV stereoRectify -----------------------------------
R12 = exp_so3([0.03, -0.12, 0.02])  # right camera rotated ~7 deg, slightly displaced
T_w_2 = make_T(R12.T, [0.25, 0.02, 0.03])
T21 = inv_T(T_w_2)
L2, Ld = render(scene, K, np.eye(4), size)
R2, _ = render(scene, K, T_w_2, size)
rect = stereo_rectify(K, K, T21[:3, :3], T21[:3, 3])
m1x, m1y = rectify_maps(K, None, rect.R1, rect.P1, size)
m2x, m2y = rectify_maps(K, None, rect.R2, rect.P2, size)
Lr = cv2.remap(L2, m1x, m1y, cv2.INTER_LINEAR)
Rr = cv2.remap(R2, m2x, m2y, cv2.INTER_LINEAR)
# vertical misalignment of exact correspondences after rectification
vv, uu = np.mgrid[30:450:15, 30:610:15]
ok = np.isfinite(Ld[vv, uu])
X = np.c_[(np.c_[uu[ok], vv[ok]] - K[:2, 2]) / 500, np.ones(ok.sum())] * Ld[vv[ok], uu[ok]][:, None]
# Exact correspondences mapped into each rectified camera: rows must coincide.
X2 = X @ T21[:3, :3].T + T21[:3, 3]
y_ours = np.abs(project(X @ rect.R1.T, rect.P1[:, :3])[:, 1] - project(X2 @ rect.R2.T, rect.P2[:, :3])[:, 1])
Rc1, Rc2, Pc1, Pc2, Qc, _, _ = cv2.stereoRectify(K, np.zeros(5), K, np.zeros(5), size, T21[:3, :3].copy(),
                                                 T21[:3, 3].reshape(3, 1).copy(), alpha=-1, flags=0)
y_cv = np.abs(project(X @ Rc1.T, Pc1[:, :3])[:, 1] - project(X2 @ Rc2.T, Pc2[:, :3])[:, 1])
res["rectification"] = {
    "vertical_error_ours_px_max": float(np.max(y_ours)),
    "vertical_error_opencv_px_max": float(np.max(y_cv)),
    "rotation_between_rectified_frames_ours_vs_opencv_deg": float(np.degrees(np.arccos(np.clip((np.trace(rect.R1 @ Rc1.T) - 1) / 2, -1, 1)))),
    "baseline_m": rect.baseline,
}
print(res["rectification"])
d_rect = sgm(Lr, Rr, 64)
fx_r = rect.P1[0, 0]

# 3. Depth error vs depth for three baselines (theory: sigma_Z = Z^2 sigma_d / (f B)) ---------
brows = []
for Bk in [0.1, 0.2, 0.4]:
    Rk, _ = render(scene, K, make_T(np.eye(3), [Bk, 0, 0]), size)
    dk = sgm(L, Rk, 96 if Bk > 0.3 else 64)
    Zk = disparity_to_depth(np.where(dk > 0, dk, 0), 500, Bk)
    valid = (dk > 0) & np.isfinite(depth) & (np.arange(size[0])[None, :] > 96)
    err = Zk[valid] - depth[valid]
    gtd = 500 * Bk / depth[valid]
    inl = np.abs(dk[valid] - gtd) < 2  # exclude gross mismatches from the precision curve
    sigma_d = float(np.std(dk[valid][inl] - gtd[inl]))
    bins = np.arange(3, 10, 1.0)
    curve = []
    for lo in bins:
        sel = inl & (depth[valid] >= lo) & (depth[valid] < lo + 1)
        if sel.sum() > 200:
            curve.append({"depth_m": lo + 0.5, "rmse_m": float(np.sqrt(np.mean(err[sel] ** 2))),
                          "theory_m": float(depth_uncertainty(lo + 0.5, 500, Bk, sigma_d))})
    brows.append({"baseline_m": Bk, "disparity_std_px": sigma_d, "curve": curve})
    print(Bk, sigma_d, curve[:2])
res["baseline_sweep"] = brows
save_results("exp03_stereo", res)

# Figures --------------------------------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(10, 5.2))
shows = [("Left image", L, "gray"), ("Ground-truth disparity", np.where(gt > 0, gt, np.nan), "magma")]
for name in ["BM (ours, SAD 9x9)", "SGM (ours, C++ aggregation)", "OpenCV StereoSGBM (HH)"]:
    shows.append((name, np.where(disps[name] > 0, disps[name], np.nan), "magma"))
shows.append(("Verged rig, our rectification + SGM\n(B=0.25 m, own colour scale)", np.where(d_rect > 0, d_rect, np.nan), "magma_auto"))
for a, (t, im, cm) in zip(ax.ravel(), shows):
    fixed = cm == "magma"
    a.imshow(im, cmap=cm.replace("_auto", ""), vmin=8 if fixed else None, vmax=36 if fixed else None)
    a.set_title(t); a.axis("off"); a.grid(False)
fig.suptitle("Disparity maps (invalid = white); colour scale 8–36 px except last panel", color="#666666", fontsize=9)
savefig(fig, "exp03_disparity_maps")

fig, ax = plt.subplots(figsize=(5, 3.2))
for k, b in enumerate(brows):
    dz = [c["depth_m"] for c in b["curve"]]
    ax.plot(dz, [c["rmse_m"] * 100 for c in b["curve"]], "o-", color=SERIES[k], label=f"B = {b['baseline_m']} m measured")
    ax.plot(dz, [c["theory_m"] * 100 for c in b["curve"]], "--", color=SERIES[k], lw=1.2)
ax.set_xlabel("depth Z (m)"); ax.set_ylabel("depth RMSE (cm)")
ax.set_title("SGM depth error vs depth (dashed: Z²σd/(fB))"); ax.legend()
savefig(fig, "exp03_depth_vs_baseline")
