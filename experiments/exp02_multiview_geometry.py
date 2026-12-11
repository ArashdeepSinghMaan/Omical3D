"""Module 2 experiments: F estimation (raw vs normalised 8-point vs OpenCV), 5-point RANSAC
relative pose vs OpenCV under outliers, triangulation accuracy, and an epipolar-line figure."""
from _common import plain_log, SERIES, Timer, plt, save_results, savefig

import cv2
import numpy as np

from omnical3d.geometry import make_K, pixels_to_normalized, project, rotation_error_deg
from omnical3d.multiview_geometry import (
    eight_point, epipolar_lines, five_point, ransac_essential, recover_pose, refine_points,
    symmetric_epipolar_distance, triangulate_linear,
)
from omnical3d.synthetic import two_view_scene

K = make_K(800, 800, 640, 360)
P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])


def scene(rng, n=150):
    X, R, t = two_view_scene(rng, n, baseline=0.6)
    x1 = project(X, K)
    x2 = project(X, K, R, t)
    return X, R, t, x1, x2


def tdir_err(t_est, t_gt):
    c = abs(t_est @ t_gt) / (np.linalg.norm(t_est) * np.linalg.norm(t_gt))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


res = {}

# 1. Fundamental matrix: raw vs Hartley-normalised 8-point vs OpenCV FM_8POINT ---------------
rows = []
for s in [0.0, 0.25, 0.5, 1.0, 2.0]:
    rng = np.random.default_rng(int(s * 100) + 1)
    e_raw, e_norm, e_cv = [], [], []
    for _ in range(50):
        X, R, t, x1, x2 = scene(rng)
        n1, n2 = x1 + rng.normal(scale=s, size=x1.shape), x2 + rng.normal(scale=s, size=x2.shape)
        # error measured on the *noise-free* correspondences
        e_raw.append(np.mean(symmetric_epipolar_distance(eight_point(n1, n2, normalize=False), x1, x2)))
        e_norm.append(np.mean(symmetric_epipolar_distance(eight_point(n1, n2), x1, x2)))
        Fc, _ = cv2.findFundamentalMat(n1, n2, cv2.FM_8POINT)
        e_cv.append(np.mean(symmetric_epipolar_distance(Fc, x1, x2)))
    rows.append({"sigma_px": s, "raw_8pt_px": float(np.median(e_raw)), "normalized_8pt_px": float(np.median(e_norm)),
                 "opencv_8pt_px": float(np.median(e_cv))})
    print(rows[-1])
res["fundamental_noise_sweep"] = rows

# 2. Five-point solver correctness (noise-free) and speed -----------------------------------
rng = np.random.default_rng(2)
X, R, t, x1, x2 = scene(rng)
n1, n2 = pixels_to_normalized(x1, K), pixels_to_normalized(x2, K)
hits, nsols = 0, []
with Timer() as tm:
    for _ in range(300):
        i = rng.choice(len(X), 5, replace=False)
        Es = five_point(n1[i], n2[i])
        nsols.append(len(Es))
        best = min([rotation_error_deg(recover_pose(E, n1, n2)[0], R) for E in Es] + [180])
        hits += best < 1e-3  # arccos resolution floor is ~1e-6 deg
res["five_point_noise_free"] = {"trials": 300, "exact_recovery_rate": hits / 300, "mean_real_solutions": float(np.mean(nsols)),
                                "ms_per_solve_incl_pose": tm.dt / 300 * 1000}
print(res["five_point_noise_free"])

# 3. RANSAC relative pose vs outlier ratio (ours: 5-pt RANSAC; OpenCV: findEssentialMat RANSAC)
rows = []
for outl in [0.0, 0.2, 0.4, 0.6]:
    rng = np.random.default_rng(int(outl * 10) + 30)
    ro, to, rc, tc, tt_o, tt_c = [], [], [], [], [], []
    for _ in range(20):
        X, R, t, x1, x2 = scene(rng, 300)
        x1n, x2n = x1 + rng.normal(scale=0.5, size=x1.shape), x2 + rng.normal(scale=0.5, size=x2.shape)
        m = rng.random(len(X)) < outl
        x2n[m] = rng.uniform([0, 0], [1280, 720], size=(m.sum(), 2))
        a, b = pixels_to_normalized(x1n, K), pixels_to_normalized(x2n, K)
        with Timer() as tm:
            r = ransac_essential(a, b, rng, threshold=1.0 / 800, max_iter=1000)
            Re, te, _ = recover_pose(r.model, a[r.inliers], b[r.inliers])
        tt_o.append(tm.dt)
        ro.append(rotation_error_deg(Re, R)); to.append(tdir_err(te, t))
        with Timer() as tm:
            E, mask = cv2.findEssentialMat(x1n, x2n, K, cv2.RANSAC, 0.999, 1.0)
            _, Rc, tcv, _ = cv2.recoverPose(E[:3], x1n, x2n, K, mask=mask)
        tt_c.append(tm.dt)
        rc.append(rotation_error_deg(Rc, R)); tc.append(tdir_err(tcv.ravel(), t))
    rows.append({"outlier_ratio": outl, "ours_rot_err_deg_median": np.median(ro), "ours_tdir_err_deg_median": np.median(to),
                 "opencv_rot_err_deg_median": np.median(rc), "opencv_tdir_err_deg_median": np.median(tc),
                 "ours_runtime_s": np.mean(tt_o), "opencv_runtime_s": np.mean(tt_c)})
    print(rows[-1])
res["relative_pose_outliers"] = rows

# 4. Triangulation: linear DLT vs nonlinear refinement vs OpenCV --------------------------------
rows = []
for s in [0.25, 0.5, 1.0, 2.0]:
    rng = np.random.default_rng(int(s * 10) + 50)
    X, R, t, x1, x2 = scene(rng, 500)
    P1 = K @ np.hstack([R, t.reshape(3, 1)])
    n1, n2 = x1 + rng.normal(scale=s, size=x1.shape), x2 + rng.normal(scale=s, size=x2.shape)
    Xl = triangulate_linear(P0, P1, n1, n2)
    Xr = refine_points([P0, P1], [n1, n2], Xl)
    Xh = cv2.triangulatePoints(P0, P1, n1.T, n2.T)
    Xc = (Xh[:3] / Xh[3]).T
    rp = lambda Y: float(np.sqrt(np.mean(np.r_[np.sum((project(Y, K) - n1) ** 2, 1), np.sum((project(Y, K, R, t) - n2) ** 2, 1)])))
    rows.append({"sigma_px": s, "linear_3d_rmse_m": np.sqrt(np.mean(np.sum((Xl - X) ** 2, 1))),
                 "refined_3d_rmse_m": np.sqrt(np.mean(np.sum((Xr - X) ** 2, 1))),
                 "opencv_3d_rmse_m": np.sqrt(np.mean(np.sum((Xc - X) ** 2, 1))),
                 "linear_reproj_rmse_px": rp(Xl), "refined_reproj_rmse_px": rp(Xr), "opencv_reproj_rmse_px": rp(Xc)})
    print(rows[-1])
res["triangulation"] = rows
save_results("exp02_multiview_geometry", res)

# Figures -------------------------------------------------------------------------------------
fs = res["fundamental_noise_sweep"]
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
sig = [r["sigma_px"] for r in fs][1:]
ax[0].plot(sig, [r["raw_8pt_px"] for r in fs][1:], "o-", label="raw 8-point")
ax[0].plot(sig, [r["normalized_8pt_px"] for r in fs][1:], "o-", label="normalised 8-point (ours)")
ax[0].plot(sig, [r["opencv_8pt_px"] for r in fs][1:], "s--", label="OpenCV FM_8POINT", color=SERIES[2])
plain_log(ax[0]); ax[0].set_xlabel("pixel noise σ (px)"); ax[0].set_ylabel("median epipolar distance (px)")
ax[0].set_title("F accuracy on noise-free points"); ax[0].legend()
ro = res["relative_pose_outliers"]
o = [r["outlier_ratio"] * 100 for r in ro]
ax[1].plot(o, [r["ours_rot_err_deg_median"] for r in ro], "o-", label="5-pt RANSAC (ours)")
ax[1].plot(o, [r["opencv_rot_err_deg_median"] for r in ro], "s--", label="OpenCV findEssentialMat", color=SERIES[1])
ax[1].set_xlabel("outliers (%)"); ax[1].set_ylabel("median rotation error (deg)")
ax[1].set_title("Relative pose under outliers, σ=0.5 px"); ax[1].legend()
savefig(fig, "exp02_multiview")

# Epipolar-line figure on a rendered stereo-like pair
from omnical3d.geometry import exp_so3, inv_T, make_T
from omnical3d.synthetic.render import Scene, render

rng = np.random.default_rng(0)
sc = Scene.default(rng)
Kr = make_K(500, 500, 320, 240)
T2 = make_T(exp_so3([0.0, -0.12, 0.02]), [0.6, 0.05, 0.1])
I1, D1 = render(sc, Kr, np.eye(4), (640, 480))
I2, _ = render(sc, Kr, T2, (640, 480))
uv = np.stack([rng.uniform(60, 580, 8), rng.uniform(60, 420, 8)], 1)
Xc = np.c_[(uv - Kr[:2, 2]) / Kr[0, 0], np.ones(8)] * D1[uv[:, 1].astype(int), uv[:, 0].astype(int)][:, None]
T21 = inv_T(T2)
uv2 = project(Xc, Kr, T21[:3, :3], T21[:3, 3])
# estimate F from rendered depth correspondences (dense, exact) to draw lines
vv, uu = np.mgrid[20:460:20, 20:620:20]
m = np.isfinite(D1[vv, uu])
P = np.c_[(np.c_[uu[m], vv[m]] - Kr[:2, 2]) / Kr[0, 0], np.ones(m.sum())] * D1[vv[m], uu[m]][:, None]
F = eight_point(np.c_[uu[m], vv[m]].astype(float), project(P, Kr, T21[:3, :3], T21[:3, 3]))
L = epipolar_lines(F, uv, which=2)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
for a, im in zip(ax, (I1, I2)):
    a.imshow(im, cmap="gray"); a.axis("off"); a.grid(False)
for k in range(8):  # one fixed palette slot per point, no cycling
    c = SERIES[k]
    ax[0].plot(*uv[k], "o", color=c, mec="white", mew=1.5, ms=7)
    xs = np.array([0, 639])
    ax[1].plot(xs, -(L[k, 0] * xs + L[k, 2]) / L[k, 1], color=c, lw=1.5)
    ax[1].plot(*uv2[k], "o", color=c, mec="white", mew=1.5, ms=7)
ax[0].set_title("View 1: sampled points"); ax[1].set_title("View 2: epipolar lines pass through true matches")
ax[1].set_xlim(0, 639); ax[1].set_ylim(479, 0)
savefig(fig, "exp02_epipolar_lines")
