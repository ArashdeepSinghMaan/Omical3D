"""Module 1 experiments: Zhang calibration vs OpenCV, noise and view-count sensitivity,
covariance vs Monte-Carlo spread, undistortion agreement."""
from _common import plain_log, SERIES, Timer, plt, save_results, savefig

import cv2
import numpy as np

from omnical3d.camera_calibration import calibrate_camera, undistort_maps
from omnical3d.geometry import pixels_to_normalized, project
from omnical3d.synthetic import DEFAULT_DIST, DEFAULT_K, IMAGE_SIZE, add_pixel_noise, checkerboard_points, random_board_views

board = checkerboard_points(7, 10, 0.03)
K, D = DEFAULT_K, DEFAULT_DIST
GT = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])


def make_data(rng, n_views, sigma):
    views = random_board_views(rng, board, n_views)
    img = [add_pixel_noise(rng, project(board, K, R, t, D), sigma) for R, t in views]
    return [board] * n_views, img


def run_cv(obj, img):
    rms, Kc, dc, _, _ = cv2.calibrateCamera([o.astype(np.float32) for o in obj], [i.astype(np.float32) for i in img], IMAGE_SIZE, None, None)
    return rms, Kc, dc.ravel()


results = {}

# 1. Agreement with OpenCV and accuracy vs. noise -------------------------------------------
noise_levels = [0.1, 0.25, 0.5, 1.0]
trials = 10
rows = []
for s in noise_levels:
    rng = np.random.default_rng(100 + int(s * 100))
    ours_err, cv_err, diff, t_ours, t_cv, rms_o = [], [], [], [], [], []
    for _ in range(trials):
        obj, img = make_data(rng, 15, s)
        with Timer() as tm:
            r = calibrate_camera(obj, img)
        t_ours.append(tm.dt)
        with Timer() as tm:
            rms_c, Kc, dc = run_cv(obj, img)
        t_cv.append(tm.dt)
        o = np.array([r.K[0, 0], r.K[1, 1], r.K[0, 2], r.K[1, 2]])
        c = np.array([Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]])
        ours_err.append(np.abs(o - GT))
        cv_err.append(np.abs(c - GT))
        diff.append(np.max(np.abs(o - c)))
        rms_o.append(r.rms)
    rows.append({
        "sigma_px": s,
        "ours_mean_abs_err_fx_fy_cx_cy": np.mean(ours_err, axis=0),
        "opencv_mean_abs_err_fx_fy_cx_cy": np.mean(cv_err, axis=0),
        "max_abs_diff_ours_vs_opencv_px": float(np.max(diff)),
        "mean_reproj_rms_px": float(np.mean(rms_o)),
        "runtime_ours_s": float(np.mean(t_ours)),
        "runtime_opencv_s": float(np.mean(t_cv)),
    })
    print(rows[-1])
results["noise_sweep"] = rows

# 2. Accuracy vs. number of views -----------------------------------------------------------
views_list = [3, 5, 8, 12, 20, 30]
vrows = []
for n in views_list:
    rng = np.random.default_rng(7 + n)
    errs = []
    for _ in range(trials):
        obj, img = make_data(rng, n, 0.5)
        r = calibrate_camera(obj, img)
        errs.append([abs(r.K[0, 0] - GT[0]), abs(r.K[0, 2] - GT[2]), abs(r.dist[0] - D[0])])
    errs = np.array(errs)
    vrows.append({"views": n, "fx_err_median": float(np.median(errs[:, 0])), "fx_err_p90": float(np.percentile(errs[:, 0], 90)),
                  "cx_err_median": float(np.median(errs[:, 1])), "k1_err_median": float(np.median(errs[:, 2]))})
    print(vrows[-1])
results["views_sweep"] = vrows

# 3. Linear (closed-form) initialisation vs. refined ----------------------------------------
rng = np.random.default_rng(3)
obj, img = make_data(rng, 15, 0.5)
r_lin = calibrate_camera(obj, img, refine=False)
r = calibrate_camera(obj, img)
results["init_vs_refined"] = {
    "closed_form_K": r_lin.K, "closed_form_rms_px": r_lin.rms, "refined_K": r.K, "refined_rms_px": r.rms,
    "refined_dist": r.dist, "gt_dist": D, "lm_iterations": r.iterations,
}

# 4. Predicted 1-sigma (covariance) vs. Monte-Carlo spread ----------------------------------
rng = np.random.default_rng(11)
views = random_board_views(rng, board, 15)
clean = [project(board, K, R, t, D) for R, t in views]
mc = []
pred = None
for k in range(60):
    img = [add_pixel_noise(rng, c, 0.5) for c in clean]
    rr = calibrate_camera([board] * 15, img)
    mc.append([rr.K[0, 0], rr.K[1, 1], rr.K[0, 2], rr.K[1, 2], *rr.dist])
    if pred is None:
        pred = rr.std_intrinsics
mc = np.array(mc)
results["covariance_check"] = {
    "params": ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"],
    "predicted_std": pred, "monte_carlo_std": mc.std(axis=0, ddof=1), "trials": 60,
}
print(results["covariance_check"])

# 5. Undistortion: points and maps vs OpenCV -------------------------------------------------
rng = np.random.default_rng(5)
uv = rng.uniform([0, 0], IMAGE_SIZE, size=(2000, 2))
ours = pixels_to_normalized(uv, K, D)
cvp = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
mx, my = undistort_maps(K, D, IMAGE_SIZE)
cmx, cmy = cv2.initUndistortRectifyMap(K, D, None, K, IMAGE_SIZE, cv2.CV_32FC1)
def redistort(x):
    return project(np.c_[x, np.ones(len(x))], K, dist=D)


results["undistortion"] = {
    "points_max_diff_vs_opencv_px": float(np.max(np.abs(ours - cvp)) * K[0, 0]),
    "roundtrip_max_err_ours_px": float(np.max(np.abs(redistort(ours) - uv))),
    "roundtrip_max_err_opencv_px": float(np.max(np.abs(redistort(cvp) - uv))),
    "note": "Re-distorting the undistorted points must give back the input pixels; "
            "OpenCV's undistortPoints stops after 5 fixed-point iterations by default.",
    "map_max_diff_px": float(max(np.max(np.abs(mx - cmx)), np.max(np.abs(my - cmy)))),
}
print(results["undistortion"])
save_results("exp01_camera_calibration", results)

# Figures -----------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].plot(noise_levels, [r["ours_mean_abs_err_fx_fy_cx_cy"][0] for r in rows], "o-", label="fx (OmniCal3D)")
ax[0].plot(noise_levels, [r["opencv_mean_abs_err_fx_fy_cx_cy"][0] for r in rows], "s--", label="fx (OpenCV)", color=SERIES[1])
ax[0].plot(noise_levels, [r["ours_mean_abs_err_fx_fy_cx_cy"][2] for r in rows], "o-", label="cx (OmniCal3D)", color=SERIES[2])
ax[0].set_xlabel("corner noise σ (px)"); ax[0].set_ylabel("mean |error| (px)")
ax[0].set_title("Intrinsic error vs corner noise, 15 views"); ax[0].legend()
ax[1].plot(views_list, [r["fx_err_median"] for r in vrows], "o-", label="fx median")
ax[1].plot(views_list, [r["fx_err_p90"] for r in vrows], "o--", label="fx 90th pct", color=SERIES[1])
ax[1].set_xlabel("number of views"); ax[1].set_ylabel("|fx error| (px)"); plain_log(ax[1])
ax[1].set_title("fx error vs number of views, σ=0.5 px"); ax[1].legend()
savefig(fig, "exp01_calibration_accuracy")
