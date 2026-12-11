"""Hand-eye calibration: four classical solvers + nonlinear refinement vs measurement noise,
number of robot stations and rotational motion diversity; eye-in-hand and eye-to-hand."""
from _common import SERIES, plt, save_results, savefig

import zlib

import numpy as np

from omnical3d.geometry import exp_so3, inv_T, make_T, pose_error, random_rotation
from omnical3d.hand_eye_calibration import METHODS, calibrate_hand_eye

X_gt = make_T(exp_so3([0.1, -0.2, 1.4]), [0.05, -0.03, 0.11])  # T_g_c
T_b_t = make_T(exp_so3([0.0, 3.0, 0.1]), [0.8, 0.1, 0.0])
NAMES = {"tsai_lenz": "Tsai-Lenz", "park_martin": "Park-Martin", "horaud": "Horaud", "daniilidis": "Daniilidis", "refined": "Park-Martin + LM"}


def stations(rng, n, max_rot_deg=35.0, sig_r_deg=0.1, sig_t=0.001, eye_to_hand=False):
    Tbg, Tct = [], []
    for _ in range(n):
        G = make_T(random_rotation(rng, np.deg2rad(max_rot_deg)) @ exp_so3([0, np.pi, 0]), [0.5, 0, 0.5] + rng.uniform(-0.15, 0.15, 3))
        if eye_to_hand:
            C = inv_T(X_E2H) @ G @ T_G_T
        else:
            C = inv_T(G @ X_gt) @ T_b_t
        noise = make_T(exp_so3(rng.normal(scale=np.deg2rad(sig_r_deg), size=3)), rng.normal(scale=sig_t, size=3))
        Tbg.append(G)
        Tct.append(noise @ C)
    return Tbg, Tct


X_E2H = make_T(exp_so3([2.0, 0.1, -0.4]), [1.2, 0.3, 0.8])  # T_b_c
T_G_T = make_T(exp_so3([0.2, 0.1, 0]), [0, 0, 0.1])


def solve_all(Tbg, Tct, e2h=False):
    out = {m: calibrate_hand_eye(Tbg, Tct, m, eye_to_hand=e2h) for m in METHODS}
    out["refined"] = calibrate_hand_eye(Tbg, Tct, "park_martin", eye_to_hand=e2h, refine=True)
    return out


def sweep(param_name, values, trials=20, **kw):
    rows = []
    for v in values:
        errs = {m: [] for m in list(METHODS) + ["refined"]}
        for k in range(trials):
            rng = np.random.default_rng([zlib.crc32(param_name.encode()), int(v * 1000), k])  # reproducible
            args = dict(n=12, max_rot_deg=35.0, sig_r_deg=0.1, sig_t=0.001)
            args.update(kw)
            args[param_name] = v
            e2h = args.pop("eye_to_hand", False)
            Tbg, Tct = stations(rng, eye_to_hand=e2h, **args)
            gt = X_E2H if e2h else X_gt
            for m, X in solve_all(Tbg, Tct, e2h).items():
                errs[m].append(pose_error(X, gt))
        row = {param_name: v}
        for m, e in errs.items():
            e = np.array(e)
            row[m] = {"rot_deg_median": np.median(e[:, 0]), "trans_mm_median": 1000 * np.median(e[:, 1])}
        rows.append(row)
        print(param_name, v, {m: (round(row[m]["rot_deg_median"], 4), round(row[m]["trans_mm_median"], 3)) for m in errs})
    return rows


res = {}
rng = np.random.default_rng(0)
Tbg, Tct = stations(rng, 12, sig_r_deg=0.0, sig_t=0.0)
res["noise_free_eye_in_hand"] = {NAMES[m]: pose_error(X, X_gt) for m, X in solve_all(Tbg, Tct).items()}
Tbg, Tct = stations(rng, 12, sig_r_deg=0.0, sig_t=0.0, eye_to_hand=True)
res["noise_free_eye_to_hand"] = {NAMES[m]: pose_error(X, X_E2H) for m, X in solve_all(Tbg, Tct, True).items()}
print(res["noise_free_eye_in_hand"], res["noise_free_eye_to_hand"])
res["noise_sweep"] = sweep("sig_r_deg", [0.02, 0.05, 0.1, 0.2, 0.5], sig_t=0.002)
res["stations_sweep"] = sweep("n", [3, 5, 8, 12, 20, 30])
res["motion_diversity_sweep"] = sweep("max_rot_deg", [5, 10, 20, 35, 60])
res["eye_to_hand_noise"] = sweep("sig_r_deg", [0.05, 0.1, 0.2], eye_to_hand=True, sig_t=0.002)
save_results("exp06_hand_eye", res)

fig, ax = plt.subplots(1, 3, figsize=(11, 3))
for k, m in enumerate(list(METHODS) + ["refined"]):
    style = "o-" if m != "refined" else "s-"
    x = [r["sig_r_deg"] for r in res["noise_sweep"]]
    ax[0].plot(x, [r[m]["rot_deg_median"] for r in res["noise_sweep"]], style, color=SERIES[k], label=NAMES[m])
    x = [r["n"] for r in res["stations_sweep"]]
    ax[1].plot(x, [r[m]["rot_deg_median"] for r in res["stations_sweep"]], style, color=SERIES[k], label=NAMES[m])
    x = [r["max_rot_deg"] for r in res["motion_diversity_sweep"]]
    ax[2].plot(x, [r[m]["trans_mm_median"] for r in res["motion_diversity_sweep"]], style, color=SERIES[k], label=NAMES[m])
ax[0].set_xlabel("camera-pose rotation noise σ (deg)"); ax[0].set_ylabel("median rotation error (deg)"); ax[0].set_title("Noise (12 stations)")
ax[1].set_xlabel("robot stations"); ax[1].set_ylabel("median rotation error (deg)"); ax[1].set_title("Stations (σ=0.1°, 1 mm)")
ax[2].set_xlabel("max station rotation (deg)"); ax[2].set_ylabel("median translation error (mm)"); ax[2].set_title("Motion diversity")
from matplotlib.ticker import NullFormatter, ScalarFormatter

for a in ax[1:]:
    a.set_yscale("log")
    a.yaxis.set_major_formatter(ScalarFormatter())
    a.yaxis.set_minor_formatter(NullFormatter())
ax[2].legend(fontsize=7)
fig.text(0.5, -0.04, "Park-Martin and Horaud lines coincide (both solve the same rotation problem in closed form). 20 trials per point.",
         ha="center", color="#666666", fontsize=8)
fig.tight_layout()
savefig(fig, "exp06_hand_eye")
