"""Nonlinear optimisation: Gauss-Newton vs Levenberg-Marquardt convergence basin, analytic vs
numerical Jacobians, robust losses under outliers, and covariance vs Monte-Carlo spread."""
from _common import plain_log, SERIES, Timer, plt, save_results, savefig

import numpy as np

from omnical3d.geometry import exp_so3, log_so3, make_T, numerical_jacobian, pose_error, project, random_rotation
from omnical3d.optimization import LOSSES, gauss_newton, levenberg_marquardt
from omnical3d.pose_estimation import reprojection_jacobian
from omnical3d.synthetic import DEFAULT_K as K

res = {}


def problem(rng, n=40, sigma=1.0):
    X = rng.uniform(-0.3, 0.3, (n, 3))
    R = random_rotation(rng)
    t = np.array([0.05, -0.02, 1.2])
    uv = project(X, K, R, t) + rng.normal(scale=sigma, size=(n, 2))
    return X, uv, R, t


def residual_fn(X, uv):
    return lambda x: (project(X, K, exp_so3(x[:3]), x[3:]) - uv).ravel()


def solve(method, X, uv, x0, loss=None):
    f = residual_fn(X, uv)
    fn = gauss_newton if method == "GN" else levenberg_marquardt
    return fn(f, x0, loss=loss, residual_block=2, max_iter=100)


# 1. Convergence basin: perturb the true pose and see who returns -------------------------------
rows = []
for ang in [30, 60, 90, 120, 150, 175]:
    succ = {"GN": 0, "LM": 0}
    iters = {"GN": [], "LM": []}
    for k in range(40):
        rng = np.random.default_rng(ang * 100 + k)
        X, uv, R, t = problem(rng)
        axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
        R0 = exp_so3(axis * np.deg2rad(ang)) @ R
        t0 = t + rng.normal(scale=0.3, size=3)
        for m in succ:
            out = solve(m, X, uv, np.r_[log_so3(R0), t0])
            ok = np.all(np.isfinite(out.x)) and pose_error(make_T(exp_so3(out.x[:3]), out.x[3:]), make_T(R, t))[0] < 0.5
            succ[m] += ok
            if ok:
                iters[m].append(out.iterations)
    rows.append({"init_rot_deg": ang, **{f"{m}_success_rate": succ[m] / 40 for m in succ},
                 **{f"{m}_iterations_median": np.median(iters[m]) if iters[m] else None for m in succ}})
    print(rows[-1])
res["gn_vs_lm_basin"] = rows

# 2. Jacobians: analytic vs central differences ------------------------------------------------
rng = np.random.default_rng(1)
X, uv, R, t = problem(rng, 200)
Ja = reprojection_jacobian(X, K, R, t)


def left_perturbed(d):
    dR = exp_so3(d[3:])
    return (project(X, K, dR @ R, dR @ t + d[:3]) - uv).ravel()


with Timer() as ta:
    for _ in range(50):
        reprojection_jacobian(X, K, R, t)
with Timer() as tn:
    for _ in range(50):
        Jn = numerical_jacobian(left_perturbed, np.zeros(6))
res["jacobian_check"] = {"max_abs_diff": float(np.max(np.abs(Ja - Jn))), "relative_diff": float(np.max(np.abs(Ja - Jn)) / np.max(np.abs(Ja))),
                         "analytic_us": ta.dt / 50 * 1e6, "numerical_us": tn.dt / 50 * 1e6}
print(res["jacobian_check"])

# 3. Robust losses with outliers ---------------------------------------------------------------
lrows = []
for outl in [0.0, 0.1, 0.2, 0.3, 0.4]:
    errs = {k: [] for k in list(LOSSES) + ["tukey_warm"]}
    for k in range(40):
        rng = np.random.default_rng(int(outl * 100) * 100 + k)
        X, uv, R, t = problem(rng, 80)
        m = rng.random(80) < outl
        uv[m] += rng.normal(scale=40, size=(m.sum(), 2))
        x0 = np.r_[log_so3(exp_so3(rng.normal(scale=0.05, size=3)) @ R), t + rng.normal(scale=0.02, size=3)]
        for name, cls in LOSSES.items():
            loss = None if name == "none" else cls(3.0)
            out = solve("LM", X, uv, x0, loss)
            errs[name].append(pose_error(make_T(exp_so3(out.x[:3]), out.x[3:]), make_T(R, t))[0])
            if name == "huber":  # redescending losses need a good start: Tukey from the Huber solution
                out2 = solve("LM", X, uv, out.x, LOSSES["tukey"](3.0))
                errs["tukey_warm"].append(pose_error(make_T(exp_so3(out2.x[:3]), out2.x[3:]), make_T(R, t))[0])
    lrows.append({"outlier_ratio": outl, **{f"{n}_rot_deg_median": np.median(v) for n, v in errs.items()}})
    print(lrows[-1])
res["robust_losses"] = lrows

# 4. Covariance: predicted vs Monte-Carlo (pose problem) ----------------------------------------
rng = np.random.default_rng(9)
X, _, R, t = problem(rng, 40, 0)
clean = project(X, K, R, t)
est, pred = [], None
for k in range(300):
    uv = clean + rng.normal(scale=1.0, size=clean.shape)
    out = solve("LM", X, uv, np.r_[log_so3(R), t])
    est.append(out.x)
    if pred is None:
        pred = np.sqrt(np.diag(out.covariance()))
est = np.array(est)
res["covariance_vs_monte_carlo"] = {"params": ["rx", "ry", "rz", "tx", "ty", "tz"], "predicted_std": pred,
                                    "monte_carlo_std": est.std(axis=0, ddof=1), "trials": 300}
print(res["covariance_vs_monte_carlo"])
save_results("exp08_optimization", res)

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3))
a = [r["init_rot_deg"] for r in rows]
ax[0].plot(a, [100 * r["GN_success_rate"] for r in rows], "o-", label="Gauss-Newton")
ax[0].plot(a, [100 * r["LM_success_rate"] for r in rows], "o-", color=SERIES[1], label="Levenberg-Marquardt")
ax[0].set_xlabel("initial rotation error (deg)"); ax[0].set_ylabel("converged (%)"); ax[0].set_title("Pose refinement basin (40 trials)"); ax[0].legend()
o = [100 * r["outlier_ratio"] for r in lrows]
for k, n in enumerate(list(LOSSES) + ["tukey_warm"]):
    lab = {"none": "least squares", "tukey": "Tukey (cold start)", "tukey_warm": "Tukey (Huber warm start)"}.get(n, n.title())
    ax[1].plot(o, [r[f"{n}_rot_deg_median"] for r in lrows], "o-", color=SERIES[k], label=lab)
plain_log(ax[1]); ax[1].set_xlabel("outliers (%)"); ax[1].set_ylabel("median rotation error (deg)")
ax[1].set_title("Robust losses (scale 3 px), init ≈3° off"); ax[1].legend(fontsize=7)
savefig(fig, "exp08_optimization")
