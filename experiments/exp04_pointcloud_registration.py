"""Point-cloud registration: ICP variants' convergence basin and speed, FPFH+RANSAC global
registration from arbitrary initial poses."""
from _common import plain_log, SERIES, Timer, plt, save_results, savefig

import numpy as np

from omnical3d.geometry import exp_so3, make_T, pose_error, transform_points
from omnical3d.pointcloud import estimate_normals, fpfh, icp, ransac_feature_registration, voxel_downsample
from omnical3d.synthetic import make_room_pointcloud

rng = np.random.default_rng(0)
room = make_room_pointcloud(rng, 24000)
res = {}


def make_pair(rng, rot_deg, trans):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    d = rng.normal(size=3)
    T = make_T(exp_so3(axis * np.deg2rad(rot_deg)), d / np.linalg.norm(d) * trans)
    a = room[rng.permutation(len(room))[:12000]]
    b = transform_points(T, room[rng.permutation(len(room))[:12000]]) + rng.normal(scale=0.01, size=(12000, 3))
    return voxel_downsample(a, 0.1), voxel_downsample(b, 0.1), T


# 1. Convergence basin ----------------------------------------------------------------------
methods = ["point_to_point", "point_to_plane", "gicp"]
angles = [5, 10, 20, 30, 45, 60]
rows = []
for ang in angles:
    r = {"init_rot_deg": ang}
    for m in methods:
        succ, rerr, terr, its, tt = 0, [], [], [], []
        for k in range(12):
            src, dst, T = make_pair(np.random.default_rng(1000 * ang + k), ang, 0.4)
            with Timer() as tm:
                out = icp(src, dst, method=m, max_dist=1.0, max_iter=80)
            e = pose_error(out.T, T)
            ok = e[0] < 1.0 and e[1] < 0.05
            succ += ok
            if ok:
                rerr.append(e[0]); terr.append(e[1]); its.append(out.iterations)
            tt.append(tm.dt)
        r[m] = {"success_rate": succ / 12, "rot_err_deg_median": np.median(rerr) if rerr else None,
                "trans_err_m_median": np.median(terr) if terr else None,
                "iterations_median": np.median(its) if its else None, "runtime_s": np.mean(tt)}
    rows.append(r)
    print(ang, {m: (r[m]["success_rate"], r[m]["iterations_median"]) for m in methods})
res["icp_basin"] = rows

# Convergence curves for one 15-degree case
src, dst, T = make_pair(np.random.default_rng(7), 15, 0.4)
curves = {m: icp(src, dst, method=m, max_dist=1.0, max_iter=60, tol=1e-12).history for m in methods}

# 2. Global registration: FPFH + RANSAC, then point-to-plane ICP --------------------------------
grows = []
for k in range(8):
    g = np.random.default_rng(500 + k)
    ang = g.uniform(30, 180)
    src_d, dst_d, T = make_pair(g, ang, 2.0)
    s2, d2 = voxel_downsample(src_d, 0.25), voxel_downsample(dst_d, 0.25)
    with Timer() as tm:
        ns, _ = estimate_normals(s2, 16, viewpoint=np.array([0, 0, 1.5]))
        nd, _ = estimate_normals(d2, 16, viewpoint=transform_points(T, np.array([[0, 0, 1.5]]))[0])
        fs, fd = fpfh(s2, ns, 0.9), fpfh(d2, nd, 0.9)
        T0, inl, nc = ransac_feature_registration(s2, d2, fs, fd, g, 0.4, iters=4000)
        out = icp(src_d, dst_d, T0=T0, method="point_to_plane", max_dist=0.5)
    e0, e1 = pose_error(T0, T), pose_error(out.T, T)
    icp_only = pose_error(icp(src_d, dst_d, method="point_to_plane", max_dist=1.0).T, T)
    grows.append({"init_rot_deg": ang, "global_rot_err_deg": e0[0], "global_trans_err_m": e0[1],
                  "refined_rot_err_deg": e1[0], "refined_trans_err_m": e1[1], "icp_only_rot_err_deg": icp_only[0],
                  "correspondences": nc, "inliers": inl, "runtime_s": tm.dt})
    print(grows[-1])
res["global_registration"] = grows
res["global_registration_summary"] = {
    "success_rate_global_plus_icp": float(np.mean([g["refined_rot_err_deg"] < 1 and g["refined_trans_err_m"] < 0.05 for g in grows])),
    "success_rate_icp_only": float(np.mean([g["icp_only_rot_err_deg"] < 1 for g in grows])),
}
print(res["global_registration_summary"])
save_results("exp04_pointcloud_registration", res)

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3))
labels = {"point_to_point": "point-to-point", "point_to_plane": "point-to-plane", "gicp": "GICP"}
for k, m in enumerate(methods):
    ax[0].plot(angles, [r[m]["success_rate"] * 100 for r in rows], "o-", color=SERIES[k], label=labels[m])
    ax[1].plot(np.arange(1, len(curves[m]) + 1), curves[m], color=SERIES[k], label=labels[m])
ax[0].set_xlabel("initial rotation (deg), 0.4 m offset"); ax[0].set_ylabel("success rate (%)")
ax[0].set_title("ICP convergence basin (12 trials/point)"); ax[0].legend()
plain_log(ax[1]); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("correspondence RMSE (m)")
ax[1].set_title("Convergence from 15° / 0.4 m"); ax[1].legend()
savefig(fig, "exp04_icp")
