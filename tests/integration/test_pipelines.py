"""Small end-to-end pipelines (seconds each)."""
import numpy as np

from omnical3d.geometry import exp_se3, exp_so3, inv_T, make_K, make_T, pose_error, project, rot_z
from omnical3d.lidar_camera_calibration import (
    R_CAM_FROM_LIDAR_NOMINAL, board_plane_in_camera, calibrate_joint, calibrate_mutual_information, calibrate_planes,
    random_board_pose_lidar, scan_board,
)
from omnical3d.optimization import Edge, optimize_pose_graph
from omnical3d.pose_estimation import solve_pnp
from omnical3d.stereo_vision import disparity_metrics, sgm
from omnical3d.synthetic import DEFAULT_K, checkerboard_points
from omnical3d.synthetic.render import Scene, lidar_scan, render
from omnical3d.visual_slam import ate_rmse, make_sequence, run_full_ba, run_vo

T_c_l = make_T(exp_so3([0.02, -0.03, 0.015]) @ R_CAM_FROM_LIDAR_NOMINAL, [0.08, -0.12, -0.05])


def test_stereo_sgm_on_rendered_pair():
    rng = np.random.default_rng(0)
    sc = Scene.default(rng)
    K = make_K(250, 250, 160, 120)
    L, depth = render(sc, K, np.eye(4), (320, 240))
    R, _ = render(sc, K, make_T(np.eye(3), [0.2, 0, 0]), (320, 240))
    gt = 250 * 0.2 / depth
    mask = np.zeros_like(gt, bool)
    mask[:, 32:] = True
    d = sgm(L, R, 32, use_cpp=False)
    m = disparity_metrics(d, np.where(np.isfinite(gt), gt, 0), mask, 2.0)
    assert m["bad_ratio"] < 0.15


def test_lidar_camera_target_based():
    rng = np.random.default_rng(1)
    board = checkerboard_points(6, 8, 0.1) + [0.1, 0.1, 0]
    planes, pts, uvs, poses = [], [], [], []
    while len(planes) < 8:
        Rl, o = random_board_pose_lidar(rng)
        T_c_b = T_c_l @ make_T(Rl, o)
        uv = project(board, DEFAULT_K, T_c_b[:3, :3], T_c_b[:3, 3])
        if not np.all((uv > 10) & (uv < [1270, 710])):
            continue
        uv = uv + rng.normal(scale=0.3, size=uv.shape)
        Rb, tb = solve_pnp(board, uv, DEFAULT_K)
        planes.append(board_plane_in_camera(Rb, tb)); pts.append(scan_board(make_T(Rl, o), (0.9, 0.7), rng))
        uvs.append(uv); poses.append((Rb, tb))
    r = calibrate_planes(planes, pts, rng)
    rj = calibrate_joint(DEFAULT_K, board, uvs, poses, pts, r.T_init, rng=rng)
    e = pose_error(rj.T_c_l, T_c_l)
    assert e[0] < 0.5 and e[1] < 0.03


def test_lidar_camera_mutual_information():
    rng = np.random.default_rng(0)
    sc = Scene.default(rng)
    K = make_K(500, 500, 320, 240)
    img, _ = render(sc, K, np.eye(4), (640, 480))
    P, refl = lidar_scan(sc, T_c_l, rng, n_rings=48, n_azimuth=1024, azimuth_limits_deg=(-50, 50), v_fov_deg=(-30, 25))
    T0 = make_T(exp_so3(np.deg2rad([1.0, -1.0, 0.5])), [0.04, 0.03, -0.02]) @ T_c_l
    r = calibrate_mutual_information(P, refl, img, K, T0)
    assert pose_error(r.T_c_l, T_c_l)[0] < pose_error(T0, T_c_l)[0] / 2
    assert r.mi > r.mi_init


def test_pose_graph_loop_closure_reduces_error():
    rng = np.random.default_rng(3)
    N = 40
    gt = np.array([make_T(rot_z(2 * np.pi * i / N), [5 * np.cos(2 * np.pi * i / N), 5 * np.sin(2 * np.pi * i / N), 0]) for i in range(N)])
    L = np.diag([50.0] * 3 + [1 / np.deg2rad(1.0)] * 3)
    edges = [Edge(i, i + 1, exp_se3(np.r_[rng.normal(scale=0.02, size=3), rng.normal(scale=np.deg2rad(1.0), size=3)]) @ inv_T(gt[i]) @ gt[i + 1], L) for i in range(N - 1)]
    init = [gt[0]]
    for e in edges:
        init.append(init[-1] @ e.Z)
    init = np.array(init)
    out = optimize_pose_graph(init, edges + [Edge(N - 1, 0, inv_T(gt[N - 1]) @ gt[0], L)])
    err = lambda P: np.sqrt(np.mean(np.sum((P[:, :3, 3] - gt[:, :3, 3]) ** 2, 1)))
    assert err(out.poses) < err(init) and out.chi2 < out.chi2_init


def test_vo_with_bundle_adjustment():
    rng = np.random.default_rng(0)
    seq = make_sequence(rng, n_frames=20, n_landmarks=600, arc_deg=50, outlier_ratio=0.0)
    vo = run_vo(seq, rng)
    ba = run_full_ba(seq, vo, max_iter=15)
    est_vo = np.array([inv_T(T) for T in vo.T_c_w])
    est_ba = np.array([inv_T(T) for T in ba.poses])
    assert ate_rmse(est_ba, seq.T_w_c) < ate_rmse(est_vo, seq.T_w_c)
    assert ate_rmse(est_ba, seq.T_w_c) < 0.01
