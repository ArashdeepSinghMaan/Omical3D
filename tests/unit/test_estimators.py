"""Noise-free correctness tests: every estimator must recover ground truth exactly."""
import numpy as np
import pytest

from omnical3d.camera_calibration import calibrate_camera, estimate_homography, apply_homography
from omnical3d.geometry import (
    exp_so3, inv_T, make_K, make_T, pixels_to_normalized, pose_error, project, random_rotation, rotation_error_deg,
    transform_points,
)
from omnical3d.hand_eye_calibration import METHODS, calibrate_hand_eye
from omnical3d.multiview_geometry import (
    eight_point, essential_from_pose, five_point, recover_pose, sampson_distance, triangulate_linear,
)
from omnical3d.optimization import HuberLoss, gauss_newton, levenberg_marquardt
from omnical3d.pointcloud import icp, kabsch, umeyama, voxel_downsample
from omnical3d.pose_estimation import epnp, pnp_dlt, pnp_planar, reprojection_jacobian, solve_pnp_ransac
from omnical3d.synthetic import (
    DEFAULT_DIST, DEFAULT_K, checkerboard_points, make_room_pointcloud, random_board_views, two_view_scene,
)

rng = np.random.default_rng(42)
K = make_K(800, 800, 640, 360)


def test_homography_exact():
    H = np.array([[1.2, 0.1, 30], [-0.05, 0.9, 10], [1e-4, 2e-4, 1.0]])
    src = rng.uniform(0, 500, (20, 2))
    assert np.allclose(estimate_homography(src, apply_homography(H, src)), H, atol=1e-8)


def test_zhang_calibration_noise_free():
    b = checkerboard_points()
    views = random_board_views(rng, b, 8)
    img = [project(b, DEFAULT_K, R, t, DEFAULT_DIST) for R, t in views]
    r = calibrate_camera([b] * 8, img)
    assert r.rms < 1e-6
    assert np.allclose(r.K, DEFAULT_K, atol=1e-4)
    assert np.allclose(r.dist, DEFAULT_DIST, atol=1e-6)


def _two_view():
    X, R, t = two_view_scene(rng, 60)
    return X, R, t, project(X, K), project(X, K, R, t)


def test_eight_point_noise_free():
    X, R, t, x1, x2 = _two_view()
    F = eight_point(x1, x2)
    assert np.max(sampson_distance(F, x1, x2)) < 1e-14


def test_five_point_contains_truth_and_recover_pose():
    X, R, t, x1, x2 = _two_view()
    n1, n2 = pixels_to_normalized(x1, K), pixels_to_normalized(x2, K)
    Egt = essential_from_pose(R, t / np.linalg.norm(t))
    Egt /= np.linalg.norm(Egt)
    Es = five_point(n1[:5], n2[:5])
    assert min(min(np.linalg.norm(E - Egt), np.linalg.norm(E + Egt)) for E in Es) < 1e-8
    Rr, tr, n_front = recover_pose(Egt, n1, n2)
    assert rotation_error_deg(Rr, R) < 1e-6 and n_front == len(X)
    assert np.allclose(tr, t / np.linalg.norm(t), atol=1e-9)


def test_triangulation_exact():
    X, R, t, x1, x2 = _two_view()
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t.reshape(3, 1)])
    assert np.allclose(triangulate_linear(P1, P2, x1, x2), X, atol=1e-8)


@pytest.mark.parametrize("solver", [epnp, pnp_dlt])
def test_pnp_exact(solver):
    X = rng.uniform(-0.3, 0.3, (20, 3))
    R, t = random_rotation(rng), np.array([0.1, 0.0, 2.0])
    Re, te = solver(X, project(X, K, R, t), K)
    e = pose_error(make_T(Re, te), make_T(R, t))
    assert e[0] < 1e-5 and e[1] < 1e-7


def test_planar_pnp_exact():
    X = np.c_[rng.uniform(-0.2, 0.2, (30, 2)), np.zeros(30)]
    R, t = exp_so3([0.3, -0.2, 0.5]), np.array([0.0, 0.1, 1.5])
    Re, te = pnp_planar(X, project(X, K, R, t), K)
    assert pose_error(make_T(Re, te), make_T(R, t))[0] < 1e-4  # arccos resolution ~1e-6 deg


def test_pnp_ransac_rejects_outliers():
    X = rng.uniform(-0.3, 0.3, (100, 3))
    R, t = random_rotation(rng), np.array([0.0, 0.0, 2.0])
    uv = project(X, K, R, t) + rng.normal(scale=0.5, size=(100, 2))
    uv[:30] = rng.uniform(0, 1000, (30, 2))
    Re, te, inl, _ = solve_pnp_ransac(X, uv, K, rng)
    assert pose_error(make_T(Re, te), make_T(R, t))[0] < 0.5
    assert inl[30:].mean() > 0.9 and inl[:30].mean() < 0.1


def test_reprojection_jacobian_matches_numeric():
    from omnical3d.geometry import numerical_jacobian
    X = rng.uniform(-0.3, 0.3, (10, 3))
    R, t = random_rotation(rng), np.array([0.0, 0.0, 2.0])

    def f(d):
        dR = exp_so3(d[3:])
        return project(X, K, dR @ R, dR @ t + d[:3]).ravel()

    assert np.allclose(reprojection_jacobian(X, K, R, t), numerical_jacobian(f, np.zeros(6)), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("method", list(METHODS))
def test_hand_eye_exact(method):
    X = make_T(exp_so3([0.1, -0.2, 1.4]), [0.05, -0.03, 0.11])
    T_b_t = make_T(exp_so3([0.0, 3.0, 0.1]), [0.8, 0.1, 0.0])
    Tbg = [make_T(random_rotation(rng, 0.6) @ exp_so3([0, np.pi, 0]), [0.5, 0, 0.5] + rng.uniform(-0.15, 0.15, 3)) for _ in range(8)]
    Tct = [inv_T(G @ X) @ T_b_t for G in Tbg]
    e = pose_error(calibrate_hand_eye(Tbg, Tct, method), X)
    assert e[0] < 1e-5 and e[1] < 1e-9


def test_kabsch_and_umeyama():
    P = rng.normal(size=(50, 3))
    T = make_T(random_rotation(rng), rng.normal(size=3))
    assert np.allclose(kabsch(P, transform_points(T, P)), T, atol=1e-10)
    s, R, t = umeyama(P, 2.5 * P @ T[:3, :3].T + T[:3, 3])
    assert abs(s - 2.5) < 1e-10 and np.allclose(R, T[:3, :3], atol=1e-10)


@pytest.mark.parametrize("method", ["point_to_point", "point_to_plane", "gicp"])
def test_icp_variants(method):
    P = voxel_downsample(make_room_pointcloud(rng, 8000), 0.15)
    T = make_T(exp_so3(np.deg2rad([3, -2, 8])), [0.2, -0.1, 0.05])
    out = icp(P, transform_points(T, P), method=method, max_dist=1.0, max_iter=100)
    e = pose_error(out.T, T)
    assert e[0] < 0.05 and e[1] < 0.002


def test_gauss_newton_and_lm_fit_exponential():
    x = np.linspace(0, 2, 50)
    y = 2.0 * np.exp(-1.3 * x) + 0.5
    f = lambda p: p[0] * np.exp(-p[1] * x) + p[2] - y
    for solver in (gauss_newton, levenberg_marquardt):
        out = solver(f, np.array([1.0, 1.0, 0.0]))
        assert np.allclose(out.x, [2.0, 1.3, 0.5], atol=1e-6)


def test_robust_loss_downweights_outliers():
    x = np.linspace(0, 1, 100)
    y = 3 * x + 1
    y[::10] += 20
    f = lambda p: p[0] * x + p[1] - y
    plain = levenberg_marquardt(f, np.zeros(2)).x
    robust = levenberg_marquardt(f, plain, loss=HuberLoss(0.5)).x
    assert np.linalg.norm(robust - [3, 1]) < 0.2 * np.linalg.norm(plain - [3, 1])
