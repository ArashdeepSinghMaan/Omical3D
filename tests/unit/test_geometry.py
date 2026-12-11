import numpy as np
import pytest

from omnical3d.geometry import (
    backproject, distort_normalized, euler_zyx_to_rotmat, exp_se3, exp_so3, inv_T, is_rotation, log_se3, log_so3,
    make_K, make_T, numerical_jacobian, project, quat_multiply, quat_slerp, quat_to_rotmat,
    random_rotation, rotmat_to_euler_zyx, rotmat_to_quat, skew, skew_batch, transform_points, undistort_normalized,
)

rng = np.random.default_rng(0)


@pytest.mark.parametrize("angle", [0.0, 1e-9, 0.3, 2.0, np.pi - 1e-7, np.pi])
def test_so3_exp_log_roundtrip(angle):
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    w = axis * angle
    R = exp_so3(w)
    assert is_rotation(R)
    assert np.allclose(exp_so3(log_so3(R)), R, atol=1e-9)


def test_se3_exp_log_and_inverse():
    for _ in range(20):
        xi = rng.normal(size=6)
        T = exp_se3(xi)
        assert np.allclose(exp_se3(log_se3(T)), T, atol=1e-9)
        assert np.allclose(T @ inv_T(T), np.eye(4), atol=1e-12)


def test_quaternion_consistency():
    for _ in range(50):
        R1, R2 = random_rotation(rng), random_rotation(rng)
        q1, q2 = rotmat_to_quat(R1), rotmat_to_quat(R2)
        assert np.allclose(quat_to_rotmat(q1), R1, atol=1e-12)
        assert np.allclose(quat_to_rotmat(quat_multiply(q1, q2)), R1 @ R2, atol=1e-12)
    q = rotmat_to_quat(exp_so3([0, 0, 1.0]))
    mid = quat_slerp(np.array([1.0, 0, 0, 0]), q, 0.5)
    assert np.allclose(quat_to_rotmat(mid), exp_so3([0, 0, 0.5]), atol=1e-12)


def test_euler_roundtrip():
    for _ in range(50):
        y, p, r = rng.uniform(-3, 3), rng.uniform(-1.5, 1.5), rng.uniform(-3, 3)
        assert np.allclose(rotmat_to_euler_zyx(euler_zyx_to_rotmat(y, p, r)), (y, p, r), atol=1e-9)


def test_skew_batch_matches_skew():
    V = rng.normal(size=(5, 3))
    assert np.allclose(skew_batch(V), np.stack([skew(v) for v in V]))


def test_projection_backprojection_roundtrip():
    K = make_K(800, 790, 640, 360)
    dist = np.array([-0.28, 0.09, 0.001, -0.0008, -0.01])
    P = np.c_[rng.uniform(-1, 1, (100, 2)), rng.uniform(2, 6, 100)]
    uv = project(P, K, dist=dist)
    assert np.allclose(backproject(uv, P[:, 2], K, dist), P, atol=1e-9)


def test_undistortion_converges():
    xn = rng.uniform(-0.8, 0.8, (500, 2))
    dist = np.array([-0.28, 0.09, 0.001, -0.0008, -0.01])
    assert np.allclose(undistort_normalized(distort_normalized(xn, dist), dist), xn, atol=1e-10)


def test_numerical_jacobian_linear():
    A = rng.normal(size=(4, 3))
    assert np.allclose(numerical_jacobian(lambda x: A @ x, rng.normal(size=3)), A, atol=1e-8)


def test_transform_points_matches_matrix():
    T = make_T(random_rotation(rng), rng.normal(size=3))
    P = rng.normal(size=(10, 3))
    Ph = np.c_[P, np.ones(10)] @ T.T
    assert np.allclose(transform_points(T, P), Ph[:, :3])
