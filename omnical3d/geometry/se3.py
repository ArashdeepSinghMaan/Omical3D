"""SE(3) rigid-body transformations.

A pose ``T_a_b`` maps points expressed in frame ``b`` into frame ``a``:
``p_a = T_a_b @ p_b``. Composition: ``T_a_c = T_a_b @ T_b_c``.
Twists are ordered ``xi = [rho (translation), phi (rotation)]``.
"""
from __future__ import annotations

import numpy as np

from .so3 import exp_so3, log_so3, left_jacobian_so3, inv_left_jacobian_so3, skew, rotation_angle


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).ravel()
    return T


def split_T(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return T[:3, :3].copy(), T[:3, 3].copy()


def inv_T(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse: [R^T, -R^T t]."""
    R, t = split_T(T)
    return make_T(R.T, -R.T @ t)


def transform_points(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to an (N,3) array of points."""
    P = np.atleast_2d(P)
    return P @ T[:3, :3].T + T[:3, 3]


def to_homogeneous(P: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(P)
    return np.hstack([P, np.ones((P.shape[0], 1))])


def from_homogeneous(P: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(P)
    return P[:, :-1] / P[:, -1:]


def exp_se3(xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, dtype=float).ravel()
    rho, phi = xi[:3], xi[3:]
    return make_T(exp_so3(phi), left_jacobian_so3(phi) @ rho)


def log_se3(T: np.ndarray) -> np.ndarray:
    R, t = split_T(T)
    phi = log_so3(R)
    rho = inv_left_jacobian_so3(phi) @ t
    return np.concatenate([rho, phi])


def adjoint_se3(T: np.ndarray) -> np.ndarray:
    """6x6 adjoint for twist ordering [rho, phi]."""
    R, t = split_T(T)
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = skew(t) @ R
    Ad[3:, 3:] = R
    return Ad


def pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> tuple[float, float]:
    """(rotation error in degrees, translation error in the units of T)."""
    dR = T_est[:3, :3].T @ T_gt[:3, :3]
    return float(np.degrees(rotation_angle(dR))), float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Camera-to-world pose T_w_c for an OpenCV camera (x right, y down, z forward)."""
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return make_T(np.stack([x, y, z], axis=1), eye)
