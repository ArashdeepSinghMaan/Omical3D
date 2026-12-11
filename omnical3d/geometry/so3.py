"""SO(3) rotations: skew matrices, exponential/log maps, quaternions, Euler angles.

Conventions
-----------
* Rotation vectors (axis-angle) are 3-vectors ``w`` with ``|w| = theta``.
* Quaternions are stored scalar-first ``[w, x, y, z]`` and kept unit-norm.
* Euler angles use the intrinsic Z-Y-X (yaw, pitch, roll) convention.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-10


def skew(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric matrix [v]_x with [v]_x u = v x u."""
    x, y, z = np.asarray(v, dtype=float).ravel()
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def skew_batch(V: np.ndarray) -> np.ndarray:
    """(N,3) -> (N,3,3) stack of skew-symmetric matrices."""
    V = np.asarray(V, dtype=float)
    S = np.zeros((len(V), 3, 3))
    S[:, 0, 1], S[:, 0, 2] = -V[:, 2], V[:, 1]
    S[:, 1, 0], S[:, 1, 2] = V[:, 2], -V[:, 0]
    S[:, 2, 0], S[:, 2, 1] = -V[:, 1], V[:, 0]
    return S


def vee(S: np.ndarray) -> np.ndarray:
    """Inverse of :func:`skew`."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: rotation vector -> rotation matrix."""
    w = np.asarray(w, dtype=float).ravel()
    theta = np.linalg.norm(w)
    W = skew(w)
    if theta < 1e-8:
        # Second-order Taylor expansion keeps the map smooth near identity.
        return np.eye(3) + W + 0.5 * W @ W
    return np.eye(3) + np.sin(theta) / theta * W + (1 - np.cos(theta)) / theta**2 * W @ W


def log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (inverse Rodrigues), robust near 0 and pi."""
    R = np.asarray(R, dtype=float)
    cos_t = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_t)
    if theta < 1e-8:
        return vee(R - R.T) / 2.0
    if np.pi - theta < 1e-5:
        # Near pi: recover the axis from the symmetric part R = 2 a a^T - I.
        B = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(B)))
        a = B[:, i] / np.sqrt(max(B[i, i], _EPS))
        a /= np.linalg.norm(a)
        # Fix the sign using the antisymmetric part when it carries information.
        s = vee(R - R.T)
        if np.dot(s, a) < 0:
            a = -a
        return theta * a
    return theta / (2.0 * np.sin(theta)) * vee(R - R.T)


def left_jacobian_so3(w: np.ndarray) -> np.ndarray:
    """Left Jacobian J_l(w) of SO(3), used by the SE(3) exponential."""
    w = np.asarray(w, dtype=float).ravel()
    theta = np.linalg.norm(w)
    W = skew(w)
    if theta < 1e-8:
        return np.eye(3) + 0.5 * W + W @ W / 6.0
    return (
        np.eye(3)
        + (1 - np.cos(theta)) / theta**2 * W
        + (theta - np.sin(theta)) / theta**3 * W @ W
    )


def inv_left_jacobian_so3(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float).ravel()
    theta = np.linalg.norm(w)
    W = skew(w)
    if theta < 1e-8:
        return np.eye(3) - 0.5 * W + W @ W / 12.0
    half = theta / 2.0
    cot = half / np.tan(half)
    return np.eye(3) - 0.5 * W + (1.0 - cot) / theta**2 * W @ W


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Closest rotation matrix in the Frobenius sense (SVD projection)."""
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.linalg.det(U @ Vt)])
    return U @ D @ Vt


def is_rotation(R: np.ndarray, tol: float = 1e-6) -> bool:
    R = np.asarray(R)
    return (
        R.shape == (3, 3)
        and np.allclose(R.T @ R, np.eye(3), atol=tol)
        and abs(np.linalg.det(R) - 1.0) < tol
    )


def rotation_angle(R: np.ndarray) -> float:
    """Geodesic angle of a rotation in radians."""
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    return float(np.degrees(rotation_angle(R_est.T @ R_gt)))


# ----------------------------------------------------------------------------
# Quaternions (scalar-first)
# ----------------------------------------------------------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Shepperd's method: numerically stable for all rotations. Returns w >= 0."""
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q = quat_normalize(q)
    return q if q[0] >= 0 else -q


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0, q1 = quat_normalize(q0), quat_normalize(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        return quat_normalize(q0 + t * (q1 - q0))
    th = np.arccos(d)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)


# ----------------------------------------------------------------------------
# Euler angles (intrinsic ZYX: yaw, pitch, roll)
# ----------------------------------------------------------------------------

def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_zyx_to_rotmat(yaw: float, pitch: float, roll: float) -> np.ndarray:
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def rotmat_to_euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    """Returns (yaw, pitch, roll). At gimbal lock (|pitch| = 90 deg) roll is set to 0."""
    sp = -R[2, 0]
    pitch = float(np.arcsin(np.clip(sp, -1.0, 1.0)))
    if abs(sp) > 1 - 1e-9:
        yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
        return yaw, pitch, 0.0
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    return yaw, pitch, roll


def random_rotation(rng: np.random.Generator, max_angle: float | None = None) -> np.ndarray:
    """Uniform random rotation, or a random-axis rotation bounded by ``max_angle`` rad."""
    if max_angle is None:
        q = rng.normal(size=4)
        return quat_to_rotmat(q)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    return exp_so3(axis * rng.uniform(-max_angle, max_angle))
