"""Pinhole projection, Brown-Conrady distortion and back-projection.

Distortion coefficients follow the OpenCV ordering ``[k1, k2, p1, p2, k3]``.
"""
from __future__ import annotations

import numpy as np


def make_K(fx: float, fy: float, cx: float, cy: float, s: float = 0.0) -> np.ndarray:
    return np.array([[fx, s, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def distort_normalized(xn: np.ndarray, dist: np.ndarray | None) -> np.ndarray:
    """Apply radial + tangential distortion to normalized coordinates (N,2)."""
    if dist is None:
        return xn
    d = np.zeros(5)
    d[: len(dist)] = np.asarray(dist).ravel()[:5]
    k1, k2, p1, p2, k3 = d
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd, yd], axis=1)


def undistort_normalized(xd: np.ndarray, dist: np.ndarray | None, iters: int = 100, tol: float = 1e-14) -> np.ndarray:
    """Invert distortion by fixed-point iteration, run to convergence.

    OpenCV uses the same scheme but stops after 5 iterations by default, which
    leaves sub-pixel to pixel-level residuals near the corners of strongly
    distorted lenses (see experiments/exp01).
    """
    if dist is None:
        return xd
    d = np.zeros(5)
    d[: len(dist)] = np.asarray(dist).ravel()[:5]
    k1, k2, p1, p2, k3 = d
    x = xd.copy()
    for _ in range(iters):
        xx, yy = x[:, 0], x[:, 1]
        r2 = xx * xx + yy * yy
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dx = 2 * p1 * xx * yy + p2 * (r2 + 2 * xx * xx)
        dy = p1 * (r2 + 2 * yy * yy) + 2 * p2 * xx * yy
        x_new = np.stack([(xd[:, 0] - dx) / radial, (xd[:, 1] - dy) / radial], axis=1)
        done = np.max(np.abs(x_new - x)) < tol
        x = x_new
        if done:
            break
    return x


def project(
    P_w: np.ndarray,
    K: np.ndarray,
    R: np.ndarray | None = None,
    t: np.ndarray | None = None,
    dist: np.ndarray | None = None,
) -> np.ndarray:
    """Project world points (N,3) with world-to-camera [R|t] into pixels (N,2)."""
    P = np.atleast_2d(P_w).astype(float)
    if R is not None:
        P = P @ R.T
    if t is not None:
        P = P + np.asarray(t).ravel()
    xn = P[:, :2] / P[:, 2:3]
    xd = distort_normalized(xn, dist)
    uv = xd @ K[:2, :2].T + K[:2, 2]
    return uv


def pixels_to_normalized(uv: np.ndarray, K: np.ndarray, dist: np.ndarray | None = None) -> np.ndarray:
    uv = np.atleast_2d(uv).astype(float)
    Kinv = np.linalg.inv(K)
    xh = np.hstack([uv, np.ones((len(uv), 1))]) @ Kinv.T
    return undistort_normalized(xh[:, :2], dist)


def backproject(uv: np.ndarray, depth: np.ndarray, K: np.ndarray, dist: np.ndarray | None = None) -> np.ndarray:
    """Pixels + metric z-depth -> 3D points in the camera frame."""
    xn = pixels_to_normalized(uv, K, dist)
    depth = np.asarray(depth, dtype=float).reshape(-1, 1)
    return np.hstack([xn * depth, depth])


def camera_rays(uv: np.ndarray, K: np.ndarray, dist: np.ndarray | None = None) -> np.ndarray:
    """Unit-norm viewing rays in the camera frame."""
    xn = pixels_to_normalized(uv, K, dist)
    r = np.hstack([xn, np.ones((len(xn), 1))])
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def depth_to_pointcloud(depth: np.ndarray, K: np.ndarray, stride: int = 1) -> np.ndarray:
    """Dense depth map (H,W) -> point cloud (N,3), skipping invalid (<=0, non-finite) depths."""
    H, W = depth.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[::stride, ::stride]
    m = np.isfinite(z) & (z > 0)
    uv = np.stack([u[m], v[m]], axis=1).astype(float)
    return backproject(uv, z[m], K)


def projection_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return K @ np.hstack([R, np.asarray(t).reshape(3, 1)])


def reprojection_rmse(uv_obs: np.ndarray, uv_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((uv_obs - uv_pred) ** 2, axis=1))))
