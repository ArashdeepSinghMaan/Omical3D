"""Stereo rectification (Fusiello-style) and depth from disparity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.projection import distort_normalized
from ..geometry.so3 import exp_so3, log_so3


@dataclass
class Rectification:
    R1: np.ndarray  # rotation applied to camera-1 rays
    R2: np.ndarray
    P1: np.ndarray  # 3x4 rectified projection matrices
    P2: np.ndarray
    Q: np.ndarray  # 4x4 disparity-to-depth matrix
    baseline: float


def stereo_rectify(K1, K2, R, t) -> Rectification:
    """Rectify a rig where X2 = R X1 + t (camera-1 frame -> camera-2 frame).

    Both cameras are first rotated half-way toward each other, then a common
    rotation aligns the new x axis with the baseline.
    """
    om = log_so3(R)
    r_half = exp_so3(-om / 2)  # applied to camera 1
    t_half = r_half @ t  # after half rotation the baseline is shared
    # Rotate so that t_half aligns with the -x axis (camera 2 to the right of camera 1)
    e1 = -t_half / np.linalg.norm(t_half)
    e2 = np.cross([0.0, 0.0, 1.0], e1)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    Rrect = np.stack([e1, e2, e3])
    R1 = Rrect @ r_half.T
    R2 = Rrect @ r_half
    f = min(K1[1, 1], K2[1, 1])
    cx = (K1[0, 2] + K2[0, 2]) / 2
    cy = (K1[1, 2] + K2[1, 2]) / 2
    Kn = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    B = float(np.linalg.norm(t))
    P1 = Kn @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = Kn @ np.hstack([np.eye(3), np.array([[-B], [0], [0]])])
    Q = np.array([[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, f], [0, 0, 1 / B, 0]])
    return Rectification(R1, R2, P1, P2, Q, B)


def rectify_maps(K, dist, Rr, P, size):
    """Remap tables: rectified pixel -> source pixel (equivalent of initUndistortRectifyMap)."""
    W, H = size
    v, u = np.mgrid[0:H, 0:W].astype(float)
    Kn = P[:3, :3]
    rays = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], axis=1) @ np.linalg.inv(Kn).T
    rays = rays @ Rr  # = (Rr^T r)^T : back to the original camera frame
    xn = rays[:, :2] / rays[:, 2:3]
    xd = distort_normalized(xn, dist)
    src = xd @ K[:2, :2].T + K[:2, 2]
    return src[:, 0].reshape(H, W).astype(np.float32), src[:, 1].reshape(H, W).astype(np.float32)


def disparity_to_depth(disp: np.ndarray, f: float, baseline: float) -> np.ndarray:
    """Z = f B / d; invalid (d <= 0) -> inf."""
    with np.errstate(divide="ignore"):
        return np.where(disp > 0, f * baseline / np.maximum(disp, 1e-9), np.inf)


def reproject_to_3d(disp: np.ndarray, Q: np.ndarray) -> np.ndarray:
    H, W = disp.shape
    v, u = np.mgrid[0:H, 0:W].astype(float)
    h = np.stack([u, v, disp, np.ones_like(u)], axis=-1) @ Q.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return h[..., :3] / h[..., 3:4]


def depth_uncertainty(Z: np.ndarray, f: float, baseline: float, sigma_d: float) -> np.ndarray:
    """First-order depth std: sigma_Z = Z^2 sigma_d / (f B)."""
    return Z**2 * sigma_d / (f * baseline)
