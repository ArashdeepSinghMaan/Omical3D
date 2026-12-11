"""Simulated camera + LiDAR observations of a planar calibration board."""
from __future__ import annotations

import numpy as np

from ..geometry.so3 import exp_so3

# LiDAR frame (x fwd, y left, z up) expressed in the camera frame (x right, y down, z fwd).
R_CAM_FROM_LIDAR_NOMINAL = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def lidar_rays(n_rings=32, n_az=1800, v_fov=(-25.0, 15.0), az_lim=(-60.0, 60.0)):
    el = np.deg2rad(np.linspace(*v_fov, n_rings))
    az = np.deg2rad(np.linspace(*az_lim, n_az))
    E, A = np.meshgrid(el, az, indexing="ij")
    return np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=-1).reshape(-1, 3)


def scan_board(T_l_b: np.ndarray, size: tuple[float, float], rng, range_noise=0.01, rays=None, clutter: int = 80):
    """LiDAR hits on a w x h board lying on z=0 of the board frame, plus nearby clutter."""
    rays = lidar_rays() if rays is None else rays
    R, t = T_l_b[:3, :3], T_l_b[:3, 3]
    n = R[:, 2]
    d = n @ t
    den = rays @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        s = d / den
    ok = np.isfinite(s) & (s > 0.3)
    P = rays[ok] * s[ok, None]
    Pb = (P - t) @ R  # into the board frame
    w, h = size
    inside = (Pb[:, 0] >= 0) & (Pb[:, 0] <= w) & (Pb[:, 1] >= 0) & (Pb[:, 1] <= h)
    rr = rays[ok][inside]
    rng_true = s[ok][inside]
    P = rr * (rng_true + rng.normal(scale=range_noise, size=len(rr)))[:, None]
    # Clutter: points around the board that a crude ROI crop would include.
    c = t + R @ np.array([w / 2, h / 2, 0])
    clutter_pts = c + rng.normal(scale=0.35, size=(clutter, 3))
    return np.vstack([P, clutter_pts])


def random_board_pose_lidar(rng, dist=(2.0, 5.0)):
    """Board pose in the LiDAR frame: in front (x), facing the sensor, randomly tilted."""
    z = rng.uniform(*dist)
    centre = np.array([z, rng.uniform(-0.4, 0.4) * z, rng.uniform(-0.25, 0.15) * z])
    # Board x along -y_l (right), board y along -z_l (down), board normal along +x_l.
    R0 = np.stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]], axis=1).astype(float)
    tilt = exp_so3(np.deg2rad(rng.uniform(-35, 35, 3)))
    R = tilt @ R0
    return R, centre
