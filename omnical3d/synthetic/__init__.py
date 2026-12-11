"""Synthetic scenes with exact ground truth for every experiment.

Every generator takes an explicit ``numpy.random.Generator`` so experiments
are reproducible from a seed.
"""
from __future__ import annotations

import numpy as np

from ..geometry.projection import make_K, project
from ..geometry.se3 import inv_T, look_at, make_T, transform_points
from ..geometry.so3 import exp_so3, random_rotation

DEFAULT_K = make_K(800.0, 790.0, 652.0, 361.0)
DEFAULT_DIST = np.array([-0.28, 0.09, 0.0012, -0.0008, -0.012])
IMAGE_SIZE = (1280, 720)


def checkerboard_points(rows: int = 7, cols: int = 10, square: float = 0.03) -> np.ndarray:
    """Inner-corner grid on the z=0 plane of the target frame (N,3), in metres."""
    xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
    return np.stack([xs.ravel() * square, ys.ravel() * square, np.zeros(xs.size)], axis=1)


def random_board_views(
    rng: np.random.Generator,
    board: np.ndarray,
    n_views: int,
    K: np.ndarray = DEFAULT_K,
    dist: np.ndarray | None = DEFAULT_DIST,
    image_size: tuple[int, int] = IMAGE_SIZE,
    distance: tuple[float, float] = (0.35, 0.7),
    max_tilt_deg: float = 40.0,
    lateral: tuple[float, float] = (0.12, 0.08),
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Random target poses (R_c_b, t_c_b) whose projection fully lies inside the image.

    ``lateral`` bounds the board-centre offset as a fraction of depth (x, y); larger values
    push boards toward the image borders, which is what constrains higher-order distortion.
    """
    W, H = image_size
    centre = board.mean(axis=0)
    views = []
    while len(views) < n_views:
        R = exp_so3(np.deg2rad(rng.uniform(-max_tilt_deg, max_tilt_deg, 3)) * np.array([1, 1, 0.5]))
        z = rng.uniform(*distance)
        offset = np.array([rng.uniform(-lateral[0], lateral[0]) * z, rng.uniform(-lateral[1], lateral[1]) * z, z])
        t = offset - R @ centre
        Pc = board @ R.T + t
        if np.any(Pc[:, 2] < 0.1):
            continue
        uv = project(board, K, R, t, dist)
        margin = 15
        if np.all((uv[:, 0] > margin) & (uv[:, 0] < W - margin) & (uv[:, 1] > margin) & (uv[:, 1] < H - margin)):
            views.append((R, t))
    return views


def random_points_in_box(rng, n, lo=(-2, -2, 4), hi=(2, 2, 8)) -> np.ndarray:
    return rng.uniform(lo, hi, size=(n, 3))


def two_view_scene(rng: np.random.Generator, n_points: int = 200, baseline: float = 0.5):
    """World points in front of two cameras. Camera 1 is the world frame.

    Returns (X, R, t) where [R|t] maps camera-1 coordinates into camera-2.
    """
    X = random_points_in_box(rng, n_points)
    R = random_rotation(rng, max_angle=np.deg2rad(15))
    c2 = rng.normal(size=3)
    c2 = c2 / np.linalg.norm(c2) * baseline
    t = -R @ c2
    return X, R, t


def add_pixel_noise(rng: np.random.Generator, uv: np.ndarray, sigma: float) -> np.ndarray:
    return uv + rng.normal(scale=sigma, size=uv.shape)


def make_room_pointcloud(rng: np.random.Generator, n: int = 6000) -> np.ndarray:
    """Box-shaped room with a few interior boxes: rich in planar structure for ICP / LiDAR."""
    pts = []
    per = n // 8
    # floor + three walls
    pts.append(np.c_[rng.uniform(-4, 4, per), rng.uniform(-4, 4, per), np.zeros(per)])
    pts.append(np.c_[rng.uniform(-4, 4, per), np.full(per, 4.0), rng.uniform(0, 3, per)])
    pts.append(np.c_[np.full(per, -4.0), rng.uniform(-4, 4, per), rng.uniform(0, 3, per)])
    pts.append(np.c_[np.full(per, 4.0), rng.uniform(-4, 4, per), rng.uniform(0, 3, per)])
    # interior boxes
    for cx, cy, sx, sy, sz in [(1.2, 1.0, 0.8, 0.6, 1.0), (-1.5, -0.5, 0.5, 1.2, 0.7), (0.3, -2.0, 1.0, 0.4, 1.5)]:
        m = per // 3 * 4 // 3
        face = rng.integers(0, 5, m)
        u, v = rng.uniform(-0.5, 0.5, m), rng.uniform(-0.5, 0.5, m)
        p = np.zeros((m, 3))
        for f in range(5):
            s = face == f
            if f == 0:
                p[s] = np.c_[u[s] * sx, v[s] * sy, np.full(s.sum(), sz)]
            elif f in (1, 2):
                p[s] = np.c_[np.full(s.sum(), (0.5 if f == 1 else -0.5) * sx), u[s] * sy, (v[s] + 0.5) * sz]
            else:
                p[s] = np.c_[u[s] * sx, np.full(s.sum(), (0.5 if f == 3 else -0.5) * sy), (v[s] + 0.5) * sz]
        pts.append(p + np.array([cx, cy, 0.0]))
    return np.vstack(pts)


__all__ = [
    "DEFAULT_K", "DEFAULT_DIST", "IMAGE_SIZE", "checkerboard_points", "random_board_views",
    "random_points_in_box", "two_view_scene", "add_pixel_noise", "make_room_pointcloud",
    "look_at", "make_T", "inv_T", "transform_points",
]
