"""Image undistortion through a precomputed remap table (no cv2.undistort)."""
from __future__ import annotations

import numpy as np

from ..geometry.projection import distort_normalized


def undistort_maps(K: np.ndarray, dist: np.ndarray, size: tuple[int, int], K_new: np.ndarray | None = None):
    """For every pixel of the rectified image, the source pixel in the distorted image."""
    W, H = size
    K_new = K if K_new is None else K_new
    v, u = np.mgrid[0:H, 0:W].astype(float)
    pts = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], axis=1) @ np.linalg.inv(K_new).T
    xd = distort_normalized(pts[:, :2], dist)
    src = xd @ K[:2, :2].T + K[:2, 2]
    return src[:, 0].reshape(H, W).astype(np.float32), src[:, 1].reshape(H, W).astype(np.float32)


def bilinear_remap(img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Pure-NumPy bilinear sampling (zero outside the image)."""
    H, W = img.shape[:2]
    x0 = np.floor(map_x).astype(int)
    y0 = np.floor(map_y).astype(int)
    ax, ay = map_x - x0, map_y - y0
    valid = (x0 >= 0) & (y0 >= 0) & (x0 < W - 1) & (y0 < H - 1)
    x0c, y0c = np.clip(x0, 0, W - 2), np.clip(y0, 0, H - 2)
    f = img.astype(float)
    if f.ndim == 3:
        ax, ay, valid = ax[..., None], ay[..., None], valid[..., None]
    out = (
        f[y0c, x0c] * (1 - ax) * (1 - ay)
        + f[y0c, x0c + 1] * ax * (1 - ay)
        + f[y0c + 1, x0c] * (1 - ax) * ay
        + f[y0c + 1, x0c + 1] * ax * ay
    )
    return np.where(valid, out, 0).astype(img.dtype)


def undistort_image(img: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    mx, my = undistort_maps(K, dist, (W, H))
    return bilinear_remap(img, mx, my)
