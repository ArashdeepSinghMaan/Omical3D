"""Tiny ray-caster for ground-truth stereo, RGB-D and LiDAR experiments.

Scenes are unions of planes and spheres with a procedural 3D texture defined
in world coordinates, so every camera and the LiDAR observe the same surface
appearance. Exact depth is returned with every render.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Plane:
    n: np.ndarray  # unit normal
    d: float  # n . X = d
    bounds: tuple | None = None  # optional axis-aligned (lo, hi) box clipping the plane


@dataclass
class Sphere:
    c: np.ndarray
    r: float


@dataclass
class Scene:
    planes: list = field(default_factory=list)
    spheres: list = field(default_factory=list)
    tex_dirs: np.ndarray | None = None
    tex_freq: np.ndarray | None = None
    tex_phase: np.ndarray | None = None

    @staticmethod
    def default(rng: np.random.Generator) -> "Scene":
        s = Scene()
        s.planes.append(Plane(np.array([0.0, -0.08, -1.0]) / np.linalg.norm([0.0, -0.08, -1.0]), -9.0))  # back wall
        s.planes.append(Plane(np.array([0.0, -1.0, 0.0]), -1.5))  # floor (y down in camera convention)
        box = Plane(np.array([0.3, 0.0, -1.0]) / np.linalg.norm([0.3, 0.0, -1.0]), -5.2, bounds=(np.array([-3.5, -1.2, 3]), np.array([-0.8, 1.5, 7])))
        s.planes.append(box)
        s.spheres.append(Sphere(np.array([1.3, 0.3, 4.6]), 0.9))
        s.spheres.append(Sphere(np.array([-0.2, 0.9, 3.6]), 0.55))
        s.spheres.append(Sphere(np.array([2.8, -0.8, 7.0]), 1.0))
        k = 48
        d = rng.normal(size=(k, 3))
        s.tex_dirs = d / np.linalg.norm(d, axis=1, keepdims=True)
        s.tex_freq = np.exp(rng.uniform(np.log(2.0), np.log(40.0), k))
        s.tex_phase = rng.uniform(0, 2 * np.pi, k)
        return s

    def texture(self, X: np.ndarray) -> np.ndarray:
        """Multi-scale sum of random plane waves, mapped into [0, 1]."""
        arg = (X @ self.tex_dirs.T) * self.tex_freq + self.tex_phase
        amp = 1.0 / np.sqrt(self.tex_freq)
        v = np.sin(arg) @ amp / np.sqrt(np.sum(amp**2) / 2)
        return np.clip(0.5 + 0.22 * v, 0, 1)

    def intersect(self, o: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Ray parameter of the first hit for rays o + s d (d: (N,3)); inf if none."""
        N = len(d)
        best = np.full(N, np.inf)
        for p in self.planes:
            den = d @ p.n
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (p.d - o @ p.n) / den
            s[(np.abs(den) < 1e-9) | (s <= 1e-6)] = np.inf
            if p.bounds is not None:
                X = o + s[:, None] * d
                lo, hi = p.bounds
                inside = np.all((X >= lo) & (X <= hi), axis=1)
                s[~inside] = np.inf
            best = np.minimum(best, s)
        for sp in self.spheres:
            oc = o - sp.c
            b = d @ oc
            c = oc @ oc - sp.r**2
            a = np.sum(d * d, axis=1)
            disc = b * b - a * c
            ok = disc >= 0
            s = np.full(N, np.inf)
            s[ok] = (-b[ok] - np.sqrt(disc[ok])) / a[ok]
            s[s <= 1e-6] = np.inf
            best = np.minimum(best, s)
        return best


def render(scene: Scene, K: np.ndarray, T_w_c: np.ndarray, size: tuple[int, int], supersample: int = 2):
    """Render (image uint8, z-depth float) for a pinhole camera with pose T_w_c."""
    W, H = size
    ss = supersample
    v, u = np.mgrid[0:H * ss, 0:W * ss].astype(float)
    u = (u + 0.5) / ss - 0.5
    v = (v + 0.5) / ss - 0.5
    rays_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1).reshape(-1, 3)
    R, o = T_w_c[:3, :3], T_w_c[:3, 3]
    rays_w = rays_c @ R.T
    s = scene.intersect(o, rays_w)
    hit = np.isfinite(s)
    X = o + np.where(hit, s, 0)[:, None] * rays_w
    shade = np.where(hit, scene.texture(X), 0.0)
    img = shade.reshape(H, ss, W, ss).mean(axis=(1, 3))
    depth = np.where(hit, s, np.inf).reshape(H * ss, W * ss)[ss // 2:: ss, ss // 2:: ss]  # z-depth since ray z = 1
    return (img * 255).round().astype(np.uint8), depth


def lidar_scan(
    scene: Scene,
    T_w_l: np.ndarray,
    rng: np.random.Generator,
    n_rings: int = 32,
    n_azimuth: int = 1024,
    v_fov_deg: tuple[float, float] = (-25.0, 15.0),
    range_noise: float = 0.01,
    max_range: float = 60.0,
    azimuth_limits_deg: tuple[float, float] | None = None,
):
    """Spinning multi-beam LiDAR in the sensor frame (x forward, y left, z up).

    Returns points (N,3) in the LiDAR frame and reflectivity (N,) derived from
    the same surface texture the cameras see, plus sensor noise.
    """
    el = np.deg2rad(np.linspace(*v_fov_deg, n_rings))
    lo, hi = (-180.0, 180.0) if azimuth_limits_deg is None else azimuth_limits_deg
    az = np.deg2rad(np.linspace(lo, hi, n_azimuth, endpoint=False))
    E, A = np.meshgrid(el, az, indexing="ij")
    d_l = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=-1).reshape(-1, 3)
    R, o = T_w_l[:3, :3], T_w_l[:3, 3]
    d_w = d_l @ R.T
    s = scene.intersect(o, d_w)
    ok = np.isfinite(s) & (s < max_range)
    rng_meas = s[ok] + rng.normal(scale=range_noise, size=ok.sum())
    P_l = d_l[ok] * rng_meas[:, None]
    X_w = o + d_w[ok] * s[ok][:, None]
    refl = np.clip(scene.texture(X_w) + rng.normal(scale=0.03, size=ok.sum()), 0, 1)
    return P_l, refl
