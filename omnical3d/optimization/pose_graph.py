"""SE(3) pose-graph optimisation (Levenberg-Marquardt, block-sparse numerical Jacobians).

Nodes are poses T_w_i. An edge (i, j, Z_ij, Omega) measures T_i_j; its residual
is e = log(Z_ij^-1 T_w_i^-1 T_w_j) in R^6, weighted by the square-root information.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from ..geometry.se3 import exp_se3, inv_T, log_se3


@dataclass
class Edge:
    i: int
    j: int
    Z: np.ndarray
    sqrt_info: np.ndarray  # 6x6 upper-triangular such that Omega = L^T L


@dataclass
class PoseGraphResult:
    poses: np.ndarray
    chi2_init: float
    chi2: float
    iterations: int


def _edge_residual(Ti, Tj, e: Edge):
    return e.sqrt_info @ log_se3(inv_T(e.Z) @ inv_T(Ti) @ Tj)


def optimize_pose_graph(poses: np.ndarray, edges: list[Edge], fixed: tuple[int, ...] = (0,), max_iter: int = 30, eps: float = 1e-6):
    poses = poses.copy()
    N = len(poses)
    free = np.ones(N, bool)
    free[list(fixed)] = False
    idx = -np.ones(N, int)
    idx[free] = np.arange(free.sum())
    n = 6 * int(free.sum())

    def chi2(P):
        return float(sum(np.sum(_edge_residual(P[e.i], P[e.j], e) ** 2) for e in edges))

    cost0 = cost = chi2(poses)
    lam = 1e-4
    it = 0
    for it in range(1, max_iter + 1):
        rows, cols, vals = [], [], []
        g = np.zeros(n)
        Hdiag = np.zeros(n)
        Hblocks = {}
        for e in edges:
            r = _edge_residual(poses[e.i], poses[e.j], e)
            Js = {}
            for node in (e.i, e.j):
                if not free[node]:
                    continue
                J = np.zeros((6, 6))
                for k in range(6):
                    d = np.zeros(6)
                    d[k] = eps
                    Pp = poses.copy()
                    Pm = poses.copy()
                    Pp[node] = exp_se3(d) @ poses[node]
                    Pm[node] = exp_se3(-d) @ poses[node]
                    J[:, k] = (_edge_residual(Pp[e.i], Pp[e.j], e) - _edge_residual(Pm[e.i], Pm[e.j], e)) / (2 * eps)
                Js[node] = J
            for a, Ja in Js.items():
                ia = idx[a]
                g[6 * ia: 6 * ia + 6] += Ja.T @ r
                for b, Jb in Js.items():
                    key = (idx[a], idx[b])
                    Hblocks[key] = Hblocks.get(key, 0) + Ja.T @ Jb
        for (a, b), blk in Hblocks.items():
            ii, jj = np.meshgrid(np.arange(6 * a, 6 * a + 6), np.arange(6 * b, 6 * b + 6), indexing="ij")
            rows.append(ii.ravel())
            cols.append(jj.ravel())
            vals.append(blk.ravel())
            if a == b:
                Hdiag[6 * a: 6 * a + 6] = np.diag(blk)
        H = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        while True:
            D = csr_matrix((lam * np.maximum(Hdiag, 1e-9), (np.arange(n), np.arange(n))), shape=(n, n))
            dx = spsolve((H + D).tocsc(), -g)
            new = poses.copy()
            for k in np.flatnonzero(free):
                new[k] = exp_se3(dx[6 * idx[k]: 6 * idx[k] + 6]) @ poses[k]
            c = chi2(new)
            if c < cost:
                rel = (cost - c) / max(cost, 1e-300)
                poses, cost = new, c
                lam = max(lam / 5, 1e-12)
                break
            lam *= 10
            if lam > 1e10:
                rel = 0
                break
        if rel < 1e-10 or lam > 1e10:
            break
    return PoseGraphResult(poses, cost0, cost, it)
