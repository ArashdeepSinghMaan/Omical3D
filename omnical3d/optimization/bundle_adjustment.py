"""Sparse bundle adjustment with analytic Jacobians and the Schur complement.

State: world-to-camera poses T_c_w (left-perturbed, 6 DoF each) and 3D landmarks.
Observation k: camera ``cam[k]`` sees landmark ``pt[k]`` at pixel ``uv[k]``.
The reduced camera system S = H_cc - H_cp H_pp^-1 H_pc is solved densely,
landmarks are back-substituted; LM damping handles the gauge freedom.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from ..geometry.so3 import exp_so3, skew_batch
from .robust import RobustLoss, TrivialLoss


@dataclass
class BAResult:
    poses: np.ndarray  # (C,4,4) T_c_w
    points: np.ndarray  # (P,3)
    rmse_init: float
    rmse: float
    iterations: int
    history: list


def _residuals(poses, points, cam, pt, uv, K):
    R = poses[cam, :3, :3]
    t = poses[cam, :3, 3]
    Xc = np.einsum("nij,nj->ni", R, points[pt]) + t
    valid = Xc[:, 2] > 1e-3  # observations behind the camera are masked out (zero residual)
    z = np.where(valid, Xc[:, 2], 1.0)
    pred = np.stack([K[0, 0] * Xc[:, 0] / z + K[0, 2], K[1, 1] * Xc[:, 1] / z + K[1, 2]], axis=1)
    r = np.where(valid[:, None], pred - uv, 0.0)
    Xc = np.where(valid[:, None], Xc, np.array([0.0, 0.0, 1.0]))
    return r, Xc


def bundle_adjust(
    poses: np.ndarray,
    points: np.ndarray,
    cam: np.ndarray,
    pt: np.ndarray,
    uv: np.ndarray,
    K: np.ndarray,
    fixed_cams: tuple[int, ...] = (0,),
    loss: RobustLoss | None = None,
    max_iter: int = 30,
    tol: float = 1e-10,
) -> BAResult:
    loss = loss or TrivialLoss()
    poses, points = poses.copy(), points.copy()
    C, P = len(poses), len(points)
    free = np.ones(C, bool)
    free[list(fixed_cams)] = False
    cidx = -np.ones(C, int)
    cidx[free] = np.arange(free.sum())
    nc = int(free.sum())
    fx, fy = K[0, 0], K[1, 1]
    # Sparsity pattern of the camera-landmark block Hcp (one 6x3 block per observation)
    fo = np.flatnonzero(free[cam])
    dense_schur = 18 * nc * P <= 4e7  # dense BLAS products are faster for small/medium problems
    bi, bj = np.meshgrid(np.arange(6), np.arange(3), indexing="ij")
    rows_cp = (6 * cidx[cam[fo]][:, None, None] + bi[None]).ravel()
    cols_cp = (3 * pt[fo][:, None, None] + bj[None]).ravel()
    pi, pj = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
    rows_pp = (3 * np.arange(P)[:, None, None] + pi[None]).ravel()
    cols_pp = (3 * np.arange(P)[:, None, None] + pj[None]).ravel()

    def cost_of(r):
        s = np.sum(r**2, axis=1)
        return float(np.sum(loss.rho(s)))

    r, Xc = _residuals(poses, points, cam, pt, uv, K)
    cost = cost_of(r)
    rmse0 = float(np.sqrt(np.mean(np.sum(r**2, axis=1))))
    hist = [rmse0]
    lam = 1e-4
    it = 0
    for it in range(1, max_iter + 1):
        x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        Jproj = np.zeros((len(cam), 2, 3))
        Jproj[:, 0, 0] = fx / z
        Jproj[:, 0, 2] = -fx * x / z**2
        Jproj[:, 1, 1] = fy / z
        Jproj[:, 1, 2] = -fy * y / z**2
        dXc_dxi = np.concatenate([np.broadcast_to(np.eye(3), (len(cam), 3, 3)), -skew_batch(Xc)], axis=2)
        Jc = np.einsum("nij,njk->nik", Jproj, dXc_dxi)  # (n,2,6)
        Jp = np.einsum("nij,njk->nik", Jproj, poses[cam, :3, :3])  # (n,2,3)
        w = loss.weight(np.sum(r**2, axis=1))
        Jc_w, Jp_w = Jc * w[:, None, None], Jp * w[:, None, None]
        Hcc = np.zeros((C, 6, 6))
        np.add.at(Hcc, cam, np.einsum("nij,nik->njk", Jc_w, Jc))
        Hpp = np.zeros((P, 3, 3))
        np.add.at(Hpp, pt, np.einsum("nij,nik->njk", Jp_w, Jp))
        gc = np.zeros((C, 6))
        np.add.at(gc, cam, np.einsum("nij,ni->nj", Jc_w, r))
        gp = np.zeros((P, 3))
        np.add.at(gp, pt, np.einsum("nij,ni->nj", Jp_w, r))
        Hcp_obs = np.einsum("nij,nik->njk", Jc_w, Jp)  # (n,6,3)
        if dense_schur:
            Hcp_dense = np.zeros((nc, 6, P, 3))
            Hcp_dense[cidx[cam[fo]], :, pt[fo], :] = Hcp_obs[fo]  # one observation per (camera, landmark)

        while True:
            Hcc_d = Hcc + lam * np.einsum("nii->ni", Hcc)[:, :, None] * np.eye(6) + 1e-12 * np.eye(6)
            Hpp_d = Hpp + lam * np.einsum("nii->ni", Hpp)[:, :, None] * np.eye(3) + 1e-12 * np.eye(3)
            Hpp_inv = np.linalg.inv(Hpp_d)
            # Reduced camera system S dc = b (Schur complement on the landmarks),
            # S = Hcc - Hcp Hpp^-1 Hpc assembled with sparse block products.
            fc = np.flatnonzero(free)
            if dense_schur:
                Y4 = np.einsum("aipj,pjk->aipk", Hcp_dense, Hpp_inv)
                Y = Y4.reshape(6 * nc, 3 * P)
                S = -(Y @ Hcp_dense.reshape(6 * nc, 3 * P).T)
            else:
                Hcp_sp = csr_matrix((Hcp_obs[fo].ravel(), (rows_cp, cols_cp)), shape=(6 * nc, 3 * P))
                Hpp_inv_sp = csr_matrix((Hpp_inv.ravel(), (rows_pp, cols_pp)), shape=(3 * P, 3 * P))
                Y = Hcp_sp @ Hpp_inv_sp
                S = -(Y @ Hcp_sp.T).toarray()
            S4 = S.reshape(nc, 6, nc, 6)
            S4[np.arange(nc), :, np.arange(nc), :] += Hcc_d[fc]
            b = -gc[fc].ravel() + Y @ gp.ravel()
            dc = np.linalg.solve(S, b)
            dcam = np.zeros((C, 6))
            dcam[free] = dc.reshape(-1, 6)
            # back-substitution: dp = Hpp^-1 (-gp - sum_k Hcp_obs[k]^T dcam[cam[k]])
            rhs = -gp.copy()
            np.add.at(rhs, pt, -np.einsum("nji,nj->ni", Hcp_obs, dcam[cam]))
            dp = np.einsum("nij,nj->ni", Hpp_inv, rhs)
            new_poses = poses.copy()
            for c in np.flatnonzero(free):
                dT = np.eye(4)
                dR = exp_so3(dcam[c, 3:])
                dT[:3, :3] = dR
                dT[:3, 3] = dcam[c, :3]
                new_poses[c] = dT @ poses[c]
            new_points = points + dp
            r_new, Xc_new = _residuals(new_poses, new_points, cam, pt, uv, K)
            new_cost = cost_of(r_new)
            if new_cost < cost:
                rel = (cost - new_cost) / cost
                poses, points, r, Xc, cost = new_poses, new_points, r_new, Xc_new, new_cost
                lam = max(lam / 5, 1e-10)
                hist.append(float(np.sqrt(np.mean(np.sum(r**2, axis=1)))))
                break
            lam *= 10
            if lam > 1e8:
                rel = 0.0
                break
        if rel < tol or lam > 1e8:
            break
    return BAResult(poses, points, rmse0, float(np.sqrt(np.mean(np.sum(r**2, axis=1)))), it, hist)
