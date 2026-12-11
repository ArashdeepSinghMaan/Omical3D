"""Hand-eye calibration: solve AX = XB.

Eye-in-hand
    X = T_g_c (camera pose in the gripper frame). Inputs are gripper poses
    T_b_g (robot forward kinematics) and target poses T_c_t (from PnP).
Eye-to-hand
    X = T_b_c (camera pose in the robot base). The target rides on the
    gripper; pass the same inputs and ``eye_to_hand=True``.

Solvers: Tsai-Lenz (1989), Park-Martin (1994), Horaud-Dornaika (1995),
Daniilidis (1999) and a joint nonlinear refinement.
"""
from __future__ import annotations

import numpy as np

from ..geometry.se3 import inv_T, make_T
from ..geometry.so3 import exp_so3, log_so3, project_to_so3, rotmat_to_quat, quat_to_rotmat, skew, quat_multiply, quat_conjugate
from ..optimization import levenberg_marquardt


def relative_motions(T_b_g: list[np.ndarray], T_c_t: list[np.ndarray], eye_to_hand: bool = False, all_pairs: bool = True):
    """Build (A_k, B_k) motion pairs."""
    G = [inv_T(T) for T in T_b_g] if eye_to_hand else list(T_b_g)
    n = len(G)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)] if all_pairs else [(i, i + 1) for i in range(n - 1)]
    A, B = [], []
    for i, j in pairs:
        A.append(inv_T(G[j]) @ G[i])
        B.append(T_c_t[j] @ inv_T(T_c_t[i]))
    return A, B


def _solve_translation(A, B, R):
    """(R_A - I) t = R t_B - t_A, stacked least squares."""
    M = np.vstack([a[:3, :3] - np.eye(3) for a in A])
    v = np.concatenate([R @ b[:3, 3] - a[:3, 3] for a, b in zip(A, B)])
    return np.linalg.lstsq(M, v, rcond=None)[0]


def tsai_lenz(A, B) -> np.ndarray:
    def mrp(R):  # modified Rodrigues vector 2 sin(theta/2) * axis
        w = log_so3(R)
        th = np.linalg.norm(w)
        return np.zeros(3) if th < 1e-12 else 2 * np.sin(th / 2) * w / th

    S, v = [], []
    for a, b in zip(A, B):
        pa, pb = mrp(a[:3, :3]), mrp(b[:3, :3])
        S.append(skew(pa + pb))
        v.append(pb - pa)
    pc_ = np.linalg.lstsq(np.vstack(S), np.concatenate(v), rcond=None)[0]
    pc = 2 * pc_ / np.sqrt(1 + pc_ @ pc_)
    n2 = pc @ pc
    R = (1 - n2 / 2) * np.eye(3) + 0.5 * (np.outer(pc, pc) + np.sqrt(4 - n2) * skew(pc))
    R = project_to_so3(R)
    return make_T(R, _solve_translation(A, B, R))


def park_martin(A, B) -> np.ndarray:
    M = np.zeros((3, 3))
    for a, b in zip(A, B):
        M += np.outer(log_so3(b[:3, :3]), log_so3(a[:3, :3]))
    w, V = np.linalg.eigh(M.T @ M)
    R = V @ np.diag(1 / np.sqrt(w)) @ V.T @ M.T
    R = project_to_so3(R)
    return make_T(R, _solve_translation(A, B, R))


def _Lq(q):
    w, x, y, z = q
    return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])


def _Rq(q):
    w, x, y, z = q
    return np.array([[w, -x, -y, -z], [x, w, z, -y], [y, -z, w, x], [z, y, -x, w]])


def horaud(A, B) -> np.ndarray:
    """Quaternion formulation: q_A * q_X = q_X * q_B, solved as a 4x4 eigenproblem."""
    rows = []
    for a, b in zip(A, B):
        qa, qb = rotmat_to_quat(a[:3, :3]), rotmat_to_quat(b[:3, :3])
        if qa[0] * qb[0] < 0:
            qb = -qb
        rows.append(_Lq(qa) - _Rq(qb))
    _, _, Vt = np.linalg.svd(np.vstack(rows))
    R = quat_to_rotmat(Vt[-1])
    return make_T(R, _solve_translation(A, B, R))


def _dual_quat(T):
    q = rotmat_to_quat(T[:3, :3])
    t = np.concatenate([[0.0], T[:3, 3]])
    return q, 0.5 * quat_multiply(t, q)


def daniilidis(A, B) -> np.ndarray:
    """Simultaneous rotation + translation via dual quaternions and SVD."""
    rows = []
    for a, b in zip(A, B):
        qa, qa_ = _dual_quat(a)
        qb, qb_ = _dual_quat(b)
        if qa[0] * qb[0] < 0:
            qb, qb_ = -qb, -qb_
        av, a_v, bv, b_v = qa[1:], qa_[1:], qb[1:], qb_[1:]
        S = np.zeros((6, 8))
        S[:3, 0] = av - bv
        S[:3, 1:4] = skew(av + bv)
        S[3:, 0] = a_v - b_v
        S[3:, 1:4] = skew(a_v + b_v)
        S[3:, 4] = av - bv
        S[3:, 5:8] = skew(av + bv)
        rows.append(S)
    _, _, Vt = np.linalg.svd(np.vstack(rows))
    v7, v8 = Vt[-2], Vt[-1]
    u1, w1, u2, w2 = v7[:4], v7[4:], v8[:4], v8[4:]
    a = u1 @ w1
    b = u1 @ w2 + u2 @ w1
    c = u2 @ w2
    if abs(a) < 1e-12:
        ss = [-c / b]
    else:
        disc = max(b * b - 4 * a * c, 0.0)
        ss = [(-b + np.sqrt(disc)) / (2 * a), (-b - np.sqrt(disc)) / (2 * a)]
    vals = [s * s * (u1 @ u1) + 2 * s * (u1 @ u2) + u2 @ u2 for s in ss]
    k = int(np.argmax(vals))
    s = ss[k]
    l2 = 1 / np.sqrt(vals[k])
    l1 = s * l2
    q = l1 * u1 + l2 * u2
    q_ = l1 * w1 + l2 * w2
    R = quat_to_rotmat(q)
    t = 2 * quat_multiply(q_, quat_conjugate(q))[1:]
    return make_T(R, t)


def refine_nonlinear(A, B, X0, rot_weight: float = 1.0) -> np.ndarray:
    """Joint LM on sum |log(A X B^-1 X^-1)|^2 style residuals (rotation + translation of AX - XB)."""

    def res(x):
        X = make_T(exp_so3(x[:3]), x[3:])
        r = []
        for a, b in zip(A, B):
            L, Rr = a @ X, X @ b
            r.append(rot_weight * log_so3(L[:3, :3] @ Rr[:3, :3].T))
            r.append(L[:3, 3] - Rr[:3, 3])
        return np.concatenate(r)

    x0 = np.concatenate([log_so3(X0[:3, :3]), X0[:3, 3]])
    out = levenberg_marquardt(res, x0)
    return make_T(exp_so3(out.x[:3]), out.x[3:])


METHODS = {"tsai_lenz": tsai_lenz, "park_martin": park_martin, "horaud": horaud, "daniilidis": daniilidis}


def calibrate_hand_eye(T_b_g, T_c_t, method: str = "park_martin", eye_to_hand: bool = False, refine: bool = False):
    A, B = relative_motions(T_b_g, T_c_t, eye_to_hand)
    X = METHODS[method](A, B)
    if refine:
        X = refine_nonlinear(A, B, X)
    return X
