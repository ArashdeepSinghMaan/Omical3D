"""Fundamental / essential matrix estimation and decomposition.

* ``eight_point`` (raw and Hartley-normalised) for F.
* ``five_point`` (Nister/Stewenius via a 10x10 action matrix) for E.
* ``decompose_essential`` + cheirality check -> (R, t).
* Sampson and symmetric epipolar distances.
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from ..geometry.numerical import hartley_normalize, nullspace_vector
from ..geometry.so3 import skew


def _h(x):
    return np.hstack([x, np.ones((len(x), 1))])


def enforce_rank2(F: np.ndarray) -> np.ndarray:
    U, s, Vt = np.linalg.svd(F)
    s[2] = 0
    return U @ np.diag(s) @ Vt


def enforce_essential(E: np.ndarray) -> np.ndarray:
    U, s, Vt = np.linalg.svd(E)
    m = (s[0] + s[1]) / 2
    return U @ np.diag([m, m, 0]) @ Vt


def _epipolar_rows(x1, x2):
    return np.stack(
        [
            x2[:, 0] * x1[:, 0], x2[:, 0] * x1[:, 1], x2[:, 0],
            x2[:, 1] * x1[:, 0], x2[:, 1] * x1[:, 1], x2[:, 1],
            x1[:, 0], x1[:, 1], np.ones(len(x1)),
        ],
        axis=1,
    )


def eight_point(x1: np.ndarray, x2: np.ndarray, normalize: bool = True) -> np.ndarray:
    """F with x2^T F x1 = 0 from N >= 8 correspondences."""
    if normalize:
        n1, T1 = hartley_normalize(x1)
        n2, T2 = hartley_normalize(x2)
    else:
        n1, n2, T1, T2 = x1, x2, np.eye(3), np.eye(3)
    F = nullspace_vector(_epipolar_rows(n1, n2)).reshape(3, 3)
    F = enforce_rank2(F)
    F = T2.T @ F @ T1
    return F / np.linalg.norm(F)


def sampson_distance(F: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """First-order geometric error (squared), in the units of x^2."""
    X1, X2 = _h(x1), _h(x2)
    Fx1 = X1 @ F.T
    Ftx2 = X2 @ F
    num = np.sum(X2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return num / np.maximum(den, 1e-300)


def symmetric_epipolar_distance(F, x1, x2) -> np.ndarray:
    """Mean of point-to-epipolar-line distances in both images (pixels)."""
    X1, X2 = _h(x1), _h(x2)
    l2 = X1 @ F.T
    l1 = X2 @ F
    e = np.abs(np.sum(X2 * l2, axis=1))
    d2 = e / np.linalg.norm(l2[:, :2], axis=1)
    d1 = e / np.linalg.norm(l1[:, :2], axis=1)
    return 0.5 * (d1 + d2)


def epipolar_lines(F: np.ndarray, x: np.ndarray, which: int = 2) -> np.ndarray:
    """Lines (a,b,c) in image ``which`` for points in the other image."""
    X = _h(x)
    return X @ F.T if which == 2 else X @ F


def epipoles(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e1 = nullspace_vector(F)
    e2 = nullspace_vector(F.T)
    return e1 / e1[2], e2 / e2[2]


def fundamental_from_essential(E, K1, K2):
    return np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)


def essential_from_pose(R, t):
    return skew(t) @ R


# ----------------------------------------------------------------------------
# Five-point algorithm
# ----------------------------------------------------------------------------
# Polynomials in (x, y, z) up to degree 3 are stored as coefficient vectors over
# MONOMIALS. Cubic monomials come first so Gauss-Jordan elimination expresses
# each of them in terms of the 10 monomials of degree <= 2, which form a basis
# of the quotient ring; multiplication by x then yields a 10x10 action matrix.

def _monomials():
    cub = [m for m in _all_exps(3)]
    low = [m for d in (2, 1, 0) for m in _all_exps(d)]
    return cub + low


def _all_exps(d):
    out = []
    for c in combinations_with_replacement(range(3), d):
        e = [0, 0, 0]
        for i in c:
            e[i] += 1
        out.append(tuple(e))
    return out


MONOS = _monomials()
MIDX = {m: i for i, m in enumerate(MONOS)}
_BASIS = MONOS[10:]  # x^2, xy, xz, y^2, yz, z^2, x, y, z, 1


def _poly_mul(p: dict, q: dict) -> dict:
    out: dict = {}
    for ma, ca in p.items():
        for mb, cb in q.items():
            m = (ma[0] + mb[0], ma[1] + mb[1], ma[2] + mb[2])
            out[m] = out.get(m, 0.0) + ca * cb
    return out


def _poly_add(p: dict, q: dict, s: float = 1.0) -> dict:
    out = dict(p)
    for m, c in q.items():
        out[m] = out.get(m, 0.0) + s * c
    return out


def _five_point_system(x1n, x2n):
    Q = _epipolar_rows(x1n, x2n)
    _, _, Vt = np.linalg.svd(Q)
    X, Y, Z, W = (Vt[i].reshape(3, 3) for i in (5, 6, 7, 8))
    # E = x X + y Y + z Z + W, entries as linear polynomials
    E = [[{(1, 0, 0): X[i, j], (0, 1, 0): Y[i, j], (0, 0, 1): Z[i, j], (0, 0, 0): W[i, j]} for j in range(3)] for i in range(3)]

    def matmul(A, B):
        return [[_poly_add(_poly_add(_poly_mul(A[i][0], B[0][j]), _poly_mul(A[i][1], B[1][j])), _poly_mul(A[i][2], B[2][j])) for j in range(3)] for i in range(3)]

    Et = [[E[j][i] for j in range(3)] for i in range(3)]
    EEt = matmul(E, Et)
    tr = _poly_add(_poly_add(EEt[0][0], EEt[1][1]), EEt[2][2])
    EEtE = matmul(EEt, E)
    eqs = []
    for i in range(3):
        for j in range(3):
            p = {m: 2 * c for m, c in EEtE[i][j].items()}
            eqs.append(_poly_add(p, _poly_mul(tr, E[i][j]), -1.0))
    det = _poly_add(
        _poly_add(
            _poly_mul(E[0][0], _poly_add(_poly_mul(E[1][1], E[2][2]), _poly_mul(E[1][2], E[2][1]), -1)),
            _poly_mul(E[0][1], _poly_add(_poly_mul(E[1][0], E[2][2]), _poly_mul(E[1][2], E[2][0]), -1)),
            -1,
        ),
        _poly_mul(E[0][2], _poly_add(_poly_mul(E[1][0], E[2][1]), _poly_mul(E[1][1], E[2][0]), -1)),
    )
    eqs.append(det)
    M = np.zeros((10, 20))
    for r, p in enumerate(eqs):
        for m, c in p.items():
            M[r, MIDX[m]] += c
    return M, X, Y, Z, W


def five_point(x1n: np.ndarray, x2n: np.ndarray) -> list[np.ndarray]:
    """All real essential matrices consistent with 5 correspondences in normalised coordinates."""
    M, X, Y, Z, W = _five_point_system(x1n, x2n)
    try:
        Bm = np.linalg.solve(M[:, :10], M[:, 10:])  # cubic_k = -Bm[k] @ basis
    except np.linalg.LinAlgError:
        return []
    cubic_row = {MONOS[k]: -Bm[k] for k in range(10)}
    # Action matrix of multiplication by x on the basis: (x * b_j) as a vector over the basis.
    A = np.zeros((10, 10))
    for j, b in enumerate(_BASIS):
        xb = (b[0] + 1, b[1], b[2])
        if sum(xb) == 3:
            A[j] = cubic_row[xb]
        else:
            A[j, _BASIS.index(xb)] = 1.0
    # For a solution s, A @ v(s) = x(s) v(s) with v the vector of basis monomials.
    vals, vecs = np.linalg.eig(A)
    sols = []
    for k in range(10):
        if abs(vals[k].imag) > 1e-8 * max(1, abs(vals[k].real)):
            continue
        v = vecs[:, k].real
        if abs(v[9]) < 1e-12:
            continue
        v = v / v[9]
        x, y, z = v[6], v[7], v[8]
        Ek = x * X + y * Y + z * Z + W
        sols.append(Ek / np.linalg.norm(Ek))
    return sols


def decompose_essential(E: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Four (R, t) candidates with unit-norm t."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    Wm = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    R1, R2 = U @ Wm @ Vt, U @ Wm.T @ Vt
    t = U[:, 2]
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


def recover_pose(E: np.ndarray, x1n: np.ndarray, x2n: np.ndarray):
    """Pick the decomposition that puts the most triangulated points in front of both cameras."""
    from .triangulation import triangulate_linear

    best, best_count = None, -1
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    for R, t in decompose_essential(E):
        P2 = np.hstack([R, t.reshape(3, 1)])
        X = triangulate_linear(P1, P2, x1n, x2n)
        z1 = X[:, 2]
        z2 = (X @ R.T + t)[:, 2]
        count = int(np.sum((z1 > 0) & (z2 > 0)))
        if count > best_count:
            best, best_count = (R, t), count
    return best[0], best[1], best_count
