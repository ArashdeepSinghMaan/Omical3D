"""Dense stereo correspondence: SAD block matching and Semi-Global Matching.

Both operate on rectified 8-bit grayscale images and return float32 disparity
maps (left reference, invalid = -1). Pure NumPy; an optional C++ kernel for the
SGM aggregation lives in ``cpp/`` and is used when it has been built.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter


def _census(img: np.ndarray, r: int = 3) -> np.ndarray:
    """Census transform on a (2r+1)^2 window -> uint64 bit strings."""
    H, W = img.shape
    pad = np.pad(img, r, mode="edge").astype(np.int16)
    c = img.astype(np.int16)
    out = np.zeros((H, W), np.uint64)
    bit = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            nb = pad[r + dy: r + dy + H, r + dx: r + dx + W]
            out |= (nb < c).astype(np.uint64) << np.uint64(bit)
            bit += 1
    return out


def _popcount64(x: np.ndarray) -> np.ndarray:
    return np.bitwise_count(x).astype(np.uint8) if hasattr(np, "bitwise_count") else np.unpackbits(x.view(np.uint8), axis=-1).sum(-1)


def cost_volume_sad(left: np.ndarray, right: np.ndarray, max_disp: int, block: int) -> np.ndarray:
    H, W = left.shape
    L, R = left.astype(np.float32), right.astype(np.float32)
    C = np.full((H, W, max_disp), np.float32(1e4))
    for d in range(max_disp):
        diff = np.abs(L[:, d:] - R[:, : W - d])
        C[:, d:, d] = uniform_filter(diff, size=block, mode="nearest")
    return C


def cost_volume_census(left: np.ndarray, right: np.ndarray, max_disp: int, r: int = 3) -> np.ndarray:
    cl, cr = _census(left, r), _census(right, r)
    H, W = left.shape
    C = np.full((H, W, max_disp), np.uint8((2 * r + 1) ** 2), dtype=np.uint8)
    for d in range(max_disp):
        C[:, d:, d] = _popcount64(cl[:, d:] ^ cr[:, : W - d])
    return C


def _subpixel(C: np.ndarray, d: np.ndarray) -> np.ndarray:
    H, W, D = C.shape
    dc = np.clip(d, 1, D - 2)
    ii, jj = np.mgrid[0:H, 0:W]
    c0 = C[ii, jj, dc - 1].astype(np.float32)
    c1 = C[ii, jj, dc].astype(np.float32)
    c2 = C[ii, jj, dc + 1].astype(np.float32)
    den = c0 - 2 * c1 + c2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den > 1e-6, (c0 - c2) / (2 * den), 0.0)
    out = dc + np.clip(off, -0.5, 0.5)
    return np.where((d >= 1) & (d <= D - 2), out, d).astype(np.float32)


def _lr_check(dl: np.ndarray, dr: np.ndarray, tol: float = 1.0) -> np.ndarray:
    H, W = dl.shape
    jj = np.arange(W)[None, :].repeat(H, 0)
    xr = np.clip(np.round(jj - dl).astype(int), 0, W - 1)
    ii = np.arange(H)[:, None].repeat(W, 1)
    bad = np.abs(dl - dr[ii, xr]) > tol
    out = dl.copy()
    out[bad] = -1
    return out


def block_matching(left, right, max_disp: int = 64, block: int = 9, lr_check: bool = True, uniqueness: float = 0.05):
    """Winner-take-all SAD block matching with sub-pixel refinement and LR consistency."""
    C = cost_volume_sad(left, right, max_disp, block)
    d = np.argmin(C, axis=2)
    disp = _subpixel(C, d)
    # uniqueness: best cost must beat second best (outside +-1) by a margin
    Cs = np.sort(C, axis=2)
    disp[Cs[..., 1] * (1 - uniqueness) < Cs[..., 0]] = -1
    disp[:, :max_disp] = -1
    if lr_check:
        Cr = _right_cost_from_left(C)
        dr = _subpixel(Cr, np.argmin(Cr, axis=2))
        disp = _lr_check(disp, dr)
    return disp


def _right_cost_from_left(C: np.ndarray) -> np.ndarray:
    """Re-index a left-reference cost volume to right-reference: Cr[y, x, d] = C[y, x + d, d]."""
    H, W, D = C.shape
    Cr = np.full_like(C, C.max())
    for d in range(D):
        Cr[:, : W - d, d] = C[:, d:, d]
    return Cr


# ----------------------------------------------------------------------------
# Semi-Global Matching (Hirschmuller 2008)
# ----------------------------------------------------------------------------

_LIB = None


def _load_cpp():
    global _LIB
    if _LIB is not None:
        return _LIB or None
    here = Path(__file__).resolve().parents[2] / "cpp" / "build"
    for name in ("libomnical_sgm.so", "libomnical_sgm.dylib"):
        p = here / name
        if p.exists():
            lib = ctypes.CDLL(str(p))
            lib.sgm_aggregate.argtypes = [
                np.ctypeslib.ndpointer(np.uint16, flags="C"), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, np.ctypeslib.ndpointer(np.uint32, flags="C"),
            ]
            _LIB = lib
            return lib
    _LIB = False
    return None


def _aggregate_path_numpy(C: np.ndarray, P1: float, P2: float, axis: int, reverse: bool) -> np.ndarray:
    """Aggregate along one scan direction; C is (H, W, D) float32."""
    Cm = np.moveaxis(C, axis, 0)
    if reverse:
        Cm = Cm[::-1]
    L = np.empty_like(Cm)
    L[0] = Cm[0]
    for i in range(1, Cm.shape[0]):
        prev = L[i - 1]
        mn = prev.min(axis=-1, keepdims=True)
        up = np.empty_like(prev)
        up[..., :-1] = prev[..., 1:]
        up[..., -1] = np.inf
        dn = np.empty_like(prev)
        dn[..., 1:] = prev[..., :-1]
        dn[..., 0] = np.inf
        best = np.minimum(np.minimum(prev, mn + P2), np.minimum(up, dn) + P1)
        L[i] = Cm[i] + best - mn
    if reverse:
        L = L[::-1]
    return np.moveaxis(L, 0, axis)


def _aggregate_diag_numpy(C, P1, P2, dy, dx):
    """Diagonal paths via shearing: process row by row, shifting the previous row by dx."""
    H, W, D = C.shape
    rows = range(H) if dy > 0 else range(H - 1, -1, -1)
    L = np.empty_like(C)
    prev = None
    for y in rows:
        if prev is None:
            L[y] = C[y]
        else:
            # Predecessor of pixel x is x - dx on the previous row. Border pixels have
            # none; a zero predecessor makes the recursion reduce to L = C there.
            p = np.zeros_like(prev)
            if dx > 0:
                p[1:] = prev[:-1]
            else:
                p[:-1] = prev[1:]
            mn = p.min(axis=-1, keepdims=True)
            up = np.full_like(p, np.inf)
            up[:, :-1] = p[:, 1:]
            dn = np.full_like(p, np.inf)
            dn[:, 1:] = p[:, :-1]
            best = np.minimum(np.minimum(p, mn + P2), np.minimum(up, dn) + P1)
            L[y] = C[y] + best - mn
        prev = L[y]
    return L


def sgm(
    left: np.ndarray,
    right: np.ndarray,
    max_disp: int = 64,
    P1: float = 10,
    P2: float = 120,
    census_radius: int = 3,
    paths: int = 8,
    lr_check: bool = True,
    use_cpp: bool = True,
    uniqueness: float = 0.03,
):
    """Census-cost SGM with 4 or 8 paths, sub-pixel refinement, LR check and median filter."""
    C = cost_volume_census(left, right, max_disp, census_radius)
    lib = _load_cpp() if use_cpp else None
    H, W, D = C.shape
    if lib is not None:
        S = np.zeros((H, W, D), np.uint32)
        lib.sgm_aggregate(np.ascontiguousarray(C.astype(np.uint16)), H, W, D, int(P1), int(P2), paths, S)
        S = S.astype(np.float32)
    else:
        Cf = C.astype(np.float32)
        S = np.zeros_like(Cf)
        for axis, rev in ((1, False), (1, True), (0, False), (0, True)):
            S += _aggregate_path_numpy(Cf, P1, P2, axis, rev)
        if paths == 8:
            for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                S += _aggregate_diag_numpy(Cf, P1, P2, dy, dx)
    d = np.argmin(S, axis=2)
    disp = _subpixel(S, d)
    if uniqueness > 0:
        Ss = np.partition(S, 1, axis=2)
        disp[Ss[..., 1] * (1 - uniqueness) < Ss[..., 0]] = -1
    if lr_check:
        Sr = _right_cost_from_left(S)
        dr = _subpixel(Sr, np.argmin(Sr, axis=2))
        disp = _lr_check(disp, dr)
    disp[disp > np.arange(W)[None, :]] = -1  # match would fall outside the right image
    from scipy.ndimage import median_filter

    valid = disp >= 0
    med = median_filter(np.where(valid, disp, 0), size=3)
    disp = np.where(valid, med, -1).astype(np.float32)
    return disp


def disparity_metrics(disp: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None, thresh: float = 2.0) -> dict:
    """Middlebury-style metrics. Invalid predictions count as bad pixels."""
    m = np.isfinite(gt) & (gt > 0)
    if mask is not None:
        m &= mask
    valid = (disp >= 0) & m
    err = np.abs(disp - gt)
    bad = (~valid & m) | (valid & (err > thresh))
    return {
        "bad_ratio": float(bad[m].mean()),
        "epe_valid": float(err[valid].mean()) if valid.any() else float("nan"),
        "density": float(valid.sum() / m.sum()),
    }
