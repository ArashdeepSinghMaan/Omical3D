"""From-scratch nonlinear least-squares solvers.

Both solvers minimise ``sum_i rho(|r_i(x)|^2)`` where ``rho`` is a robust loss
applied through iteratively re-weighted least squares (IRLS). The state may
live on a manifold: pass ``plus(x, dx)`` to define the retraction (e.g. a
left-multiplicative SE(3) update); the default is ordinary vector addition.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..geometry.numerical import numerical_jacobian
from .robust import RobustLoss, TrivialLoss

ResidualFn = Callable[[np.ndarray], np.ndarray]
JacobianFn = Callable[[np.ndarray], np.ndarray]
PlusFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class SolverResult:
    x: np.ndarray
    cost: float
    initial_cost: float
    iterations: int
    converged: bool
    history: list[float] = field(default_factory=list)
    jacobian: np.ndarray | None = None
    residuals: np.ndarray | None = None

    def covariance(self) -> np.ndarray:
        """Gauss-Newton covariance approximation sigma^2 (J^T J)^-1."""
        J, r = self.jacobian, self.residuals
        dof = max(len(r) - J.shape[1], 1)
        sigma2 = float(r @ r) / dof
        return sigma2 * np.linalg.pinv(J.T @ J)


def _default_plus(x: np.ndarray, dx: np.ndarray) -> np.ndarray:
    return x + dx


def _weighted(r: np.ndarray, J: np.ndarray, loss: RobustLoss, block: int):
    """IRLS: scale residual blocks by sqrt(w) where w = rho'(s)."""
    if isinstance(loss, TrivialLoss):
        return r, J, float(r @ r)
    rb = r.reshape(-1, block)
    s = np.sum(rb**2, axis=1)
    w = loss.weight(s)
    sw = np.repeat(np.sqrt(w), block)
    return r * sw, J * sw[:, None], float(np.sum(loss.rho(s)))


def _robust_cost(r: np.ndarray, loss: RobustLoss, block: int) -> float:
    if isinstance(loss, TrivialLoss):
        return float(r @ r)
    s = np.sum(r.reshape(-1, block) ** 2, axis=1)
    return float(np.sum(loss.rho(s)))


def gauss_newton(
    residual: ResidualFn,
    x0: np.ndarray,
    jacobian: JacobianFn | None = None,
    plus: PlusFn = _default_plus,
    loss: RobustLoss | None = None,
    residual_block: int = 1,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> SolverResult:
    loss = loss or TrivialLoss()
    jac = jacobian or (lambda x: numerical_jacobian(lambda d: residual(plus(x, d)), np.zeros(_tangent_dim(x, plus, residual))))
    x = np.asarray(x0, dtype=float).copy()
    r = residual(x)
    cost0 = cost = _robust_cost(r, loss, residual_block)
    hist = [cost]
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        J = jac(x)
        rw, Jw, _ = _weighted(r, J, loss, residual_block)
        H = Jw.T @ Jw
        g = Jw.T @ rw
        try:
            dx = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            dx = -np.linalg.lstsq(H, g, rcond=None)[0]
        x = plus(x, dx)
        r = residual(x)
        new_cost = _robust_cost(r, loss, residual_block)
        hist.append(new_cost)
        if np.linalg.norm(dx) < tol * (1 + np.linalg.norm(x)) or abs(cost - new_cost) < tol * max(cost, 1e-30):
            cost = new_cost
            converged = True
            break
        cost = new_cost
    J = jac(x)
    return SolverResult(x, cost, cost0, it, converged, hist, J, residual(x))


def levenberg_marquardt(
    residual: ResidualFn,
    x0: np.ndarray,
    jacobian: JacobianFn | None = None,
    plus: PlusFn = _default_plus,
    loss: RobustLoss | None = None,
    residual_block: int = 1,
    max_iter: int = 100,
    tol: float = 1e-12,
    lambda0: float = 1e-3,
) -> SolverResult:
    """Levenberg-Marquardt with Marquardt diagonal scaling and adaptive damping."""
    loss = loss or TrivialLoss()
    jac = jacobian or (lambda x: numerical_jacobian(lambda d: residual(plus(x, d)), np.zeros(_tangent_dim(x, plus, residual))))
    x = np.asarray(x0, dtype=float).copy()
    r = residual(x)
    cost0 = cost = _robust_cost(r, loss, residual_block)
    hist = [cost]
    lam = lambda0
    nu = 2.0
    converged = False
    it = 0
    J = jac(x)
    for it in range(1, max_iter + 1):
        rw, Jw, _ = _weighted(r, J, loss, residual_block)
        H = Jw.T @ Jw
        g = Jw.T @ rw
        if np.linalg.norm(g, np.inf) < tol:
            converged = True
            break
        D = np.diag(np.maximum(np.diag(H), 1e-12))
        try:
            dx = -np.linalg.solve(H + lam * D, g)
        except np.linalg.LinAlgError:
            lam *= 10
            continue
        x_new = plus(x, dx)
        r_new = residual(x_new)
        new_cost = _robust_cost(r_new, loss, residual_block)
        # Gain ratio: actual vs. predicted reduction of the quadratic model.
        pred = -(dx @ g) - 0.5 * dx @ H @ dx
        rho = (cost - new_cost) / max(2 * pred, 1e-300) if pred > 0 else -1
        if new_cost < cost:
            x, r = x_new, r_new
            rel = (cost - new_cost) / max(cost, 1e-300)
            cost = new_cost
            hist.append(cost)
            J = jac(x)
            lam *= max(1 / 3, 1 - (2 * rho - 1) ** 3) if rho > 0 else 1.0
            nu = 2.0
            if rel < tol or np.linalg.norm(dx) < tol * (1 + np.linalg.norm(x)):
                converged = True
                break
        else:
            lam *= nu
            nu *= 2
            if lam > 1e16:
                break
    return SolverResult(x, cost, cost0, it, converged, hist, J, r)


def _tangent_dim(x, plus, residual) -> int:
    # Tangent dimension equals parameter dimension for vector spaces; manifold
    # users must supply an analytic Jacobian or a parameterisation whose size
    # equals the tangent size.
    return np.asarray(x).size
