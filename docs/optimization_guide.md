# Optimisation guide

```python
from omnical3d.optimization import levenberg_marquardt, HuberLoss

out = levenberg_marquardt(residual_fn, x0, jacobian=None, loss=HuberLoss(3.0), residual_block=2)
out.x, out.cost, out.iterations, out.covariance()
```

* `residual_fn(x) -> r` (1-D). Omit `jacobian` to use central differences.
* `residual_block` groups residual components that share one robust weight (2 for pixel residuals).
* `plus(x, dx)` defines a manifold retraction; the default is vector addition.

**Which solver?** LM. Plain GN is faster when the start is good (same iteration count up to 60° of
rotation error) but converged in only 8 % of trials from 175° away, versus 85 % for LM (experiment 8).

**Which loss?** Cauchy was the most accurate across 0–40 % outliers in the PnP test; Huber is safest from a
poor start. Tukey's biweight needs a warm start (e.g. from Huber): from a 3° start it does not move because
every residual exceeds its cutoff.

**Bundle adjustment** (`bundle_adjust`): analytic Jacobians, landmarks eliminated with the Schur complement,
dense BLAS products for small/medium problems and sparse products for large ones. Observations behind a camera
are masked rather than rejecting the step; gate gross mismatches before calling it.

**Pose graphs** (`optimize_pose_graph`): edges carry `sqrt_info` (Ω = LᵀL); residual `log(Z⁻¹ T_i⁻¹ T_j)`; sparse LM.
