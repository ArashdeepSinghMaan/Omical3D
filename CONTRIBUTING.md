# Contributing to OmniCal3D

Every algorithm follows the five-level methodology in the README:

1. **Derivation** – put the formulation in the module docstring (inputs, outputs, assumptions, frame conventions).
2. **From-scratch implementation** – NumPy/SciPy (or C++17); do not call the complete algorithm from OpenCV/Open3D.
3. **Reference comparison** – add a comparison to an established library where one exists.
4. **Robustness** – noise, outliers, poor initialisation and degenerate configurations.
5. **Integration** – expose it through a ROS 2 node or a pipeline in `experiments/`.

## Checklist for a pull request

- [ ] Noise-free unit test that recovers ground truth exactly (`tests/unit/`).
- [ ] Integration test if the change touches a pipeline (`tests/integration/`), kept under ~10 s.
- [ ] Experiment script or an extension of an existing one, writing JSON to `results/`.
- [ ] `python experiments/make_report.py` regenerated; no hand-written numbers in docs.
- [ ] Frame conventions stated: `T_a_b` maps points from frame `b` to frame `a`.

## Conventions

* Rotations: rotation vectors / matrices; quaternions scalar-first `[w, x, y, z]`.
* Twists ordered `[rho (translation), phi (rotation)]`, left-multiplicative updates `T <- exp(dxi) T`.
* Cameras follow OpenCV: x right, y down, z forward. Distortion `[k1, k2, p1, p2, k3]`.
* LiDAR frames: x forward, y left, z up.
* Every random experiment takes an explicit seeded `numpy.random.Generator`.
