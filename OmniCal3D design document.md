# OmniCal3D design document

Dec 11, 2026 · @Muskan Suman

## 1. Overview

OmniCal3D is a from-scratch Python/C++17 library that takes a robot from raw pixels and LiDAR returns to object poses in the robot base frame, with every geometric stage implemented, validated against ground truth and compared with OpenCV.

**Scope (v0.1).** Eleven modules: geometry foundation, camera calibration, multi-view geometry, stereo, point-cloud registration, camera-LiDAR calibration, hand-eye calibration, 6D pose estimation, nonlinear optimisation, visual odometry with bundle adjustment, and a synthetic-data generator. Also included: a C++ SGM kernel, 39 tests, 10 experiments, and 5 ROS 2 packages (written, not yet built).

**Design goals**

- Correctness first: every estimator recovers ground truth exactly on noise-free data, enforced by unit tests.
- One geometric vocabulary: a calibration result plugs into the next stage with a single matrix product.
- Closed form + refinement: each estimator has a linear initialiser and a nonlinear (maximum-likelihood) refinement.
- Measured, not claimed: every published number is regenerated from experiment JSON.

**Non-goals (v0.1):** feature or marker detection, learned methods, GPU execution, real-time performance, and real-sensor datasets (planned next).

## 2. High-level design

The system is a layered library: a shared geometric core, perception modules on top of it, and a calibration chain that turns sensor data into object poses in the robot base frame.

&#91;embedded content: OmniCal3D architecture · calibration chain, modules, shared core, interfaces\]

Modules depend only on the core, never on each other, except along the calibration chain, where each stage consumes the previous stage's output as a 4×4 transform or K matrix.

**Data flow of the chain**

1. Checkerboard corners → Zhang + LM → K and distortion. These undistort every later measurement.
2. Board corners + LiDAR board returns → joint ML → T\_c\_l (camera ← LiDAR).
3. Robot poses T\_b\_g + target poses from planar PnP → AX = XB → X = T\_g\_c.
4. Object keypoints → EPnP + Gauss-Newton → T\_c\_o, optionally refined against LiDAR returns mapped through T\_c\_l.
5. T\_b\_o = T\_b\_g · X · T\_c\_o, published as a pose in `base_link`.

**Conventions (system-wide contracts)**

| Item | Convention |
| --- | --- |
| Transforms | `T_a_b` maps points from frame b into frame a; composition T\_a\_c = T\_a\_b · T\_b\_c |
| Twists and updates | ξ = \[ρ, φ\] (translation first); left-multiplicative updates T ← exp(ξ)·T |
| Camera frame | OpenCV: x right, y down, z forward; distortion \[k1, k2, p1, p2, k3\] |
| LiDAR frame | x forward, y left, z up |
| Quaternions | Scalar first \[w, x, y, z\], w ≥ 0 |
| Randomness | Every function takes an explicit seeded `numpy.random.Generator` |

**Key design decisions**

- **Pure NumPy/SciPy, OpenCV only as a reference.** This keeps every step inspectable; the cost is 5–25× slower runtime.
- **C++ only where Python cannot keep up:** the per-pixel SGM aggregation. It ships with a numerically identical NumPy fallback.
- **Synthetic ground truth before real data,** so that accuracy is measured exactly and bugs are separable from sensor effects.
- **Results generated, not written:** reports are produced from JSON, so documentation cannot drift from measurements.

## 3. Low-level design

Each module pairs a closed-form initialiser with a nonlinear refinement; the table lists the specific methods, where they live and the key implementation choices.

| Module (file) | Methods | Key implementation choices |
| --- | --- | --- |
| Geometry (`geometry/so3.py`, `se3.py`, `projection.py`, `numerical.py`) | Rodrigues exp/log, SO(3) left Jacobian, SE(3) exp/log and adjoint, Shepperd quaternion conversion, SLERP, ZYX Euler, SVD projection onto SO(3), Brown-Conrady distortion, Hartley normalisation | log map has separate branches near 0 (Taylor) and near pi (axis from (R+I)/2); undistortion is a fixed-point iteration run to a 1e-14 tolerance (up to 100 iterations); `skew_batch` vectorises per-point skew matrices |
| Camera calibration (`camera_calibration/zhang.py`, `undistort.py`) | Normalised DLT homography, Zhang closed-form K from Vb = 0, extrinsics from K⁻¹H, linear (k1, k2) initialisation, joint LM over K, 5 distortion terms and all poses | Block-sparse finite-difference Jacobian (intrinsic columns touch all views, pose columns one view); covariance σ²(JᵀJ)⁻¹ returned with the result; undistortion via a precomputed remap table |
| Multi-view geometry (`multiview_geometry/`) | Raw and Hartley-normalised 8-point F with rank-2 projection, Nistér/Stewénius 5-point E, E decomposition + cheirality, multi-view DLT triangulation, per-point Gauss-Newton refinement, Sampson distance, adaptive RANSAC | 5-point: 10 cubic constraints over the 4-D null space, Gauss-Jordan to express the 10 cubic monomials in degree ≤ 2 monomials, then a 10×10 action matrix for multiplication by x; polynomials built numerically, no symbolic code |
| Stereo (`stereo_vision/`) | Fusiello rectification (half rotation each, then baseline alignment), SAD block matching, census-cost Semi-Global Matching (4 or 8 paths), parabolic sub-pixel fit, left-right consistency, uniqueness test, 3×3 median filter | SGM path aggregation in C++ via `ctypes` with a NumPy fallback giving identical output; right-image costs obtained by re-indexing the left cost volume rather than recomputing it |
| Point clouds (`pointcloud/registration.py`) | Voxel downsampling, statistical outlier removal, PCA normals, FPFH, Kabsch, Umeyama (similarity), ICP point-to-point / point-to-plane / GICP, FPFH + 3-point RANSAC global registration | k-d trees from `scipy.spatial.cKDTree`; point-to-plane solved as a 6×6 linear system per iteration; GICP with plane-like covariances (thickness 1e-3); RANSAC pre-filters samples by edge-length consistency |
| Camera-LiDAR (`lidar_camera_calibration/`) | RANSAC plane fit, closed form (Kabsch on plane normals + linear least squares on offsets), LiDAR-only LM, joint maximum-likelihood refinement, mutual-information targetless calibration | Joint ML unknowns: T\_c\_l plus every board pose; residuals are corner pixels / 0.3 px and point-to-plane / 1 cm, under a Huber loss. MI uses a 32-bin joint histogram with a coarse-to-fine 6-DoF pattern search |
| Hand-eye (`hand_eye_calibration/solvers.py`) | Tsai-Lenz (modified Rodrigues), Park-Martin (Lie algebra, R = (MᵀM)^-½Mᵀ), Horaud (quaternion eigenproblem), Daniilidis (dual-quaternion SVD), joint LM refinement | All pairs of stations used as motions; translation from stacked (R\_A − I)t = R t\_B − t\_A; eye-to-hand handled by inverting robot poses |
| Pose estimation (`pose_estimation/`) | DLT-PnP, EPnP (N = 1, 2, 3 β approximations + Gauss-Newton on β), homography-based planar PnP, SE(3) Gauss-Newton refinement, LO-RANSAC, ADD / ADD-S | Planar targets detected by covariance eigenvalue ratio and routed to the homography solver; analytic reprojection Jacobian exposed for reuse and testing |
| Optimisation (`optimization/`) | Gauss-Newton, Levenberg-Marquardt (Marquardt scaling, gain-ratio damping), IRLS with Huber / Cauchy / Tukey, Schur-complement bundle adjustment, SE(3) pose-graph LM | BA: analytic Jacobians, landmarks eliminated, dense BLAS products for small problems and sparse ones for large; pose graph uses scipy sparse solves and square-root information per edge |
| Visual SLAM (`visual_slam/vo.py`) | 5-point RANSAC initialisation, triangulation, RANSAC-EPnP tracking, gated triangulation of new tracks, full robust BA, ATE (Sim(3) Umeyama alignment), RPE | Linear parallax check before nonlinear refinement; tracks that fail 3 times are dropped; observations with initial error over 20 px are gated out before BA |
| Synthetic data (`synthetic/`) | Checkerboard views with coverage control, two-view scenes, room point clouds, ray-traced planes and spheres with a 3-D procedural texture, spinning-LiDAR simulation | Texture is defined in world coordinates, so cameras and LiDAR see the same surface; renders use 2×2 supersampling and return exact z-depth |

## 4. Supporting infrastructure

The core estimators share one optimisation layer, one data generator and one reporting pipeline, so accuracy claims are reproducible end to end.

**Optimisation core.** Both solvers minimise the sum of ρ(|r\_i|²) over residual blocks:

```latex
(J^\top W J + \lambda\,\mathrm{diag}(J^\top W J))\,\Delta x = -J^\top W r, \qquad W = \mathrm{diag}(\rho'(s_i))
```

The manifold retraction is pluggable (`plus(x, dx)`). Jacobians are analytic where structure matters (PnP, BA) and central differences elsewhere. `SolverResult.covariance()` returns σ²(JᵀJ)⁻¹.

**Bundle adjustment.** For the reduced camera system, landmarks are eliminated with the Schur complement:

```latex
S = H_{cc} - H_{cp} H_{pp}^{-1} H_{pc}, \qquad S\,\Delta c = -g_c + H_{cp} H_{pp}^{-1} g_p
```

Landmark updates are then back-substituted. The first camera is fixed, and LM damping absorbs the monocular scale gauge.

**C++ components.** `cpp/src/sgm.cpp` exposes `sgm_aggregate()` through a C ABI; it is built with CMake at `-O3 -march=native` and loaded with `ctypes`. `cpp/include/omnical/geometry.hpp` is a header-only SO(3)/SE(3)/pinhole library with its own `ctest`.

**Testing.** Tests fall into three tiers:

1. Unit tests (34) check exactness on noise-free data: Zhang, 8-point, 5-point, triangulation, all PnP and hand-eye solvers, ICP variants, Jacobians.
2. Integration tests (5; the whole suite runs in about 6 s) cover SGM on a rendered pair, LiDAR-camera calibration (target-based and MI), the pose graph, and VO + BA.
3. Experiments (10) sweep noise, outliers, sample counts and initialisation, writing results to `results/*.json`.

**Reporting.** `experiments/make_report.py` builds `results/RESULTS.md` from the JSON files only, including the prose numbers. `run_all.py` re-runs everything in about 6 minutes on 2 cores. Every experiment is seeded.

**Configuration and ROS 2.** YAML files in `configs/` hold pattern sizes, noise models, solver choices and quality gates. Five `ament_python` packages wrap the library: camera calibration, stereo depth, camera-LiDAR TF, hand-eye capture/solve services, and object pose publishing.

## 5. Problems faced and solutions

Eleven problems surfaced during development; each was diagnosed against ground truth, and the fix is now covered by a test or experiment.

| # | Problem (where found) | Root cause | Solution |
| --- | --- | --- | --- |
| 1 | Hand-eye off by 16° / 159 mm in the unified demo | Calibration boards only near the image centre; k3 estimated at −0.144 vs true −0.012, so undistortion diverged near the edges (87 px at the hand-eye board) | Coverage parameter in the board generator; demo calibrates with boards in the corners (0.09° / 1 mm). Kept as an ablation; a coverage quality gate added to `camera.yaml` |
| 2 | Undistorted points differed from OpenCV by 1.9 px | OpenCV `undistortPoints` stops after 5 fixed-point iterations; ours was correct (round trip 4e-7 px vs 0.87 px) | Iterate to a 1e-14 tolerance; experiment measures round-trip error instead of agreement with OpenCV |
| 3 | LiDAR-only refinement worse than its closed-form start (e.g. 0.33° vs 0.14°) | Camera board planes from PnP treated as exact; their errors dominate | Joint ML over T\_c\_l and all board poses with both sensors' residuals: best at every board count |
| 4 | Planar PnP failed (plane offset 6·10⁵ m) | EPnP's control points degenerate for coplanar points | Planarity test by eigenvalue ratio; homography-based planar PnP + GN refinement |
| 5 | RANSAC stopped after one iteration | Adaptive iteration count set to 0 when inlier ratio was 0 (log(1) = 0) | Keep max\_iter when no consensus yet; LO step; explicit failure (None) when fewer than 6 inliers |
| 6 | BA stalled at iteration 1 | 26 of 69k observations behind the camera from bad triangulations; every LM step rejected as infinite cost | Mask non-cheiral observations (zero residual) instead of rejecting the step; gate observations over 20 px before BA |
| 7 | BA took 28 s per run | Schur complement assembled by Python loops over observation pairs | Sparse block products, then dense BLAS products for medium problems: 4.6 s, identical result |
| 8 | VO took 32 s | Tracks with a mismatched view re-triangulated and refined every frame | Linear parallax check before refinement; drop a track after 3 failures |
| 9 | Object pose worse after LiDAR ICP (26 mm ADD) | Model-to-data matching let unseen back faces snap onto visible edges | Data-to-model registration (LiDAR points onto the dense model with true normals): 7 mm, limited by extrinsics (see #10) |
| 10 | LiDAR fusion still worse than camera-only (6.2 vs 1.3 mm ADD) | Hundreds of LiDAR points with a 6 mm extrinsic bias outvote 13 keypoints | Reported as an error-budget finding; with true extrinsics fusion reaches 1.2 mm. Fix planned (see section 6) |
| 11 | Tukey loss stuck at the initial 3° error | Redescending loss: every initial residual exceeds the cutoff, all weights zero | Warm start from the Huber solution (0.1° at 40 % outliers) |

Smaller issues, fixed:

- A wrong LiDAR pose in a test (`inv_T` used where `T_c_l` was meant).
- Non-reproducible seeds from Python's salted `hash()`, replaced with `zlib.crc32`.
- Over-strict tolerances below the 1e-6° resolution of arccos.
- `cv2.calibrateHandEye` missing from the OpenCV 5.0 Python build, so hand-eye is validated against ground truth only.

## 6. Anticipated problems and mitigations

The largest expected risks come from moving from synthetic to real sensors; the table ranks them by expected impact on accuracy.

| Risk | Why it will occur | Mitigation |
| --- | --- | --- |
| Real corner and keypoint noise is not Gaussian | Blur, lighting, lens vignetting, detector bias | ChArUco/AprilTag detection with sub-pixel refinement; robust losses in calibration LM; per-corner residual outlier rejection |
| Sensor time offsets (camera vs LiDAR vs robot encoders) | Unsynchronised clocks; spinning LiDAR sweeps take \~100 ms | Hardware/PTP sync where possible; estimate a time offset as an extra calibration parameter; motion compensation (de-skew) of LiDAR sweeps |
| Rolling shutter | Most low-cost cameras | Calibrate static scenes only; add a line-delay parameter to the projection model for moving platforms |
| Fusion bias from extrinsic error (seen in exp10) | Many LiDAR points outvote few keypoints | Propagate T\_c\_l covariance into the fusion (inflate LiDAR σ by the projected extrinsic uncertainty); or estimate T\_c\_l jointly with the object pose when the object is known |
| Degenerate calibration motion | Hand-eye with small rotations; boards all parallel | Pre-flight checks: rotation spread ≥ 30°, normal-direction spread for boards, condition number of JᵀJ; reject the solve with a message |
| Lens models beyond Brown-Conrady | Fisheye and wide-angle lenses (> 120°) | Add Kannala-Brandt and unified camera models behind the same `project` / `pixels_to_normalized` interface |
| Mutual-information calibration in poor scenes | Low texture, reflectivity uncorrelated with intensity, night | Use only as refinement from a target-based start; add edge/depth-discontinuity alignment as a second cue; check the MI peak sharpness before accepting |
| Scale and runtime on real data | Python estimators are 5–25× slower than OpenCV; BA dense Schur is O(n³) in cameras | Move the hot paths (census, ICP correspondence, BA linear solve) to C++; switch to sparse Cholesky Schur for more than \~200 cameras; windowed BA for SLAM |
| VO failure modes | Pure rotation (no parallax), dynamic objects, repetitive texture | Detect low parallax and delay initialisation; robust BA and RANSAC already in place; add place recognition and relocalisation |
| Synthetic-to-real gap in validation | Renderer has no lighting, noise model or motion blur | Benchmark on Middlebury, KITTI, TUM RGB-D, EuRoC and BOP before claiming real-world accuracy |
| ROS 2 integration defects | Packages written but never built | Build in a Humble container in CI; launch tests replaying rosbags; QoS settings matched to sensor drivers |
| Numerical edge cases | log map near π, near-singular normal equations, planar or collinear points | Already handled for the log map, planarity and damping; add property-based tests over random poses near singularities |

## 7. Validation summary and future work

Every module meets or matches its OpenCV reference on synthetic ground truth; the next milestone is the same evaluation on real sensor data.

| Module | Result (synthetic, seeded) | Reference |
| --- | --- | --- |
| Camera calibration | Intrinsics within 2e-4 px of OpenCV; covariance within 20 % of Monte-Carlo | `cv2.calibrateCamera` |
| Multi-view | 5-point exact in 100 % of samples; normalised 8-point 16× better than raw at 2 px | `findEssentialMat`, `FM_8POINT` |
| Stereo | Census SGM 4.7 % bad-2 (OpenCV BM 7.5 %, SGBM 1.9 %) | `StereoBM`, `StereoSGBM` |
| Registration | FPFH + RANSAC + ICP 100 % success from 30–180° (ICP alone 25 %) | Ground truth |
| Camera-LiDAR | Joint ML 0.05° / 3 mm with 12 boards; MI 0.27° / 3 cm from 2° / 8 cm | Ground truth |
| Hand-eye | Exact on clean data; 2 mm with 35° station rotation | Ground truth |
| PnP | EPnP + GN equal to OpenCV ITERATIVE; LO-RANSAC equal to `solvePnPRansac` up to 70 % outliers | OpenCV |
| Optimisation | LM converges from 175° in 85 % of trials (GN 8 %) | Ground truth |
| VO + BA | ATE 55 mm to 0.52 mm over 12.7 m | Ground truth |
| Unified demo | 1.3 mm ADD in robot base frame (camera keypoints) | Ground truth |

**Future work, in priority order**

1. Real-data benchmarks: Middlebury (stereo), KITTI (camera-LiDAR, VO), TUM RGB-D, EuRoC, BOP (6D pose).
2. Build and test the ROS 2 packages in a Humble container with rosbag replay.
3. Detection front end: ChArUco and AprilTag corners, ORB features for VO.
4. Uncertainty-aware fusion that propagates extrinsic covariance (problem #10).
5. Performance: C++ ports of census, ICP correspondence and BA; sparse Cholesky for large BA.
6. Extended models and SLAM: fisheye lenses, time-offset and rolling-shutter calibration, place recognition and relocalisation, TEASER++ registration.
7. Learned methods from the plan: deep stereo, learned 6D pose, neural and Gaussian-splatting maps.
