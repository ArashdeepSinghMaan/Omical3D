# OmniCal3D
### A Unified 3D Computer Vision, Geometric Calibration & Multi-Sensor Perception Framework for Robotics

**Camera Calibration | Stereo Vision | LiDAR-Camera Fusion | Hand-Eye Calibration | 6D Pose Estimation | Visual SLAM**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![C++](https://img.shields.io/badge/C%2B%2B-17-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-reference_only-green)
![ROS2](https://img.shields.io/badge/ROS_2-Humble_(untested)-orange)
![Tests](https://img.shields.io/badge/tests-39_passing-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

---

OmniCal3D implements the geometric core of robotic perception **from first principles** (NumPy, SciPy and C++17):
camera calibration, multi-view geometry, stereo, point-cloud registration, camera-LiDAR and hand-eye calibration,
6D pose estimation, nonlinear optimisation and visual odometry. Every algorithm is checked against exact ground truth
and, where one exists, against OpenCV. All of them share one geometric vocabulary, so the output of one stage
plugs directly into the next.

> **From pixels to geometry. From geometry to spatial understanding. From spatial understanding to autonomous robotics.**

The original design document (objectives, module plan, methodology, roadmap) is kept verbatim in
[`docs/project_plan.md`](docs/project_plan.md). This README covers what is built and what it measured.

---

## Quick start

```bash
pip install -r requirements.txt
cmake -S cpp -B cpp/build && cmake --build cpp/build   # optional: C++ SGM kernel + C++ tests
python -m pytest -q                                    # 39 tests, ~6 s
python experiments/run_all.py                          # all 10 experiments + results/RESULTS.md, ~6 min
```

```python
from omnical3d.camera_calibration import calibrate_camera
from omnical3d.hand_eye_calibration import calibrate_hand_eye
from omnical3d.pose_estimation import solve_pnp_ransac

calib = calibrate_camera(object_points, image_points)        # Zhang + LM, with parameter covariance
X = calibrate_hand_eye(T_base_gripper, T_cam_target, "park_martin", refine=True)
R, t, inliers, _ = solve_pnp_ransac(model_pts, pixels, calib.K, rng)
```

---

## Results at a glance

All numbers come from `results/*.json`. The full tables, with every sweep, are in **[results/RESULTS.md](results/RESULTS.md)**.
Experiments use seeded synthetic data with exact ground truth (see *Scope* below).

| Module | Headline result |
|---|---|
| **Camera calibration** | Matches OpenCV `calibrateCamera` to **< 2·10⁻⁴ px** on every intrinsic. Predicted parameter σ agrees with Monte-Carlo spread within 20 %. |
| **Undistortion** | Round-trip error **10⁻¹² px**, against **0.87 px** for OpenCV's default `undistortPoints` (5 iterations) at the corners of a k1 = −0.28 lens. |
| **Multi-view geometry** | Hartley normalisation cuts the 8-point epipolar error **16×** at 2 px noise. The 5-point solver recovers the true pose in **100 %** of minimal samples. Relative-pose accuracy matches or beats OpenCV up to 60 % outliers. |
| **Stereo** | Census SGM: **4.7 % bad-2** (OpenCV BM 7.5 %, SGBM 1.9 %). The C++ kernel gives identical output to NumPy. Rectification of a verged rig has 10⁻¹³ px vertical error. Depth error follows Z²σd/(fB). |
| **Registration** | GICP and point-to-plane converge in 6–10 iterations from up to 45°. FPFH + RANSAC registers **100 %** of 30–180° cases (ICP alone: 25 %) to 0.01° / 0.6 mm. |
| **Camera–LiDAR** | Joint ML over board poses and extrinsics gives **0.05° / 3 mm** with 12 boards and beats LiDAR-only refinement at every board count. Targetless MI recovers 2° / 8 cm perturbations to 0.27° / 3 cm. |
| **Hand-eye** | All four solvers are exact on clean data, eye-in-hand and eye-to-hand. With noise, **motion diversity matters more than station count**: translation error falls from 27 mm to 2 mm going from 5° to 35° of rotation. |
| **PnP** | EPnP + Gauss-Newton matches OpenCV `ITERATIVE` to 4 decimals in median error. LO-RANSAC matches `solvePnPRansac` up to 70 % outliers. |
| **Optimisation** | LM converges from 175° in **85 %** of trials (Gauss-Newton 8 %). Analytic and numerical Jacobians agree to 10⁻¹⁰. Cauchy is the most accurate loss up to 40 % outliers. |
| **VO + BA** | Monocular VO over 12.7 m: ATE **55 mm → 0.52 mm** after Schur-complement bundle adjustment. Pose-graph loop closure brings χ² to its expected level. |
| **Unified demo** | Every calibration estimated, then chained: object pose in the robot base frame to **1.3 mm ADD** (camera keypoints). The error budget isolates the camera–LiDAR extrinsics as the dominant term once LiDAR is fused. |

### Findings worth knowing

1. **Calibration coverage is critical.** Calibrating with boards near the image centre only left k3 at −0.144 (true −0.012). Hand-eye calibration built on that lens model was off by **16° / 159 mm**. With boards pushed into the corners it was 0.09° / 1 mm. See [`docs/calibration_guide.md`](docs/calibration_guide.md).
2. **Refining only one sensor's residuals can make things worse.** LiDAR-only point-to-plane refinement treats the camera's board planes as exact and was sometimes worse than its own closed-form start. Solving the joint problem fixed it.
3. **Fusion inherits extrinsic bias.** Hundreds of LiDAR points outvote 13 keypoints and pull the object pose by the 6 mm extrinsic error (6.2 mm ADD fused vs 1.3 mm camera-only). With true extrinsics, fusion reaches 1.2 mm.
4. **Redescending losses need a warm start.** From a 3° start, Tukey never moves, because every residual exceeds its cutoff. Seeded from Huber, it is among the best.

<p align="center"><img src="results/figures/exp03_disparity_maps.png" width="88%"></p>
<p align="center"><img src="results/figures/exp05_mi_overlay.png" width="88%"></p>
<p align="center"><img src="results/figures/exp09_trajectories.png" width="80%"></p>
<p align="center"><img src="results/figures/exp10_error_budget.png" width="55%"></p>

---

## Project status

| Component | Status | Implemented |
|---|---|---|
| Geometric transformation utilities | ✅ Done | SO(3)/SE(3) exp/log & Jacobians, quaternions, Euler, projection, distortion |
| Camera calibration | ✅ Done | Homography DLT, Zhang closed form, LM refinement, covariance, undistortion maps |
| Multi-view geometry | ✅ Done | Raw/normalised 8-point, 5-point (action matrix), E decomposition, triangulation, RANSAC |
| Stereo reconstruction | ✅ Done | Fusiello rectification, SAD BM, census SGM (NumPy + C++), depth, 3D reprojection |
| Point-cloud processing | ✅ Done | Voxel grid, outlier removal, normals, FPFH, Kabsch/Umeyama, ICP, point-to-plane, GICP |
| LiDAR-camera calibration | ✅ Done | Plane RANSAC, closed form, LiDAR-only LM, joint ML, mutual-information targetless |
| Hand-eye calibration | ✅ Done | Tsai-Lenz, Park-Martin, Horaud, Daniilidis, nonlinear refinement; both configurations |
| 6D pose estimation | ✅ Done | DLT, EPnP, planar PnP, GN refinement, LO-RANSAC, ADD/ADD-S, RGB-D keypoint pipeline |
| Nonlinear optimisation | ✅ Done | Gauss-Newton, LM, Huber/Cauchy/Tukey IRLS, covariance, sparse BA, SE(3) pose graph |
| Visual SLAM | 🟡 Partial | Monocular VO, full BA, pose-graph loop closure. No place recognition / relocalisation yet |
| ROS 2 integration | 🟡 Written, untested | Five `ament_python` packages; not built (no ROS 2 in this environment) |
| Real-data benchmarks | ⏳ Next | Middlebury, KITTI, TUM RGB-D, EuRoC, BOP (see `datasets/README.md`) |
| Learned methods | ⏳ Future | Deep stereo, learned 6D pose, Gaussian splatting (see the project plan, section 13) |

### Scope and honesty notes

* **Synthetic data only, so far.** Every published number comes from generated scenes with exact ground truth: checkerboard views, a ray-traced textured scene for stereo and LiDAR, room-scale clouds, and VO sequences. That makes accuracy claims exact, but real sensors add effects not modelled here: rolling shutter, motion blur, LiDAR intensity calibration, timing offsets.
* **Detection is out of scope.** Checkerboard corners and keypoints are simulated with Gaussian noise. The ROS calibration node uses OpenCV only for corner *detection*.
* **OpenCV is a reference, not a dependency** of the library. OpenCV 5.0's Python build does not expose `calibrateHandEye`, so hand-eye is validated against ground truth only.
* **Speed:** the pure-Python estimators are 5–25× slower than OpenCV's C++ (e.g. calibration 0.2 s vs 0.015 s). The hot loop (SGM aggregation) is in C++. Accuracy, not speed, is the goal of this stage.
* Not yet implemented from the plan: ChArUco/AprilTag detection, TEASER++, ORB feature extraction, deep stereo, CUDA.

---

## Repository structure

The modules from the plan live under one importable package, `omnical3d/`, rather than as separate top-level folders.

```text
OmniCal3D/
├── omnical3d/
│   ├── geometry/                  so3.py, se3.py, projection.py, numerical.py
│   ├── camera_calibration/        zhang.py, undistort.py
│   ├── multiview_geometry/        epipolar.py (8-pt, 5-pt), triangulation.py, ransac.py
│   ├── stereo_vision/             rectification.py, matching.py (BM, SGM)
│   ├── pointcloud/                registration.py (filters, FPFH, Kabsch, ICP family)
│   ├── lidar_camera_calibration/  calibration.py, simulation.py
│   ├── hand_eye_calibration/      solvers.py
│   ├── pose_estimation/           pnp.py, metrics.py
│   ├── optimization/              solvers.py, robust.py, bundle_adjustment.py, pose_graph.py
│   ├── visual_slam/               vo.py
│   └── synthetic/                 scene generators, render.py (ray-traced stereo + LiDAR)
├── cpp/                           C++17 SGM kernel (ctypes) + header-only SE(3) + tests
├── experiments/                   exp01 … exp10, run_all.py, make_report.py
├── results/                       *.json, figures/, RESULTS.md (generated)
├── tests/                         unit/ (exactness), integration/ (pipelines)
├── ros2_ws/src/                   omnical_camera, _stereo, _lidar_camera, _hand_eye, _pose_estimation
├── configs/                       camera, stereo, lidar_camera, hand_eye, slam (.yaml)
├── datasets/                      README + download scripts for real-data benchmarks
└── docs/                          project_plan.md, architecture.md, mathematical_foundations.md,
                                   calibration_guide.md, optimization_guide.md, experiments.md
```

## Development methodology

Every algorithm went through the five levels of the plan:
**derivation** (module docstrings and `docs/mathematical_foundations.md`) → **from-scratch implementation** →
**library validation** (OpenCV) → **robustness analysis** (noise, outliers, initialisation, degeneracy) →
**integration** (the unified demo and ROS 2 wrappers).
Every number in `results/RESULTS.md` is regenerated from the experiment JSON, so documentation cannot drift from measurements.

## Conventions

`T_a_b` maps points from frame `b` into frame `a`. Twists are `[ρ, φ]` with left-multiplicative updates.
Cameras follow OpenCV (x right, y down, z forward) with distortion `[k1, k2, p1, p2, k3]`. LiDAR frames are x forward, z up.
Quaternions are scalar-first.

## License

MIT. Datasets, pretrained models and third-party libraries remain subject to their own licences.
