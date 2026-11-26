# OmniCal3D
### A Unified 3D Computer Vision, Geometric Calibration & Multi-Sensor Perception Framework for Robotics

<p align="center">

**Camera Calibration | Stereo Vision | LiDAR-Camera Fusion | Hand-Eye Calibration | 6D Pose Estimation | Visual SLAM**

</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![C++](https://img.shields.io/badge/C%2B%2B-17-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![ROS2](https://img.shields.io/badge/ROS_2-Humble-orange)
![Status](https://img.shields.io/badge/Status-Under_Development-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

</p>

---

## 1. Introduction

**OmniCal3D** is a comprehensive 3D computer vision and geometric calibration framework designed for autonomous robotics, industrial automation, robotic manipulation, and autonomous driving applications.

The project aims to develop a unified collection of mathematical implementations, geometric estimation algorithms, optimization techniques, and practical perception pipelines.

Modern robotic systems depend on accurate spatial understanding. Whether a robot is estimating the 3D position of an object, reconstructing its environment using stereo cameras, aligning LiDAR and camera measurements, or determining the transformation between a camera and robotic end-effector, all these problems rely on a common foundation: **3D geometry, coordinate transformations, estimation, and optimization.**

OmniCal3D focuses on understanding and implementing these foundations.

Rather than treating calibration, reconstruction, registration, and pose estimation as isolated problems, this project connects them through a common geometric representation and reusable computational framework.

### Core philosophy

1. Understand the mathematical foundations.
2. Implement algorithms from scratch using NumPy, SciPy, and C++.
3. Validate implementations against established computer vision libraries.
4. Investigate numerical stability, estimation accuracy, and optimization.
5. Integrate algorithms into complete robotic perception pipelines.
6. Benchmark computational performance and robustness.

The long-term objective is to develop a reusable 3D vision toolkit that bridges mathematical computer vision and practical robotic perception.

---

## 2. Project Objectives

The project is organized around eight major technical objectives.

### 2.1 Camera Geometry and Calibration

Develop a comprehensive understanding of camera models, intrinsic and extrinsic calibration, lens distortion, and geometric projection.

### 2.2 Multi-View Geometry

Implement the mathematical foundations of two-view and multi-view geometry, including epipolar constraints, fundamental and essential matrices, triangulation, and camera pose estimation.

### 2.3 Stereo Vision and 3D Reconstruction

Develop stereo reconstruction pipelines that estimate depth, generate point clouds, and reconstruct 3D scenes from multiple camera observations.

### 2.4 Multi-Sensor Calibration

Investigate spatial alignment between different sensor coordinate systems, including camera-LiDAR calibration and multi-camera extrinsic calibration.

### 2.5 Robot-Camera Calibration

Implement hand-eye calibration techniques for eye-in-hand and eye-to-hand configurations.

### 2.6 3D Object Pose Estimation

Develop algorithms to estimate the 6-DoF pose of objects using 2D-3D correspondences, RGB-D data, and point-cloud registration.

### 2.7 Visual SLAM and Bundle Adjustment

Investigate visual odometry, feature tracking, triangulation, pose graph optimization, and joint camera-landmark optimization.

### 2.8 Geometric Optimization and Estimation

Build reusable optimization modules for nonlinear least squares, robust estimation, uncertainty analysis, and geometric refinement.

---

# 3. Overall Architecture

The framework consists of independent but interconnected modules.

```text
                         OmniCal3D
                             |
          +------------------+------------------+
          |                  |                  |
          v                  v                  v
   Camera Geometry      Multi-View          3D Geometry
   & Calibration        Geometry            & Mapping
          |                  |                  |
          v                  v                  v
   Intrinsics            Epipolar           Point Clouds
   Extrinsics            Geometry           Registration
   Distortion            Triangulation       Reconstruction
   Camera Models         Stereo Vision       ICP
          |                  |                  |
          +------------------+------------------+
                             |
                             v
                    Sensor Calibration
                             |
               +-------------+-------------+
               |                           |
               v                           v
         Camera-LiDAR                 Hand-Eye
         Calibration                 Calibration
               |                           |
               +-------------+-------------+
                             |
                             v
                    3D Pose Estimation
                             |
               +-------------+-------------+
               |                           |
               v                           v
          PnP / RANSAC                 6D Pose
          2D-3D Matching               Refinement
               |                           |
               +-------------+-------------+
                             |
                             v
                    Visual SLAM
                             |
               +-------------+-------------+
               |                           |
               v                           v
         Visual Odometry             Bundle Adjustment
               |                           |
               +-------------+-------------+
                             |
                             v
                  Nonlinear Optimization
                             |
                             v
                     ROS 2 Integration
                             |
                             v
                 Robotic Perception Systems
```

---

# 4. Technical Modules

## Module 1: Camera Calibration and Camera Geometry

### Objective

Understand and implement the complete camera projection model, including intrinsic parameters, extrinsic transformations, and lens distortion.

### Topics

**A. Camera Models**

- Pinhole camera model.
- Perspective projection.
- Homogeneous coordinates.
- World-to-camera transformation.
- Camera-to-world transformation.
- Coordinate frame conventions.

**B. Intrinsic Calibration**

Implement Zhang's camera calibration method.

The intrinsic matrix:

\[
K =
\begin{bmatrix}
f_x & s & c_x\\
0 & f_y & c_y\\
0 & 0 & 1
\end{bmatrix}
\]

Where:

- \(f_x,f_y\): Focal lengths.
- \(c_x,c_y\): Principal point.
- \(s\): Skew parameter.

**C. Lens Distortion**

Implement:

- Radial distortion.
- Tangential distortion.
- Distortion correction.
- Image undistortion.

**D. Extrinsic Calibration**

Estimate rotation and translation between coordinate frames.

\[
T =
\begin{bmatrix}
R & t\\
0 & 1
\end{bmatrix}
\]

**E. Calibration Quality**

Evaluate:

- Reprojection error.
- Calibration stability.
- Parameter sensitivity.
- Image coverage.
- Calibration uncertainty.

### Algorithms to implement

| Algorithm | Implementation |
|---|---|
| Zhang Calibration | NumPy / SciPy |
| Checkerboard detection | OpenCV |
| ChArUco calibration | OpenCV |
| AprilTag detection | AprilTag |
| Distortion correction | NumPy / OpenCV |
| Reprojection optimization | SciPy |

### Deliverable

A camera calibration library capable of estimating camera parameters, correcting distortion, and validating calibration quality.

---

## Module 2: Multi-View Geometry

### Objective

Understand the geometric relationships between multiple camera observations.

### Topics

- Epipolar geometry.
- Epipoles and epipolar lines.
- Fundamental matrix.
- Essential matrix.
- Relative camera pose estimation.
- Feature matching.
- Triangulation.
- Two-view reconstruction.

### Mathematical Foundations

**Fundamental Matrix**

\[
x_2^T F x_1 = 0
\]

**Essential Matrix**

\[
E = [t]_\times R
\]

**Triangulation**

Given corresponding image observations from multiple cameras, estimate the 3D point that best satisfies their projection equations.

\[
x_i \sim K_i [R_i|t_i]X
\]

### Algorithms

- Eight-point algorithm.
- Normalized eight-point algorithm.
- Five-point essential matrix estimation.
- RANSAC.
- Essential matrix decomposition.
- Linear triangulation.
- Nonlinear triangulation refinement.

### Experiments

1. Estimate the fundamental matrix from feature correspondences.
2. Visualize epipolar lines.
3. Estimate relative camera rotation and translation.
4. Recover camera pose from the essential matrix.
5. Triangulate matched features.
6. Evaluate reconstruction error.

### Deliverable

A complete two-view geometric reconstruction pipeline.

---

## Module 3: Stereo Vision and Dense 3D Reconstruction

### Objective

Develop a stereo vision system that reconstructs 3D geometry from synchronized left and right camera images.

### Topics

- Stereo camera geometry.
- Stereo calibration.
- Epipolar rectification.
- Feature-based stereo matching.
- Block matching.
- Semi-Global Block Matching.
- Disparity estimation.
- Depth reconstruction.
- Point-cloud generation.

### Depth Estimation

\[
Z = \frac{fB}{d}
\]

Where:

- \(f\): Focal length.
- \(B\): Baseline.
- \(d\): Disparity.

### Algorithms

| Algorithm | Purpose |
|---|---|
| Stereo BM | Block matching |
| Stereo SGBM | Semi-global matching |
| Feature matching | Sparse correspondence |
| Triangulation | 3D point recovery |
| Deep Stereo Models | Learned disparity estimation |

### Experiments

- Compare BM and SGBM.
- Investigate the effect of baseline.
- Study depth uncertainty as disparity changes.
- Compare estimated depth against ground truth.
- Generate dense point clouds.
- Evaluate reconstruction quality.

### Deliverable

A stereo-based 3D reconstruction pipeline with disparity visualization and point-cloud export.

---

## Module 4: LiDAR-Camera Calibration and Sensor Fusion

### Objective

Estimate accurate spatial transformations between camera and LiDAR coordinate frames.

This module focuses on one of the most important geometric problems in autonomous driving and robotics.

### Topics

- Sensor coordinate systems.
- Camera-LiDAR extrinsic calibration.
- 2D-3D correspondences.
- Calibration targets.
- Targetless calibration.
- Point cloud projection.
- Geometric registration.
- Nonlinear optimization.
- Calibration drift monitoring.

### Transformation

\[
P_C = T_C^L P_L
\]

The transformed LiDAR point is projected into the camera image:

\[
p \sim K P_C
\]

### Approaches

**Target-Based Calibration**

- Checkerboard-based calibration.
- ChArUco-based calibration.
- Planar target detection.
- Geometric plane constraints.

**Targetless Calibration**

- Edge alignment.
- Depth discontinuities.
- Mutual information.
- Feature-based alignment.
- Geometric consistency.
- Optimization-based calibration.

**Point Cloud Registration**

- ICP.
- Point-to-point ICP.
- Point-to-plane ICP.
- Generalized ICP.
- FPFH feature matching.
- RANSAC registration.
- TEASER++.

### Experiments

1. Perform camera-LiDAR calibration using a target.
2. Implement targetless calibration.
3. Project LiDAR points onto camera images.
4. Introduce artificial extrinsic errors.
5. Recover the transformation through optimization.
6. Compare calibration methods.
7. Investigate calibration sensitivity and robustness.

### Deliverable

A reusable camera-LiDAR calibration and validation framework.

---

## Module 5: Hand-Eye Calibration

### Objective

Implement robot-camera calibration techniques for estimating the spatial transformation between a camera and a robotic manipulator.

### Configurations

**Eye-in-Hand**

Camera mounted on the robot end-effector.

**Eye-to-Hand**

Camera mounted externally, observing the robot.

### Mathematical Formulation

The classical hand-eye calibration problem:

\[
AX = XB
\]

Where:

- \(A\): Relative robot motion.
- \(B\): Relative camera motion.
- \(X\): Unknown hand-eye transformation.

### Algorithms

| Method | Core concept |
|---|---|
| Tsai-Lenz | Rotation and translation separation |
| Park-Martin | Lie algebra formulation |
| Horaud | Quaternion-based estimation |
| Daniilidis | Dual-quaternion formulation |
| Nonlinear refinement | Joint optimization |

### Concepts to investigate

- Rotation representations.
- SO(3) and SE(3).
- Quaternions.
- Lie algebra.
- Relative transformations.
- Motion diversity.
- Observability.
- Numerical conditioning.

### Experiments

1. Generate synthetic robot and camera poses.
2. Estimate hand-eye transformation.
3. Introduce measurement noise.
4. Compare calibration algorithms.
5. Validate with real robot measurements.
6. Perform nonlinear refinement.
7. Investigate the influence of robot motion diversity.

### Deliverable

A reusable hand-eye calibration library supporting eye-in-hand and eye-to-hand configurations.

---

## Module 6: 3D Object Pose Estimation and Registration

### Objective

Estimate the six-degree-of-freedom pose of objects relative to a camera or robot coordinate frame.

### Topics

- 2D feature extraction.
- 2D-3D correspondences.
- PnP.
- RANSAC-PnP.
- EPnP.
- RGB-D pose estimation.
- Point-cloud registration.
- Object coordinate frames.
- Pose refinement.

### Algorithms

**Perspective-n-Point**

Estimate object pose from 2D image observations and corresponding 3D object points.

\[
p_i \sim K(RP_i+t)
\]

**Point Cloud Registration**

Estimate the transformation that aligns a source point cloud with a target point cloud.

\[
T^* = \arg\min_T
\sum_i \|Tp_i-q_i\|^2
\]

### Algorithms to investigate

- PnP.
- EPnP.
- RANSAC-PnP.
- ICP.
- Point-to-plane ICP.
- FPFH.
- TEASER++.
- Nonlinear pose refinement.
- Bundle adjustment.

### Practical Application: Robotic Object Localization

```text
RGB + Depth
     |
     v
Object Detection / Segmentation
     |
     v
2D Keypoint Extraction
     |
     v
Depth Back-Projection
     |
     v
3D Keypoint Estimation
     |
     v
Geometric Registration
     |
     v
6D Object Pose
     |
     v
Camera-to-Base Transformation
     |
     v
Robot-Relative Object Pose
```

### Deliverable

A 6D object pose estimation pipeline that outputs object position and orientation in the robot base frame.

---

## Module 7: Visual SLAM and Visual Odometry

### Objective

Understand how camera motion and environmental geometry can be jointly estimated.

### Topics

- Feature detection.
- Feature tracking.
- Optical flow.
- Relative pose estimation.
- Triangulation.
- Visual odometry.
- Keyframe selection.
- Loop closure.
- Pose graph optimization.
- Bundle adjustment.

### Development Stages

1. Feature-based visual odometry.
2. Two-view geometry.
3. Monocular 3D reconstruction.
4. Stereo visual odometry.
5. Keyframe-based mapping.
6. Bundle adjustment.
7. Loop closure.
8. Global trajectory optimization.

### Important Frameworks to Study

- ORB-SLAM3.
- COLMAP.
- GTSAM.
- OpenCV.
- Sophus.

### Deliverable

A visual odometry and sparse 3D reconstruction pipeline with camera trajectory visualization.

---

## Module 8: Nonlinear Optimization and State Estimation

### Objective

Build a reusable optimization foundation for all geometric estimation modules.

Optimization is not an independent afterthought: it is central to calibration, registration, pose estimation, and SLAM.

### Topics

- Least squares.
- Weighted least squares.
- Nonlinear least squares.
- Gauss-Newton.
- Levenberg-Marquardt.
- Robust loss functions.
- Jacobian computation.
- Numerical differentiation.
- Analytical derivatives.
- Covariance estimation.
- Bundle adjustment.
- Factor graphs.

### Mathematical Formulation

General nonlinear least squares:

\[
x^* = \arg\min_x
\sum_i \|r_i(x)\|^2
\]

Gauss-Newton update:

\[
(J^TJ)\Delta x = -J^Tr
\]

Parameter update:

\[
x_{k+1}=x_k+\Delta x
\]

### Experiments

- Compare Gauss-Newton and Levenberg-Marquardt.
- Implement analytical and numerical Jacobians.
- Investigate convergence under different initializations.
- Introduce outliers and test robust losses.
- Estimate uncertainty using covariance approximations.
- Apply optimization to camera calibration and pose estimation.

### Deliverable

A reusable nonlinear geometric optimization module.

---

# 5. Shared Geometric Foundation

All modules will use common mathematical utilities.

### Coordinate Transformation Library

Implement:

- 3D rotation matrices.
- Euler angles.
- Quaternions.
- Homogeneous transformations.
- SE(3) transformations.
- SO(3) operations.
- Transformation composition.
- Transformation inversion.
- Coordinate frame conversion.

### Projection Utilities

Implement:

- 3D-to-2D projection.
- 2D-to-3D back-projection.
- Camera ray generation.
- Depth-based point reconstruction.
- Projection with lens distortion.

### Numerical Utilities

Implement:

- Matrix normalization.
- SVD.
- Eigenvalue decomposition.
- Least squares.
- Jacobian computation.
- Residual evaluation.
- Covariance estimation.

The objective is to avoid duplicate geometric implementations across different modules.

---

# 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, C++17 |
| Numerical Computing | NumPy, SciPy |
| Computer Vision | OpenCV |
| 3D Processing | Open3D, PCL |
| Optimization | SciPy, Ceres Solver |
| Geometry | Eigen, Sophus |
| Factor Graphs | GTSAM |
| Visual SLAM | ORB-SLAM3, COLMAP |
| Robotics | ROS 2 Humble |
| Visualization | RViz2, Open3D |
| GPU Computing | CUDA |
| Deep Learning | PyTorch |
| Deployment | ONNX, TensorRT |
| Testing | PyTest, GoogleTest |

---

# 7. Repository Structure

```text
OmniCal3D/
│
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── requirements.txt
├── CMakeLists.txt
├── .gitignore
│
├── configs/
│   ├── camera.yaml
│   ├── stereo.yaml
│   ├── lidar_camera.yaml
│   ├── hand_eye.yaml
│   └── slam.yaml
│
├── geometry/
│   ├── transformations/
│   │   ├── rotation.py
│   │   ├── quaternion.py
│   │   ├── se3.py
│   │   └── so3.py
│   │
│   ├── projection/
│   │   ├── pinhole.py
│   │   ├── distortion.py
│   │   └── backprojection.py
│   │
│   └── numerical/
│       ├── svd.py
│       ├── jacobian.py
│       └── least_squares.py
│
├── camera_calibration/
│   ├── intrinsic/
│   ├── extrinsic/
│   ├── distortion/
│   ├── patterns/
│   └── validation/
│
├── multiview_geometry/
│   ├── fundamental_matrix/
│   ├── essential_matrix/
│   ├── epipolar_geometry/
│   ├── pose_estimation/
│   └── triangulation/
│
├── stereo_vision/
│   ├── calibration/
│   ├── rectification/
│   ├── correspondence/
│   ├── disparity/
│   └── reconstruction/
│
├── lidar_camera_calibration/
│   ├── target_based/
│   ├── targetless/
│   ├── projection/
│   ├── registration/
│   └── validation/
│
├── hand_eye_calibration/
│   ├── tsai_lenz/
│   ├── park_martin/
│   ├── horaud/
│   ├── dual_quaternion/
│   └── nonlinear_refinement/
│
├── pose_estimation/
│   ├── pnp/
│   ├── ransac/
│   ├── keypoints/
│   ├── registration/
│   └── pose_refinement/
│
├── pointcloud/
│   ├── filtering/
│   ├── features/
│   ├── registration/
│   └── visualization/
│
├── optimization/
│   ├── least_squares/
│   ├── gauss_newton/
│   ├── levenberg_marquardt/
│   ├── robust_losses/
│   └── bundle_adjustment/
│
├── visual_slam/
│   ├── feature_tracking/
│   ├── visual_odometry/
│   ├── triangulation/
│   ├── keyframes/
│   ├── loop_closure/
│   └── pose_graph/
│
├── ros2_ws/
│   └── src/
│       ├── omnical_camera/
│       ├── omnical_stereo/
│       ├── omnical_lidar_camera/
│       ├── omnical_hand_eye/
│       └── omnical_pose_estimation/
│
├── datasets/
│   ├── README.md
│   └── download_scripts/
│
├── experiments/
│   ├── camera_calibration/
│   ├── stereo/
│   ├── lidar_camera/
│   ├── hand_eye/
│   ├── pose_estimation/
│   └── slam/
│
├── benchmarks/
│   ├── accuracy/
│   ├── runtime/
│   └── robustness/
│
├── visualization/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── regression/
│
└── docs/
    ├── mathematical_foundations.md
    ├── architecture.md
    ├── calibration_guide.md
    ├── optimization_guide.md
    └── experiments.md
```

---

# 8. Development Methodology

Every major algorithm will follow a consistent implementation and validation methodology.

### Level 1: Mathematical Understanding

Derive the algorithm and understand its assumptions, inputs, outputs, and limitations.

### Level 2: From-Scratch Implementation

Implement the algorithm using fundamental numerical operations.

Preferred tools:

- NumPy.
- SciPy.
- Eigen.
- C++.

Avoid calling the complete algorithm from OpenCV or another library at this stage.

### Level 3: Library Validation

Compare the implementation with established libraries.

Examples:

| Our implementation | Reference implementation |
|---|---|
| Zhang calibration | OpenCV |
| Fundamental matrix | OpenCV |
| Triangulation | OpenCV |
| Stereo SGBM | OpenCV |
| ICP | Open3D / PCL |
| Hand-eye calibration | OpenCV |
| PnP | OpenCV |
| Bundle adjustment | COLMAP / Ceres |

### Level 4: Robustness Analysis

Investigate:

- Measurement noise.
- Outliers.
- Poor initialization.
- Degenerate configurations.
- Numerical instability.
- Limited observations.
- Calibration uncertainty.

### Level 5: Robotic Integration

Integrate the validated algorithm into ROS 2 and test it with recorded datasets, simulation, or physical sensors.

---

# 9. Experimental Evaluation

The framework will maintain separate evaluation protocols for each module.

| Module | Primary metrics |
|---|---|
| Camera calibration | Mean reprojection error |
| Multi-view geometry | Epipolar residual |
| Stereo vision | Depth error, disparity error, bad-pixel ratio |
| LiDAR-camera calibration | Reprojection alignment error |
| Hand-eye calibration | Translation and rotation error |
| Pose estimation | ADD, ADD-S, translation error, rotation error |
| Point-cloud registration | Fitness, RMSE, registration error |
| Visual odometry | Absolute and relative trajectory error |
| Bundle adjustment | Reprojection error and convergence |

### Benchmarking Principles

- Use identical input data when comparing implementations.
- Separate accuracy from runtime.
- Report initialization and convergence behavior.
- Evaluate sensitivity to measurement noise.
- Use known ground-truth transformations wherever possible.
- Include failure cases and limitations.

No benchmark results will be reported until the corresponding experiments have been executed.

---

# 10. Datasets and Research Resources

### Camera Calibration and Multi-View Geometry

- [Middlebury Stereo](https://vision.middlebury.edu/stereo/)
- [KITTI Vision Benchmark](https://www.cvlibs.net/datasets/kitti/)
- [TUM RGB-D](https://vision.in.tum.de/data/datasets/rgbd-dataset)

### Autonomous Driving and Sensor Fusion

- [KITTI](https://www.cvlibs.net/datasets/kitti/)
- [nuScenes](https://www.nuscenes.org/)
- [Waymo Open Dataset](https://waymo.com/open/)

### Visual-Inertial Odometry

- [EuRoC MAV Dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets)
- [TUM VI Dataset](https://vision.in.tum.de/data/datasets/visual-inertial-dataset)

### Object Pose Estimation

- [BOP Benchmark](https://bop.felk.cvut.cz/)
- [LINEMOD Dataset](https://bop.felk.cvut.cz/datasets/)

### Software and Frameworks

- [OpenCV](https://opencv.org/)
- [Open3D](https://www.open3d.org/)
- [Point Cloud Library](https://pointclouds.org/)
- [COLMAP](https://colmap.github.io/)
- [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)
- [GTSAM](https://github.com/borglab/gtsam)
- [Sophus](https://github.com/strasdat/Sophus)
- [Ceres Solver](http://ceres-solver.org/)

---

# 11. Development Roadmap

The development will follow a progressive learning and implementation strategy.

| Phase | Module | Milestone |
|---|---|---|
| 01 | Geometric foundations | Coordinate transformations and camera projection |
| 02 | Camera calibration | Intrinsic and extrinsic calibration |
| 03 | Multi-view geometry | Fundamental and essential matrices |
| 04 | Stereo vision | Disparity and 3D reconstruction |
| 05 | Point-cloud processing | Registration and ICP |
| 06 | LiDAR-camera calibration | Multi-sensor extrinsics |
| 07 | Hand-eye calibration | AX = XB solvers |
| 08 | 6D pose estimation | PnP and registration-based pose |
| 09 | Nonlinear optimization | Gauss-Newton and LM |
| 10 | Visual SLAM | Visual odometry and bundle adjustment |
| 11 | ROS 2 integration | Modular robotic perception |
| 12 | Benchmarking | Accuracy, robustness and performance |

**Initial implementation priority:** Camera geometry → Multi-view geometry → Stereo vision → LiDAR-camera calibration → Hand-eye calibration.

---

# 12. Final Demonstration: Unified Robotic 3D Perception

The flagship demonstration will combine the major modules into a robotic perception workflow.

### Proposed Scenario

A robot equipped with a camera and LiDAR observes an object in its environment.

The system should:

1. Calibrate the camera.
2. Estimate camera-LiDAR extrinsics.
3. Construct a 3D representation from sensor measurements.
4. Detect and estimate the object's 6D pose.
5. Transform the object pose into the robot base frame.
6. Validate the estimated pose using geometric measurements.
7. Publish the object pose and point cloud through ROS 2.

### Expected Output

- Camera calibration parameters.
- Camera-LiDAR transformation.
- Hand-eye transformation.
- Rectified stereo images.
- Disparity and depth maps.
- Reconstructed point clouds.
- 6D object poses.
- Camera trajectory.
- Reprojection and registration error visualizations.

The final demonstration should make the relationship between geometric estimation, calibration, and real robotic perception visible and measurable.

---

# 13. Future Extensions

Once the fundamental framework is stable, possible extensions include:

- Neural implicit 3D representations.
- 3D Gaussian Splatting.
- Deep stereo matching.
- Learned 6D object pose estimation.
- Foundation-model-based 3D perception.
- Visual-inertial fusion.
- Event-camera geometry.
- Multi-camera synchronization and calibration.
- Radar-camera-LiDAR calibration.
- Neural bundle adjustment.
- Uncertainty-aware sensor fusion.
- GPU-accelerated geometric optimization.

These extensions will be developed after the classical geometric foundations are established.

---

# 14. Project Status

This repository is under active development.

The initial objective is to implement and validate classical geometric algorithms before introducing more complex learned perception methods.

| Component | Status |
|---|---|
| Geometric transformation utilities | Planned |
| Camera calibration | Planned |
| Multi-view geometry | Planned |
| Stereo reconstruction | Planned |
| Point-cloud processing | Planned |
| LiDAR-camera calibration | Planned |
| Hand-eye calibration | Planned |
| 6D pose estimation | Planned |
| Nonlinear optimization | Planned |
| Visual SLAM | Planned |
| ROS 2 integration | Planned |

---

# 15. Contribution Philosophy

The project encourages contributions focused on:

- Mathematical correctness.
- Reproducible experiments.
- Numerical stability.
- Efficient implementations.
- Clear documentation.
- Comparative benchmarking.
- Real-world robotic applications.

Each implementation should include its mathematical formulation, input/output specifications, tests, reference comparison, and experimental evaluation.

---

# 16. License

This project is intended to be released under the MIT License.

Individual datasets, pretrained models, and third-party libraries remain subject to their respective licenses and usage restrictions.

---

# 17. Closing Vision

**OmniCal3D is an effort to understand and engineer the geometric foundations of intelligent robotic perception.**

The project connects camera geometry, multi-view reconstruction, sensor calibration, 3D registration, pose estimation, and optimization into a single reusable framework.

The goal is not merely to use existing computer vision libraries, but to understand what happens underneath, reproduce the algorithms, investigate their limitations, and ultimately apply them to real robotic systems.

**From pixels to geometry. From geometry to spatial understanding. From spatial understanding to autonomous robotics.**

---

<p align="center">

**OmniCal3D — Building the Geometric Foundations of Robotic Perception.**

</p>
