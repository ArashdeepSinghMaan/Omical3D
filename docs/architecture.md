# Architecture

```
omnical3d/
├── geometry/                  shared foundation (every other module depends only on this + optimization)
│   ├── so3.py                 skew/vee, exp/log, left Jacobians, quaternions, Euler ZYX, SVD projection
│   ├── se3.py                 make/split/inverse, exp/log, adjoint, pose error, look-at
│   ├── projection.py          pinhole, Brown-Conrady distortion + converged inversion, back-projection
│   └── numerical.py           Hartley normalisation, null space, numerical Jacobian, conditioning
├── optimization/              Gauss-Newton, Levenberg-Marquardt, robust losses (IRLS),
│                              Schur-complement bundle adjustment, SE(3) pose graph
├── camera_calibration/        homography DLT, Zhang closed form, LM refinement, undistortion maps
├── multiview_geometry/        8-point, 5-point (action matrix), E decomposition, triangulation, RANSAC
├── stereo_vision/             Fusiello rectification, SAD BM, census SGM (NumPy + C++), depth
├── pointcloud/                voxel grid, normals, FPFH, Kabsch/Umeyama, ICP / point-to-plane / GICP
├── lidar_camera_calibration/  plane fitting, closed form, joint ML, mutual-information targetless
├── hand_eye_calibration/      Tsai-Lenz, Park-Martin, Horaud, Daniilidis, nonlinear refinement
├── pose_estimation/           DLT, EPnP, planar PnP, GN refinement, LO-RANSAC, ADD / ADD-S
├── visual_slam/               synthetic sequences, monocular VO, full BA, ATE / RPE
└── synthetic/                 checkerboards, two-view scenes, room clouds, ray-traced stereo + LiDAR
cpp/                           C++17 SGM aggregation kernel (ctypes) + header-only SE(3) with tests
experiments/                   exp01 … exp10 write results/*.json + figures; make_report.py builds RESULTS.md
ros2_ws/src/                   five ament_python packages wrapping the library
```

## Design decisions

* **One geometric vocabulary.** Every module uses the same `T_a_b` convention, twist ordering
  `[rho, phi]` and left-multiplicative updates, so a calibration result plugs into the next stage
  with a matrix product and nothing else.
* **Estimation = closed form + refinement.** Each estimator offers a linear/closed-form solution for
  initialisation and a nonlinear refinement built on `optimization/` (or a dedicated solver when
  structure matters, e.g. the Schur complement in BA).
* **Ground truth first.** `synthetic/` produces exact ground truth for every quantity the experiments
  measure; OpenCV is used only for reference comparisons and for checkerboard detection in ROS nodes.
* **Hot loops in C++.** The SGM path aggregation is the only per-pixel inner loop; it is written in
  C++17 and loaded through `ctypes`, with a NumPy implementation that produces identical output.
