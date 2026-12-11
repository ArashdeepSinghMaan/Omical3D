# Experiments

| script | module | what it measures |
|---|---|---|
| `exp01_camera_calibration.py` | 1 | Zhang vs OpenCV, noise, views, covariance vs Monte-Carlo, undistortion |
| `exp02_multiview_geometry.py` | 2 | raw vs normalised 8-point, 5-point RANSAC vs OpenCV, triangulation |
| `exp03_stereo.py` | 3 | BM / SGM (NumPy, C++) vs OpenCV, rectification, depth error vs baseline |
| `exp04_pointcloud_registration.py` | 4 | ICP variants' basin, FPFH + RANSAC global registration |
| `exp05_lidar_camera.py` | 4 | closed form vs LiDAR-only vs joint ML, MI targetless, overlay sensitivity |
| `exp06_hand_eye.py` | 5 | four solvers + LM vs noise, stations, motion diversity, eye-to-hand |
| `exp07_pose_estimation.py` | 6 | PnP vs OpenCV, RANSAC-PnP, RGB-D vs PnP object localisation (ADD) |
| `exp08_optimization.py` | 8 | GN vs LM basin, Jacobian check, robust losses, covariance |
| `exp09_visual_slam.py` | 7 | VO + BA (ATE / RPE), pose-graph loop closure |
| `exp10_unified_demo.py` | all | end-to-end chain with estimated calibrations, error budget, coverage ablation |

Run everything with `python experiments/run_all.py` (≈6 min on 2 cores) or a subset with
`python experiments/run_all.py 3 5`. Results land in `results/*.json` and `results/figures/`;
`results/RESULTS.md` is regenerated from the JSON on every run.
