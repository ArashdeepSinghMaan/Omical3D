# ROS 2 integration (Humble)

Five `ament_python` packages wrap the `omnical3d` library:

| package | node | in | out |
|---|---|---|---|
| `omnical_camera` | `calibration_node` | `/image_raw` | `/omnical/camera_info` |
| `omnical_stereo` | `stereo_node` | `/left/image_rect`, `/right/image_rect` | `/omnical/depth`, `/omnical/points` |
| `omnical_lidar_camera` | `extrinsics_node` | `T_c_l.yaml` | static TF `camera_optical → lidar` |
| `omnical_hand_eye` | `hand_eye_node` | `/robot/gripper_pose`, `/omnical/target_pose` + capture/solve services | hand-eye transform |
| `omnical_pose_estimation` | `pose_node` | `/detector/keypoints` | `/omnical/object_pose` (base_link) |

```bash
pip install -e ../            # makes omnical3d importable
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 run omnical_stereo stereo_node --ros-args -p baseline_m:=0.12 -p focal_px:=700.0
```

**Status: written against the Humble APIs but not yet built or run** — the development
environment for this release had no ROS 2 installation. The algorithms they call are the
tested library functions; the node plumbing itself is untested. An example of the pose
message the pipeline produces is in `results/exp10_example_pose_msg.json`.
