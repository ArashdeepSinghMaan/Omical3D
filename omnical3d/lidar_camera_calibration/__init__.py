"""Module 4: camera-LiDAR extrinsic calibration (planar target and targetless MI)."""
from .calibration import (
    MICalibResult, PlaneCalibResult, board_plane_in_camera, calibrate_joint, calibrate_mutual_information, calibrate_planes,
    fit_plane_ransac, fit_plane_svd, mi_cost, mutual_information,
)
from .simulation import R_CAM_FROM_LIDAR_NOMINAL, lidar_rays, random_board_pose_lidar, scan_board

__all__ = [
    "MICalibResult", "PlaneCalibResult", "board_plane_in_camera", "calibrate_joint", "calibrate_mutual_information",
    "calibrate_planes", "fit_plane_ransac", "fit_plane_svd", "mi_cost", "mutual_information",
    "R_CAM_FROM_LIDAR_NOMINAL", "lidar_rays", "random_board_pose_lidar", "scan_board",
]
