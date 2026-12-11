"""Collects checkerboard detections from /image_raw and calibrates with omnical3d (Zhang + LM).

Publishes sensor_msgs/CameraInfo on /omnical/camera_info once enough views are collected.
"""
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from omnical3d.camera_calibration import calibrate_camera
from omnical3d.synthetic import checkerboard_points


class CalibrationNode(Node):
    def __init__(self):
        super().__init__("omnical_camera_calibration")
        self.rows = self.declare_parameter("rows", 7).value
        self.cols = self.declare_parameter("cols", 10).value
        self.square = self.declare_parameter("square_size_m", 0.03).value
        self.min_views = self.declare_parameter("min_views", 15).value
        self.board = checkerboard_points(self.rows, self.cols, self.square)
        self.views, self.bridge = [], CvBridge()
        self.pub = self.create_publisher(CameraInfo, "/omnical/camera_info", 1)
        self.create_subscription(Image, "/image_raw", self.on_image, 5)

    def on_image(self, msg):
        gray = self.bridge.imgmsg_to_cv2(msg, "mono8")
        ok, corners = cv2.findChessboardCorners(gray, (self.cols, self.rows))  # detection only
        if not ok:
            return
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        self.views.append(corners.reshape(-1, 2).astype(float))
        self.get_logger().info(f"view {len(self.views)}/{self.min_views}")
        if len(self.views) >= self.min_views:
            res = calibrate_camera([self.board] * len(self.views), self.views)
            info = CameraInfo(header=msg.header, width=msg.width, height=msg.height, distortion_model="plumb_bob")
            info.k = res.K.ravel().tolist()
            info.d = res.dist.tolist()
            info.p = np.hstack([res.K, np.zeros((3, 1))]).ravel().tolist()
            self.pub.publish(info)
            self.get_logger().info(f"calibrated: RMS {res.rms:.3f} px")
            self.views.clear()


def main():
    rclpy.init()
    rclpy.spin(CalibrationNode())
