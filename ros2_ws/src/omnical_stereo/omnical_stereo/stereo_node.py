"""Synchronised rectified stereo -> SGM disparity -> depth image + PointCloud2."""
import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2

from omnical3d.stereo_vision import disparity_to_depth, sgm


class StereoNode(Node):
    def __init__(self):
        super().__init__("omnical_stereo")
        self.f = self.declare_parameter("focal_px", 500.0).value
        self.B = self.declare_parameter("baseline_m", 0.2).value
        self.cx = self.declare_parameter("cx", 320.0).value
        self.cy = self.declare_parameter("cy", 240.0).value
        self.max_disp = self.declare_parameter("max_disparity", 64).value
        self.bridge = CvBridge()
        self.depth_pub = self.create_publisher(Image, "/omnical/depth", 1)
        self.cloud_pub = self.create_publisher(PointCloud2, "/omnical/points", 1)
        sync = ApproximateTimeSynchronizer([Subscriber(self, Image, "/left/image_rect"), Subscriber(self, Image, "/right/image_rect")], 5, 0.02)
        sync.registerCallback(self.on_pair)

    def on_pair(self, l, r):
        L, R = (self.bridge.imgmsg_to_cv2(m, "mono8") for m in (l, r))
        d = sgm(L, R, self.max_disp)
        Z = disparity_to_depth(d, self.f, self.B).astype(np.float32)
        self.depth_pub.publish(self.bridge.cv2_to_imgmsg(Z, "32FC1", header=l.header))
        v, u = np.nonzero(np.isfinite(Z))
        pts = np.c_[(u - self.cx) * Z[v, u] / self.f, (v - self.cy) * Z[v, u] / self.f, Z[v, u]]
        self.cloud_pub.publish(point_cloud2.create_cloud_xyz32(l.header, pts[::4].tolist()))


def main():
    rclpy.init()
    rclpy.spin(StereoNode())
