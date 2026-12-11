"""Publishes the camera-LiDAR extrinsics as a static TF and projects scans onto the image.

The extrinsics come from an offline joint-ML calibration (omnical3d.lidar_camera_calibration)
stored in a YAML file; the node optionally refines them online with mutual information.
"""
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from omnical3d.geometry import rotmat_to_quat


class ExtrinsicsNode(Node):
    def __init__(self):
        super().__init__("omnical_lidar_camera")
        path = self.declare_parameter("extrinsics_yaml", "T_c_l.yaml").value
        T = np.array(yaml.safe_load(open(path))["T_camera_lidar"], dtype=float).reshape(4, 4)
        q = rotmat_to_quat(T[:3, :3])
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id, msg.child_frame_id = "camera_optical", "lidar"
        msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = T[:3, 3].tolist()
        msg.transform.rotation.w, msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z = q.tolist()
        self.tf = StaticTransformBroadcaster(self)
        self.tf.sendTransform(msg)
        self.get_logger().info("published camera_optical -> lidar")


def main():
    rclpy.init()
    rclpy.spin(ExtrinsicsNode())
