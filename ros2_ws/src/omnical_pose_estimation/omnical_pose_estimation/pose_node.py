"""2D keypoints (+ optional LiDAR) -> 6D object pose -> robot base frame (geometry_msgs/PoseStamped)."""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from omnical3d.geometry import rotmat_to_quat
from omnical3d.pose_estimation import solve_pnp_ransac


class PoseNode(Node):
    def __init__(self):
        super().__init__("omnical_pose_estimation")
        self.K = np.array(self.declare_parameter("K", [800.0, 0.0, 640.0, 0.0, 800.0, 360.0, 0.0, 0.0, 1.0]).value).reshape(3, 3)
        self.model = np.array(self.declare_parameter("model_keypoints", [0.0] * 39).value).reshape(-1, 3)
        self.T_b_c = np.array(self.declare_parameter("T_base_camera", np.eye(4).ravel().tolist()).value).reshape(4, 4)
        self.rng = np.random.default_rng(0)
        self.pub = self.create_publisher(PoseStamped, "/omnical/object_pose", 1)
        # Keypoints from an upstream detector as a flat [u0, v0, u1, v1, ...] array
        self.create_subscription(Float64MultiArray, "/detector/keypoints", self.on_keypoints, 5)

    def on_keypoints(self, msg):
        uv = np.array(msg.data).reshape(-1, 2)
        R, t, inl, _ = solve_pnp_ransac(self.model, uv, self.K, self.rng)
        if R is None:
            return
        T = self.T_b_c @ np.block([[R, t[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
        q = rotmat_to_quat(T[:3, :3])
        out = PoseStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "base_link"
        out.pose.position.x, out.pose.position.y, out.pose.position.z = T[:3, 3].tolist()
        out.pose.orientation.w, out.pose.orientation.x, out.pose.orientation.y, out.pose.orientation.z = q.tolist()
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(PoseNode())
