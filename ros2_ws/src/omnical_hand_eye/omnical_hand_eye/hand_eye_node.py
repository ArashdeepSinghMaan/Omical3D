"""Records (base->gripper, camera->target) pose pairs and solves AX = XB.

Call the /omnical/hand_eye/capture service at each robot station and
/omnical/hand_eye/solve when done; the result is published as a static TF.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_srvs.srv import Trigger

from omnical3d.geometry import make_T, quat_to_rotmat
from omnical3d.hand_eye_calibration import calibrate_hand_eye


def pose_to_T(p):
    q = p.orientation
    return make_T(quat_to_rotmat([q.w, q.x, q.y, q.z]), [p.position.x, p.position.y, p.position.z])


class HandEyeNode(Node):
    def __init__(self):
        super().__init__("omnical_hand_eye")
        self.method = self.declare_parameter("method", "park_martin").value
        self.eye_to_hand = self.declare_parameter("eye_to_hand", False).value
        self.gripper = self.target = None
        self.pairs = []
        self.create_subscription(PoseStamped, "/robot/gripper_pose", lambda m: setattr(self, "gripper", pose_to_T(m.pose)), 5)
        self.create_subscription(PoseStamped, "/omnical/target_pose", lambda m: setattr(self, "target", pose_to_T(m.pose)), 5)
        self.create_service(Trigger, "/omnical/hand_eye/capture", self.capture)
        self.create_service(Trigger, "/omnical/hand_eye/solve", self.solve)

    def capture(self, req, res):
        if self.gripper is None or self.target is None:
            res.success, res.message = False, "no poses received yet"
        else:
            self.pairs.append((self.gripper.copy(), self.target.copy()))
            res.success, res.message = True, f"{len(self.pairs)} stations"
        return res

    def solve(self, req, res):
        if len(self.pairs) < 3:
            res.success, res.message = False, "need at least 3 stations"
            return res
        X = calibrate_hand_eye([g for g, _ in self.pairs], [t for _, t in self.pairs], self.method, self.eye_to_hand, refine=True)
        res.success, res.message = True, np.array2string(X, precision=5)
        return res


def main():
    rclpy.init()
    rclpy.spin(HandEyeNode())
