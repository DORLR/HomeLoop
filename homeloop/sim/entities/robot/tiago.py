from math import pi

from pxr import Gf

from homeloop.sim.entities.robot.mobile_manipulator import Axis, MobileManipulator, OnboardCamera

ARM = tuple(f"arm_{index}_joint" for index in range(1, 8))
POSES = {
    "rest": (0.50, -1.34, -0.48, 1.94, -1.49, 1.37, 0.0),
    "carry": (0.21, 0.35, -0.2, 0.8, -1.57, 1.37, 0.0),
    "reach": (1.61, -0.93, -3.14, 1.83, -1.577, -0.62, -1.577),
    "hold_out": (1.61, -0.93, -3.14, 1.83, -1.577, -0.62, -1.577),
    "pour": (1.61, -0.93, -3.14, 1.83, -1.577, -0.62, -1.577),
}
LIFT_M_S = 0.05
HEAD_RAD_S = 63 * 2 * pi / 60


class Tiago(MobileManipulator):
    vendor = "PAL Robotics"
    product = "TIAGo"
    speed_m_s = 1.0
    turn_deg_s = 60.0
    arm_rad_s = 1.5
    lift_joint = "torso_lift_joint"
    head_joint = "head_2_joint"
    cameras = {"head": OnboardCamera("head_front_camera_link", 60.0, (640, 480))}
    aimed_camera = "head"
    hands = {"right": "gripper_grasping_frame"}
    reach_joints = {"right": ARM[:4]}
    wrists = {"right": ARM[4:]}
    reach_axes = ("stance",)
    poses = {pose: {"right": dict(zip(ARM, angles))} for pose, angles in POSES.items()}
    contacts = {"right": {kind: Gf.Matrix4d(1.0) for kind in ("power", "precision", "lateral", "hook")}}

    def build_axes(self):
        low, high = self.kinematics.span(self.head_joint)
        return {"stance": Axis(LIFT_M_S, self.kinematics.span(self.lift_joint)), "head": Axis(HEAD_RAD_S, (-high, -low))}

    def posture_angles(self):
        return {self.lift_joint: self.axes["stance"].value, self.head_joint: -self.axes["head"].value}

    def gaze_axis(self):
        return self.axes["head"]

    def extend_axis(self):
        return self.axes["stance"]
