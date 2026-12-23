from pxr import Gf

from homeloop.sim.entities.robot.mobile_manipulator import Axis, MobileManipulator, OnboardCamera

ARM = tuple(f"arm_l{index}_joint" for index in range(1, 5))
WRIST = ("wrist_yaw_joint", "wrist_pitch_joint", "wrist_roll_joint")
# Hello Robot's own stow and home keyframes: folded back over the base, and out in front of it
STOWED, OUT = (3.14, -0.4, 0.0), (0.0, 0.0, 0.0)
POSES = {
    "rest": (0.0, STOWED),
    "look": (0.0, OUT),
    "carry": (0.03, OUT),
    "reach": (0.13, OUT),
    "hold_out": (0.13, OUT),
    "pour": (0.13, OUT),
}
LIFT_M_S = 0.5
# Where Hello Robot's home keyframe leaves the lift, which is where it starts
LIFT_HOME_M = 0.6
# The three head sensors are mounted a quarter turn round, so each picture is as wide as the sensor is tall
AR0234_M12 = (56.0, (800, 1280))
IMX378_W = (93.0, (960, 1280))
OAK_D_SR = (80.0, (1280, 800))


class Stretch(MobileManipulator):
    vendor = "Hello Robot"
    product = "Stretch 4"
    speed_m_s = 0.6
    # A wheel on a 0.174 m circle running at the base's top speed, which is how stretch_body caps a rotation
    turn_deg_s = 197.6
    # The datasheet's 70 cm/s is the hand's speed and the four segments share it; the wrist has no published rate
    arm_rad_s = 0.7 / len(ARM)
    lift_joint = "lift_joint"
    cameras = {
        "centre": OnboardCamera("camera_center_link", *IMX378_W, turned_deg=90.0),
        "left": OnboardCamera("camera_left_link", *AR0234_M12, turned_deg=-90.0),
        "right": OnboardCamera("camera_right_link", *AR0234_M12, turned_deg=90.0),
        "gripper": OnboardCamera("gripper_camera_link", *OAK_D_SR),
    }
    aimed_camera = "centre"
    hands = {"right": "grasp_center_link"}
    reach_joints = {"right": ARM}
    wrists = {"right": WRIST}
    reach_axes = ("stance",)
    # the arm telescopes in four equal segments, so each carries the same share of a reach
    poses = {pose: {"right": {**dict.fromkeys(ARM, out), **dict(zip(WRIST, wrist))}} for pose, (out, wrist) in POSES.items()}
    contacts = {"right": {kind: Gf.Matrix4d(1.0) for kind in ("power", "precision", "lateral", "hook")}}

    def build_axes(self):
        return {"stance": Axis(LIFT_M_S, self.kinematics.span(self.lift_joint), LIFT_HOME_M)}

    def posture_angles(self):
        return {self.lift_joint: self.axes["stance"].value}

    def extend_axis(self):
        return self.axes["stance"]
