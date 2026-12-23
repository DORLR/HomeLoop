from math import degrees, radians

from pxr import Gf

from homeloop.sim.entities.robot.mobile_manipulator import MobileManipulator, OnboardCamera

LEGS = ("fl", "fr", "hl", "hr")
LEADING = ("fl", "hr")
TRAILING = ("fr", "hl")
ARM = ("arm0_sh0", "arm0_sh1", "arm0_el0", "arm0_el1", "arm0_wr0", "arm0_wr1", "arm0_f1x")
POSES = {
    "rest": (0.0, -3.1, 3.0, 0.0, 1.57, 0.0, 0.0),
    "reach": (0.0, -0.6, 1.4, 0.0, 0.8, 0.0, 0.0),
    "carry": (0.0, -2.1, 1.9, 0.0, 0.2, 0.0, 0.0),
    "hold_out": (0.0, -0.4, 0.6, 0.0, -0.2, 0.0, 0.0),
    "pour": (0.0, -0.4, 0.6, 0.0, -0.2, 0.0, 0.0),
    "look": (0.0, -2.1, 1.9, 0.0, 0.2, 0.0, -0.8),
}
JAW = {"power": (0.195, 0.0, -0.030), "precision": (0.225, 0.0, -0.030), "lateral": (0.225, 0.0, -0.030), "hook": (0.235, 0.0, -0.036)}
CAM_PLUS_HOUSING_M = 0.27
# The wrist joint that tilts the gripper camera, which is the only one Spot can aim
AIM_JOINT = "arm0_wr0"
STEP_RAD = radians(15.0)
TUCK_RAD = radians(-30.0)


def stance(side):
    return {f"{side}_hx": 0.1 if side[1] == "l" else -0.1, f"{side}_hy": 0.9 if side[0] == "f" else 1.1, f"{side}_kn": -1.5}


def legs(pair, hip, knee):
    return {joint: angle + {"hy": hip, "kn": knee}.get(joint[-2:], 0.0) for side in pair for joint, angle in stance(side).items()}


class Spot(MobileManipulator):
    vendor = "Boston Dynamics"
    product = "Spot with Arm"
    speed_m_s = 1.6
    turn_deg_s = 60.0
    arm_rad_s = 1.5
    stance_m_s = 0.3
    cameras = {
        "cam_plus": OnboardCamera("base", 360.0, (1920, 960), at=(-0.233, 0.0, 0.265), near_m=CAM_PLUS_HOUSING_M),
        "gripper": OnboardCamera("arm0_link_wr1", 60.2, (640, 480), at=(0.15, 0.0, 0.0)),
    }
    aimed_camera = "gripper"
    hands = {"right": "arm0_link_wr1"}
    reach_joints = {"right": ARM[:3]}
    wrists = {"right": ARM[3:6]}
    reach_axes = ("stance",)
    poses = {pose: {"right": dict(zip(ARM, angles))} for pose, angles in POSES.items()}
    contacts = {"right": {kind: Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90.0), Gf.Vec3d(*offset)) for kind, offset in JAW.items()}}
    stand = {joint: angle for side in LEGS for joint, angle in stance(side).items()}
    feet = {f"{side}_lleg": ((-0.0018, 0.0003, -0.363), (f"{side}_hx", f"{side}_hy", f"{side}_kn")) for side in LEGS}
    gait = {
        0.00: {**legs(LEADING, -STEP_RAD, 0.0), **legs(TRAILING, STEP_RAD, 0.0)},
        0.25: {**legs(LEADING, 0.0, 0.0), **legs(TRAILING, 0.0, TUCK_RAD)},
        0.50: {**legs(LEADING, STEP_RAD, 0.0), **legs(TRAILING, -STEP_RAD, 0.0)},
        0.75: {**legs(LEADING, 0.0, TUCK_RAD), **legs(TRAILING, 0.0, 0.0)},
    }

    def aiming_angles(self):
        return self.angles if self.held else self.base_angles("look")

    def look(self, down_deg):
        if self.held:
            return 0.0
        angles = self.base_angles("look")
        level = angles[AIM_JOINT]
        low, high = (degrees(limit - level) for limit in self.kinematics.span(AIM_JOINT))
        reached = min(max(down_deg, low), high)
        self.pose_arms("look")
        self.target = {**self.target, AIM_JOINT: level + radians(reached)}
        self.aiming = True
        return reached
