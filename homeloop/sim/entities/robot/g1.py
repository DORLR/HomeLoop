from math import radians

from pxr import Gf

from homeloop.sim.entities.robot.mobile_manipulator import Axis, MobileManipulator, OnboardCamera

SIDES = ("right", "left")
STAND = {"hip_pitch": -0.20, "knee": 0.42, "ankle_pitch": -0.23}
WRIST_JOINTS = ("wrist_roll", "wrist_pitch", "wrist_yaw")
REACH_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
ARM_JOINTS = (*REACH_JOINTS, *WRIST_JOINTS)
MIRRORED = ("roll", "yaw")
POSES = {
    "rest": (1.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "carry": (0.0, 0.0, 0.0, 1.00, 0.0, 0.0, 0.0),
    "reach": (-0.55, -0.12, 0.10, 0.85, 0.0, 0.0, 0.0),
    "hold_out": (-0.75, -0.14, 0.15, 1.00, 0.0, 0.0, 0.0),
    "pour": (-1.05, -0.20, 0.15, 0.55, 0.0, 0.0, 0.0),
}
D435I = (69.0, (1280, 720))
DEX3 = {"precision": (0.084, 0.084, 0.0), "power": (0.090, 0.052, 0.0), "hook": (0.090, 0.052, 0.0), "platform": (0.045, 0.020, 0.0)}


def joint(side, name):
    return f"{side}_{name}_joint"


def arm_pose(angles, side):
    return {joint(side, name): -angle if side == "left" and name.endswith(MIRRORED) else angle for name, angle in zip(ARM_JOINTS, angles)}


def contact_frame(offset, side):
    x, y, z = offset
    left = side == "left"
    return Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Vec3d(1, 0, 0), 180.0 if left else 0.0), Gf.Vec3d(x, -y if left else y, z))


class G1Family(MobileManipulator):
    vendor = "Unitree"
    turn_deg_s = 60.0
    arm_rad_s = 1.5
    waist_rad_s = radians(45.0)
    waist_joint = "waist_pitch_joint"
    aimed_camera = "head"
    reach_joints = {side: tuple(joint(side, name) for name in REACH_JOINTS) for side in SIDES}
    stance_m_s = 0.3
    stand = {joint(side, name): angle for side in SIDES for name, angle in STAND.items()}
    feet = {f"{side}_ankle_roll_link": ((0.0, 0.0, 0.0), tuple(joint(side, name) for name in STAND)) for side in SIDES}
    flat_feet = True
    reach_axes = ("waist", "stance")
    wrists = {side: tuple(joint(side, name) for name in WRIST_JOINTS) for side in SIDES}
    poses = {pose: {side: arm_pose(angles, side) for side in SIDES} for pose, angles in POSES.items()}
    opening_joints = {joint("right", "shoulder_yaw"): -1.0, joint("left", "shoulder_yaw"): 1.0}
    opening_rad = 0.4

    def build_axes(self):
        return {**super().build_axes(), "waist": Axis(self.waist_rad_s, self.kinematics.span(self.waist_joint))}

    def posture_angles(self):
        return {**super().posture_angles(), self.waist_joint: self.axes["waist"].value}

    def gaze_axis(self):
        return self.axes["waist"]

    def extend_axis(self):
        return self.axes["waist"]

    def base_angles(self, pose):
        """Two hands carrying one thing spread to its width, which is what holds it up."""
        angles = super().base_angles(pose)
        return self.opened(angles, self.opening(angles)) if len(self.hold) == 2 else angles

    def opened(self, angles, amount):
        return {**angles, **{name: angles[name] + direction * amount for name, direction in self.opening_joints.items()}}

    def opening(self, angles):
        wanted = (self.hold["right"].frame.ExtractTranslation() - self.hold["left"].frame.ExtractTranslation()).GetLength()
        low, high = -self.opening_rad, self.opening_rad
        for _ in range(20):
            middle = (low + high) / 2
            self.hold_pose(self.opened(angles, middle))
            low, high = (middle, high) if self.gap() < wanted else (low, middle)
        return (low + high) / 2

    def gap(self):
        right, left = (self.contact(side).ExtractTranslation() for side in ("right", "left"))
        return (right - left).GetLength()


STEP_RAD = radians(15.0)
DEX1_JAW_M = 0.120
GRIPPER_KINDS = ("power", "precision", "lateral", "hook")
SWING_RAD = radians(30.0)


def leg(side, hip, knee):
    return {joint(side, "hip_pitch"): STAND["hip_pitch"] + hip, joint(side, "knee"): STAND["knee"] + knee,
            joint(side, "ankle_pitch"): STAND["ankle_pitch"] - hip - knee}


class G1EDU(G1Family):
    product = "G1 EDU"
    speed_m_s = 2.0
    cameras = {"head": OnboardCamera("d435_link", *D435I)}
    hands = {side: f"{side}_hand_base_link" for side in SIDES}
    contacts = {side: {kind: Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, DEX1_JAW_M, 0.0)) for kind in GRIPPER_KINDS} for side in SIDES}
    gait = {
        0.00: {**leg("right", -STEP_RAD, 0.0), **leg("left", STEP_RAD, 0.0)},
        0.25: {**leg("right", 0.0, 0.0), **leg("left", 0.0, SWING_RAD)},
        0.50: {**leg("right", STEP_RAD, 0.0), **leg("left", -STEP_RAD, 0.0)},
        0.75: {**leg("right", 0.0, SWING_RAD), **leg("left", 0.0, 0.0)},
    }


class G1D(G1Family):
    product = "G1-D Ultimate"
    speed_m_s = 1.5
    stance_m_s = 0.06
    waist_joint = "Yaw_Joint"
    lift_joints = ("LZ_mt_Joint", "LZ_it_Joint")
    cameras = {"head": OnboardCamera("head_link", *D435I, at=(0.074, 0.0, 0.493))}
    hands = {side: f"{side}_hand_palm_link" for side in SIDES}
    contacts = {side: {kind: contact_frame(offset, side) for kind, offset in DEX3.items()} for side in SIDES}
    stand = {}
    feet = {}
    flat_feet = False

    def build_axes(self):
        return {**super().build_axes(), "stance": Axis(self.stance_m_s, (0.0, sum(self.kinematics.span(joint)[1] for joint in self.lift_joints)))}

    def posture_angles(self):
        return {**super().posture_angles(), **{joint: self.axes["stance"].value / len(self.lift_joints) for joint in self.lift_joints}}
