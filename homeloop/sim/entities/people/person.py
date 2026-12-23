from copy import deepcopy
from math import atan2, copysign, cos, degrees, radians, sin

from pxr import Gf, UsdGeom

from homeloop.sim.entities.base import Entity
from homeloop.sim.entities.people.activities import create
from homeloop.sim.entities.people.animation import Animation
from homeloop.sim.entities.people.attachments import CarriedObject, HangingObject
from homeloop.sim.entities.people.eyes import Eyes
from homeloop.sim.entities.people.navigation import standing_position
from homeloop.sim.entities.people.wardrobe import checked, dress
from homeloop.sim.navigation import box
from homeloop.sim.stage import add_asset, asset_clips, box_of

TURN_DEG_S = 270.0
ARM_JOINTS = (("L_Upperarm", "L_Forearm", "L_Hand"), ("R_Upperarm", "R_Forearm", "R_Hand"))
PALMS = ("L_Mid1", "R_Mid1")
GRIP_M = 0.07
LEAN_M = 0.33


class Person(Entity):
    label = "person"

    def __init__(self, asset, activity, name=None, role="resident", wearing=None, joint_names=None,
                 rig_yaw_deg=90.0, radius_m=0.25, height_m=1.8, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.name = name
        self.role = role
        self.wearing = checked(wearing or {})
        self.joint_names = joint_names or {}
        self.rig_yaw_deg = rig_yaw_deg
        self.radius_m = radius_m
        self.height_m = height_m
        self.pressing = None
        self.carrying = None
        self._doing = None
        self.activity = activity

    @property
    def activity(self):
        return deepcopy(self._activity)

    @activity.setter
    def activity(self, spec):
        activity = self.prepare_activity(spec)
        if self._doing is not None:
            self._doing.stop()
        self._doing = activity
        self._activity = deepcopy(spec)
        if self.prim is not None:
            UsdGeom.Imageable(self.prim).MakeVisible()
            self.eyes.open(self.awake)

    def prepare_activity(self, spec):
        activity = create(spec)
        missing = activity.required_clips - asset_clips(self.asset)
        if missing:
            raise ValueError(f"person {self.id!r}, activity {spec!r}: asset {self.asset!r} lacks clips {sorted(missing)}")
        return activity

    @property
    def awake(self):
        return self._doing.awake

    def spawn(self, home):
        self.prim = add_asset(home.stage, self)
        if box_of(self.prim).IsEmpty():
            raise ValueError(f"{self.prim.GetPath()} has no geometry")
        dress(self.prim, self.wearing)
        xform = UsdGeom.Xformable(self.prim)
        self.translate = xform.AddTranslateOp()
        self.rotate = xform.AddRotateZOp()
        self.animation = Animation(self.prim, self.joint_names)
        for joint in ("Hip", "Head", "L_Thigh", "L_Calf", *PALMS, *(joint for arm in ARM_JOINTS for joint in arm)):
            self.animation.rig.index(joint)
        self.animation.require(self._doing.required_clips)
        self.eyes = Eyes(self.prim, self.animation)
        self.eyes.open(self.awake)
        if self.at is not None:
            self.at = standing_position(home, self, self.at)
        self._doing.step(self, home, 0.0)

    def step(self, home, dt):
        self._doing.step(self, home, dt)
        if self.carrying is not None:
            if home.robot.held is self.carrying.object:
                self.carrying = None
            else:
                self.carrying.follow()

    def carry(self, home, item):
        if any(grasp.kind == "hook" for grasp in item.grasps):
            self.carrying = HangingObject(item, home.bounds(item), self.animation, "R_Mid2")
        else:
            grip = self.animation.joint_local_point("carry", "L_Hand", self.animation.metadata("carry", "carryBoxCenter"))
            self.carrying = CarriedObject(item, home.bounds(item), self.animation, "L_Hand", grip)
        self.carrying.follow()

    def receive(self, home, item):
        centre, joints = home.bounds(item).GetMidpoint(), self.joints()
        palm = min(PALMS, key=lambda joint: (joints[joint] - centre).GetLength())
        self.carrying = CarriedObject(item, home.bounds(item), self.animation, palm)
        self.carrying.follow()

    def put_down(self):
        self.carrying.put_down(self.at[2])
        self.carrying = None

    def face(self, point, dt):
        heading = degrees(atan2(point[1] - self.at[1], point[0] - self.at[0]))
        error = (heading - self.yaw_deg + 180.0) % 360.0 - 180.0
        step = TURN_DEG_S * dt
        self.yaw_deg = heading if abs(error) <= step else self.yaw_deg + copysign(step, error)

    def place(self, position, yaw_deg):
        self.translate.Set(Gf.Vec3d(*position))
        self.rotate.Set(yaw_deg + self.rig_yaw_deg)

    def place_hips(self, pose, seat, yaw_deg):
        hip_x, hip_y, hip_z = self.animation.rig.hip(pose)
        turn = radians(yaw_deg + self.rig_yaw_deg)
        x, y, z = seat
        position = (x - cos(turn) * hip_x + sin(turn) * hip_y, y - sin(turn) * hip_x - cos(turn) * hip_y, z - hip_z)
        self.place(position, yaw_deg)

    def hide(self):
        UsdGeom.Imageable(self.prim).MakeInvisible()

    def present(self):
        return UsdGeom.Imageable(self.prim).ComputeVisibility() != UsdGeom.Tokens.invisible

    def body(self):
        """The posed body, boxed along its heading."""
        heading = radians(self.yaw_deg)
        return box(self.animation.surface(), (cos(heading), sin(heading)))

    def joints(self):
        return self.animation.joints()

    def reaches(self, point):
        shoulder, reach_m = self.nearest_reach(point)
        return (shoulder - point).GetLength() <= reach_m

    def nearest_reach(self, point):
        joints = self.joints()
        shoulder, elbow, hand = min(ARM_JOINTS, key=lambda arm: (joints[arm[0]] - point).GetLength())
        arm_m = (joints[elbow] - joints[shoulder]).GetLength() + (joints[hand] - joints[elbow]).GetLength()
        return joints[shoulder], arm_m + GRIP_M + LEAN_M
