from dataclasses import dataclass
from math import asin, atan2, ceil, copysign, cos, degrees, hypot, radians, sin, tan

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

from homeloop.errors import SkillFailed
from homeloop.sim.entities.base import Entity
from homeloop.sim.entities.robot.arm import AXES, Kinematics
from homeloop.sim.feed import Feed
from homeloop.sim.navigation import Band
from homeloop.sim.render import SPHERICAL, Lens
from homeloop.sim.stage import ASSETS, add_asset

CAMERA_FROM_LINK = Gf.Matrix4d(0, -1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 1)
ALIGNED_DEG = 1.0
REACHED_M = 0.02
TURN_M = REACHED_M / radians(ALIGNED_DEG)
PLANTED_M = 0.005
SOLVE_STEPS = 80
NUDGE = 0.005
STEP_LIMIT = 0.3
DAMPING = 0.02
CROUCH_STEP_M = 0.05
FOOTPRINT_BAND_M = 0.1
FOCAL_MM = 10.0
LEAN_STEPS = 10
BACK, LEAN = "pelvis_back", "pelvis_lean"
HINGE_BACK, HINGE_LEAN = 0.6, 1.5
POUR_TIP_DEG = 55.0
SWEEP_OVERLAP_DEG = 5.0
UP = Gf.Vec3d(0, 0, 1)
ACROSS = Gf.Vec3d(0, 1, 0)
YAW = Gf.Vec3d(0, 0, 1)
ROLL = Gf.Vec3d(1, 0, 0)
NO_FREE_HAND = "no free hand; place or hand off what it holds first"


def camera_down_deg(camera):
    forward = UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).TransformDir(Gf.Vec3d(0, 0, -1))
    return degrees(asin(-forward[2] / forward.GetLength()))


def turn_vector(turn):
    return Gf.Vec3d(turn.GetAxis()) * radians(turn.GetAngle())


def mesh_points(prim):
    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
    world = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    return points @ world[:3, :3] + world[3, :3]


def within(error, tolerance):
    return bool(np.all(np.linalg.norm(error.reshape(-1, 3), axis=1) <= tolerance))


def short_by(gap):
    across = hypot(gap[0], gap[1])
    if abs(gap[2]) > across:
        return f"too {'high' if gap[2] > 0 else 'low'} for this robot; its hand stops {abs(gap[2]):.2f} m short"
    return f"out of reach; its hand stops {across:.2f} m short"


def set_lens(camera, fov_deg, resolution):
    camera.CreateFocalLengthAttr(FOCAL_MM)
    if fov_deg < 360.0:
        camera.CreateHorizontalApertureAttr(2 * FOCAL_MM * tan(radians(fov_deg) / 2))
        return
    width, height = resolution
    prim = camera.GetPrim()
    prim.CreateAttribute("cameraProjectionType", Sdf.ValueTypeNames.Token).Set(SPHERICAL)
    for name, value in (("fthetaMaxFov", fov_deg), ("fthetaWidth", width), ("fthetaHeight", height), ("fthetaCx", width / 2), ("fthetaCy", height / 2)):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(float(value))


def mount(stage, body, name, camera):
    prim = UsdGeom.Camera.Define(stage, body.GetPath().AppendPath(f"{camera.link}/{name}_camera"))
    set_lens(prim, camera.fov_deg, camera.resolution)
    prim.CreateClippingRangeAttr(Gf.Vec2f(camera.near_m, 100.0))
    turn = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), camera.turned_deg))
    prim.AddTransformOp().Set(turn * CAMERA_FROM_LINK * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*camera.at)))
    return prim


def between(table, x):
    keys = sorted(table)
    before = max(key for key in keys if key <= x)
    after = min((key for key in keys if key >= x), default=before)
    blend = 0.0 if after == before else (x - before) / (after - before)
    return {joint: table[before][joint] + (table[after][joint] - table[before][joint]) * blend for joint in table[before]}


class Axis:
    def __init__(self, rate, limits, start=0.0):
        self.rate = rate
        self.limits = limits
        self.value = start
        self.target = start

    def advance(self, dt):
        error = self.target - self.value
        self.value += copysign(min(abs(error), self.rate * dt), error)

    @property
    def idle(self):
        return self.value == self.target


@dataclass(frozen=True)
class OnboardCamera:
    link: str
    fov_deg: float
    resolution: tuple[int, int]
    at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    near_m: float = 0.05
    # How far round the sensor sits on its mount, which the picture is turned back by
    turned_deg: float = 0.0


class MobileManipulator(Entity):
    label = "robot"
    speed_m_s: float
    turn_deg_s: float
    arm_rad_s: float
    cameras: dict[str, OnboardCamera]
    aimed_camera: str
    hands: dict[str, str]
    reach_joints: dict[str, tuple[str, ...]]
    reach_axes: tuple[str, ...] = ()
    wrists: dict[str, tuple[str, ...]]
    poses: dict[str, dict[str, dict[str, float]]]
    contacts: dict[str, dict[str, Gf.Matrix4d]]
    stand: dict[str, float] = {}
    feet: dict[str, tuple[tuple[float, float, float], tuple[str, ...]]] = {}
    flat_feet: bool = False
    stance_m_s: float = 0.0
    gait: dict[float, dict[str, float]] | None = None

    def __init__(self, asset, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.dominant = next(iter(self.hands))
        self.held = None
        self.hold = {}
        self.tilt_target = None
        self.route = []
        self.shuffle = None
        self.gaze_target = 0.0
        self.travelled = 0.0
        self.stride_m = self.lift = None
        self.heading_deg = self.yaw_deg
        self.axes = {}
        self.then = None
        self.pivot = np.zeros(2)

    def footprint(self):
        stage = Usd.Stage.Open(str(ASSETS / self.asset))
        root = stage.GetDefaultPrim()
        Kinematics(root.GetChild("body")).pose({**self.stand, **self.base_angles("rest")})
        points = np.concatenate([mesh_points(prim) for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                                 if prim.IsA(UsdGeom.Mesh) and UsdGeom.Mesh(prim).GetPointsAttr().HasAuthoredValue()])
        # A body that steps turns about the middle of its own footprint; one on wheels turns about its frame
        self.pivot = (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2 if self.feet else np.zeros(2)
        points[:, :2] -= self.pivot
        band = np.floor(points[:, 2] / FOOTPRINT_BAND_M).astype(int)
        across, around = np.abs(points[:, 1]), np.hypot(points[:, 0], points[:, 1])
        return [Band(level * FOOTPRINT_BAND_M, (level + 1) * FOOTPRINT_BAND_M, float(across[band == level].max()),
                     float(around[band == level].max()), float(points[band == level, 0].max()), float(-points[band == level, 0].min()))
                for level in np.unique(band)]

    @property
    def holding(self):
        return self.held.id if self.held else None

    @property
    def idle(self):
        return not self.route and self.yaw_deg == self.heading_deg and self.then is None and self.settled()

    def settled(self):
        return self.shuffle is None and self.angles == self.target and all(axis.idle for axis in self.axes.values())

    @property
    def moving(self):
        return bool(self.route) or self.shuffle is not None

    def spawn(self, home):
        self.prim = add_asset(home.stage, self)
        self.at = list(home.place(self.at))
        self.root_xform = UsdGeom.Xformable(self.prim).MakeMatrixXform()
        body = self.prim.GetChild("body")
        self.kinematics = Kinematics(body)
        self.axes = self.build_axes()
        self.place_root()
        self.stride_m, self.lift = self.paces() if self.gait else (None, None)
        self.angles = self.base_angles("rest")
        self.target = dict(self.angles)
        self.camera_prims = {name: mount(home.stage, body, name, camera) for name, camera in self.cameras.items()}
        self.lenses = {}
        self.aiming = False
        self.stand_off_m, self.natural_m = self.reach_point()
        self.pose()
        self.place_root()
        self.spans = {(side, kind): self.span(side, kind) for side in self.hands for kind in self.contacts[side]}
        self.mount_down_deg = camera_down_deg(self.camera_prims[self.aimed_camera])

    def step(self, home, dt):
        self.follow_route(dt)
        if self.shuffle is not None and self.advance_to(self.shuffle, dt):
            self.shuffle = None
        self.turn(dt)
        self.move_arm(dt)
        for axis in self.axes.values():
            axis.advance(dt)
        self.pose()
        self.place_root()
        if self.then and self.settled():
            then, self.then = self.then, None
            then()
        if self.held:
            self.carry()

    def build_axes(self):
        if not self.feet:
            return {}
        self.crouch = self.crouch_table()
        return {"stance": Axis(self.stance_m_s, (0.0, max(self.crouch)))}

    def crouch_table(self):
        joints = [joint for _, leg in self.feet.values() for joint in leg]
        angles = {**{joint: self.stand.get(joint, 0.0) for joint in joints}, BACK: 0.0, LEAN: 0.0}
        self.kinematics.pose({**self.stand, **angles})
        rest = {link: self.kinematics.world(link) for link in self.feet}
        balance = self.kinematics.centre_of_mass()
        table = {0.0: angles}
        drop = CROUCH_STEP_M
        while True:
            hinged = {**angles, BACK: angles[BACK] + HINGE_BACK * CROUCH_STEP_M, LEAN: angles[LEAN] + HINGE_LEAN * CROUCH_STEP_M}
            for seed in (hinged, angles):
                found, error = self.solved(seed, joints + [BACK, LEAN], lambda trial: self.feet_error(trial, rest, balance, drop), PLANTED_M)
                if within(error, PLANTED_M):
                    break
            else:
                return table
            table[round(drop, 3)] = angles = found
            drop += CROUCH_STEP_M

    def paces(self):
        root = self.root_xform.Get().GetInverse()

        def soles(angles):
            self.kinematics.pose({**self.stand, **angles})
            return [root.Transform(self.kinematics.world(link).Transform(Gf.Vec3d(*point))) for link, (point, _) in self.feet.items()]

        ground = min(sole[2] for sole in soles({}))
        lift = {phase: ground - min(sole[2] for sole in soles(angles)) for phase, angles in self.gait.items()}
        start, middle = soles(self.gait[0.0]), soles(self.gait[0.5])
        return 2 * max(abs(a[0] - b[0]) for a, b in zip(start, middle)), lift

    def feet_error(self, angles, rest, balance, drop):
        self.kinematics.pose({**self.stand, **angles}, *self.pelvis(angles, drop))
        blocks = []
        for link, (point, _) in self.feet.items():
            now, sole = self.kinematics.world(link), Gf.Vec3d(*point)
            blocks.append(tuple(now.Transform(sole) - rest[link].Transform(sole)))
            if self.flat_feet:
                blocks.append(tuple(turn_vector(now.ExtractRotation() * rest[link].ExtractRotation().GetInverse()) * TURN_M))
        centre = self.kinematics.centre_of_mass() - balance
        blocks.append((centre[0], centre[1], 0.0))
        return np.array(blocks).ravel()

    def pelvis(self, posture, drop):
        return posture.get(LEAN, 0.0), (-posture.get(BACK, 0.0), 0.0, -drop)

    def body_angles(self):
        return {**self.stand, **self.posture_angles(), **self.gait_angles()}

    def posture_angles(self):
        return between(self.crouch, self.axes["stance"].value) if self.feet else {}

    def gait_angles(self):
        return self.sampled(self.gait) if self.gait and self.moving else {}

    def sampled(self, table):
        phase = (self.travelled / self.stride_m) % 1.0
        keys = sorted(table)
        after = next((key for key in keys if key > phase), keys[0] + 1.0)
        before = keys[keys.index(after % 1.0) - 1]
        blend = (phase - before) / (after - before)
        early, late = table[before], table[after % 1.0]
        if isinstance(early, dict):
            return {name: early[name] + (late[name] - early[name]) * blend for name in early}
        return early + (late - early) * blend

    def root_offset(self):
        if self.lift and self.moving:
            return 0.0, (0.0, 0.0, self.sampled(self.lift))
        return self.pelvis(self.posture_angles(), self.axes["stance"].value) if self.feet else (0.0, (0.0, 0.0, 0.0))

    def place_root(self):
        turn = Gf.Rotation(YAW, self.yaw_deg)
        stands = turn.TransformDir(Gf.Vec3d(float(self.pivot[0]), float(self.pivot[1]), 0.0))
        self.root_xform.Set(Gf.Matrix4d().SetTransform(turn, Gf.Vec3d(*self.at) - stands))

    def pose(self):
        self.kinematics.pose({**self.body_angles(), **self.angles}, *self.root_offset())

    def hold_pose(self, angles):
        self.kinematics.pose({**self.body_angles(), **angles}, *self.root_offset())

    def reach_point(self):
        self.hold_pose(self.base_angles("reach"))
        local = self.root_xform.Get().GetInverse().Transform(self.contact(self.dominant).ExtractTranslation())
        return hypot(local[0] - self.pivot[0], local[1] - self.pivot[1]), local[2]

    def span(self, side, kind):
        """A box in the body's frame that the first joint to turn the arm never leaves, and the farthest the hand's contact
        can be from that joint: joint to joint down the arm laid out straight, every slide at its end. No pose reaches past it."""
        driven = {*self.reach_joints[side], *self.wrists[side], *self.posture_angles()}
        angles = {**self.body_angles(), **self.angles}
        to_body = self.root_xform.Get().GetInverse()
        tip = {"name": None, "parent": self.hands[side], "sliding": False, "parent_frame": self.contacts[side][kind], "child_frame": Gf.Matrix4d(1.0)}
        low = high = np.zeros(3)
        turning, length, last = bool(self.feet), 0.0, Gf.Vec3d(0.0)
        if turning:
            backs = [posture[BACK] for posture in self.crouch.values()]
            stood = to_body.Transform(self.kinematics.world(self.kinematics.root).ExtractTranslation()) + Gf.Vec3d(angles[BACK], 0.0, self.axes["stance"].value)
            low, high = np.array(stood) - (max(backs), 0.0, max(self.crouch)), np.array(stood) - (min(backs), 0.0, 0.0)
        for joint in [*self.kinematics.chain(self.hands[side]), tip]:
            anchor = joint["parent_frame"].ExtractTranslation()
            slide = self.kinematics.span(joint["name"]) if joint["sliding"] and joint["name"] in driven else None
            if turning:
                length += (anchor - last).GetLength() + (max(map(abs, slide)) if slide else 0.0)
            elif joint is tip or joint["name"] in driven:
                frame = joint["parent_frame"] * self.kinematics.world(joint["parent"]) * to_body
                ends = (np.outer(np.array(slide) - angles[joint["name"]], frame.TransformDir(AXES[joint["axis"]])) if slide
                        else np.array([frame.ExtractTranslation()]))
                low, high, turning = low + ends.min(axis=0), high + ends.max(axis=0), slide is None
            last = joint["child_frame"].ExtractTranslation()
        return low, high, length

    def beyond(self, targets):
        """Why no pose can bring the hands to these points from where the body stands, or nothing when one might."""
        to_body = self.root_xform.Get().GetInverse()
        for side, target in targets.items():
            low, high, length = self.spans[side, self.grip(side)]
            gap = np.array(to_body.Transform(target))
            gap -= np.clip(gap, low, high)
            if np.linalg.norm(gap) > length + REACHED_M:
                return short_by(gap * (1 - length / np.linalg.norm(gap)))
        return None

    def drive(self, route):
        self.route = list(route)

    def step_to(self, point):
        self.shuffle = tuple(point)

    def face(self, point):
        self.heading_deg = degrees(atan2(point[1] - self.at[1], point[0] - self.at[0]))

    def turn_by(self, angle_deg):
        self.heading_deg = self.yaw_deg + angle_deg

    def reach(self, targets, then=None, steps=()):
        here = tuple(self.at[:2])
        spot, angles, postures, failure = self.search(targets, [here, *steps])
        if failure:
            raise SkillFailed(failure)
        self.shuffle = None if spot == here else spot
        for name, value in postures.items():
            self.axes[name].target = value
        self.target = angles
        self.then = then
        self.release_aim_from_hand()

    def search(self, targets, spots):
        standing, first = self.at, None
        try:
            for spot in spots:
                self.at = [spot[0], spot[1], 0.0]
                self.place_root()
                failure = self.beyond(targets)
                if failure is None:
                    angles, postures, failure = self.solution(targets)
                if failure is None:
                    return spot, angles, postures, None
                first = first or failure
            return None, None, None, first
        finally:
            self.at = standing
            self.place_root()
            self.pose()

    def solution(self, targets):
        kept = {name: self.axes[name].value for name in self.reach_axes}
        arm = [joint for side in targets for joint in self.reach_joints[side] + self.wrists[side]]
        middle = {name: sum(self.axes[name].limits) / 2 for name in self.reach_axes}
        seeds = [({**self.angles, **self.base_angles(pose)}, postures) for pose in self.poses for postures in (kept, middle)]
        best = None
        for start, postures in seeds:
            trial, error = self.solved({**start, **postures}, arm + list(self.reach_axes),
                                       lambda trial: self.posed_error(trial, targets), REACHED_M)
            if best is None or np.linalg.norm(error) < np.linalg.norm(best[1]):
                best = (trial, error)
            if within(error, REACHED_M):
                break
        trial, error = best
        failure = None if within(error, REACHED_M) else self.shortfall(trial, targets)
        self.posed({**self.angles, **kept})
        self.pose()
        return ({joint: trial[joint] for joint in self.angles},
                {name: trial[name] for name in self.reach_axes}, failure)

    def posed(self, trial):
        for name in self.reach_axes:
            self.axes[name].value = trial[name]
        self.place_root()
        return {joint: trial[joint] for joint in self.angles}

    def posed_error(self, trial, targets):
        return self.reach_error(self.posed(trial), targets)

    def shortfall(self, trial, targets):
        self.hold_pose(self.posed(trial))
        for side, target in targets.items():
            gap = target - self.contact(side).ExtractTranslation()
            if gap.GetLength() > REACHED_M:
                return short_by(gap)
        return None

    def reach_error(self, angles, targets):
        self.hold_pose(angles)
        blocks = []
        for side, target in targets.items():
            blocks.append(tuple(self.contact(side).ExtractTranslation() - target))
            if side in self.hold:
                blocks.append(tuple(self.hold_error(side) * TURN_M))
        return np.array(blocks).ravel()

    def solved(self, start, joints, error, tolerance):
        angles, current = dict(start), error(start)
        damping, jacobian = DAMPING, None
        for _ in range(SOLVE_STEPS):
            if within(current, tolerance):
                break
            if jacobian is None:
                jacobian = np.array([(error({**angles, joint: angles[joint] + NUDGE}) - current) / NUDGE for joint in joints]).T
            step = np.linalg.lstsq(np.vstack([jacobian, damping * np.eye(len(joints))]), np.concatenate([-current, np.zeros(len(joints))]), rcond=None)[0]
            peak = np.abs(step).max()
            if peak > STEP_LIMIT:
                step *= STEP_LIMIT / peak
            trial = {**angles, **{joint: self.clamped(joint, angles[joint] + change) for joint, change in zip(joints, step)}}
            trial_error = error(trial)
            if np.linalg.norm(trial_error) < np.linalg.norm(current):
                angles, current, damping, jacobian = trial, trial_error, damping / 2, None
            else:
                damping *= 4
        return angles, current

    def clamped(self, joint, value):
        if joint in (BACK, LEAN):
            return value
        low, high = self.axes[joint].limits if joint in self.axes else self.kinematics.span(joint)
        return min(max(value, low), high)

    def grasp(self, entity, steps=()):
        hold = self.hold_for(entity)
        if hold is None:
            raise SkillFailed(f"cannot hold the {entity.label} with these hands")
        self.hold = hold
        try:
            self.reach(self.grasp_points(entity), then=lambda: self.take(entity), steps=steps)
        except SkillFailed:
            self.hold = {}
            raise

    def grasp_points(self, entity):
        frame = entity.transform.Get()
        return {side: (grasp.frame * frame).ExtractTranslation() for side, grasp in self.hold.items()}

    def grasp_failure(self, entity, hold, spots, heading_deg):
        self.hold = hold
        yaw = self.yaw_deg
        try:
            self.yaw_deg = heading_deg
            return self.search(self.grasp_points(entity), spots)[3]
        finally:
            self.yaw_deg = yaw
            self.hold = {}
            self.place_root()
            self.pose()

    def put_failure(self, point, spots, heading_deg):
        turn = heading_deg - self.yaw_deg
        yaw, held_yaw = self.yaw_deg, self.held.yaw_deg
        self.yaw_deg, self.held.yaw_deg = heading_deg, held_yaw + turn
        try:
            return self.search(self.resting(point), spots)[3]
        finally:
            self.yaw_deg, self.held.yaw_deg = yaw, held_yaw
            self.place_root()
            self.pose()

    def hold_for(self, entity):
        holds = {}
        for grasp in entity.grasps:
            holds.setdefault(grasp.kind, {})[grasp.side] = grasp
        fits = [hold for hold in holds.values() if all(side in self.hands and grasp.kind in self.contacts[side] for side, grasp in hold.items())]
        return max(fits, key=len, default=None)

    def take(self, entity):
        self.held = entity
        self.settle("carry")

    def settle(self, pose):
        gaze = self.gaze_axis()
        for name in self.reach_axes:
            self.axes[name].target = self.gaze_target if self.axes[name] is gaze else 0.0
        self.pose_arms(pose)

    def put(self, point, steps=()):
        self.reach(self.resting(point), then=lambda: self.release(point), steps=steps)

    def resting(self, point):
        upright = Gf.Rotation(ROLL, self.held.tilt_deg) * Gf.Rotation(YAW, self.held.yaw_deg)
        base = Gf.Matrix4d().SetTransform(upright, Gf.Vec3d(*point))
        return {side: (grasp.frame * base).ExtractTranslation() for side, grasp in self.hold.items()}

    def release(self, point):
        self.held.move(point)
        self.let_go()

    def let_go(self):
        self.held = None
        self.hold = {}
        self.tilt_target = None
        self.settle("rest")

    def touch_point(self, box, stand=None):
        x, y = stand if stand is not None else self.at[:2]
        low, high = box.GetMin(), box.GetMax()
        return tuple(min(max(value, low[axis]), high[axis]) for axis, value in enumerate((x, y, self.at[2] + self.natural_m)))

    def touch(self, point, steps=()):
        side = self.free_hand()
        if side is None:
            raise SkillFailed(NO_FREE_HAND)
        self.reach({side: Gf.Vec3d(*point)}, steps=steps)

    def touch_failure(self, point, spots, heading_deg):
        side = self.free_hand()
        if side is None:
            return NO_FREE_HAND
        yaw = self.yaw_deg
        try:
            self.yaw_deg = heading_deg
            return self.search({side: Gf.Vec3d(*point)}, spots)[3]
        finally:
            self.yaw_deg = yaw
            self.place_root()
            self.pose()

    def hold_out(self):
        self.pose_arms("hold_out")

    @property
    def viewing(self):
        """The camera a capture comes from: the one it aims, or, once that one rides a working hand, one that does not."""
        hands = set(self.hands.values())
        if self.aiming or self.cameras[self.aimed_camera].link not in hands:
            return self.aimed_camera
        return next(name for name, camera in self.cameras.items() if camera.link not in hands)

    def eye(self):
        """How far ahead of the body and how high the camera a look would aim sits, which sets where the body must stand
        and how far down the camera must aim to see a thing."""
        self.hold_pose(self.aiming_angles())
        try:
            point = UsdGeom.Xformable(self.camera_prims[self.aimed_camera]).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        finally:
            self.pose()
        heading = radians(self.yaw_deg)
        return (point[0] - self.at[0]) * cos(heading) + (point[1] - self.at[1]) * sin(heading), point[2]

    def aiming_angles(self):
        """The joints a look aims the camera from."""
        return self.angles

    def aim_deg(self):
        return camera_down_deg(self.camera_prims[self.aimed_camera])

    def aimed_eye(self):
        """Where the aimed camera will be once the body reaches the pose it is heading for."""
        now = {name: axis.value for name, axis in self.axes.items()}
        for axis in self.axes.values():
            axis.value = axis.target
        try:
            self.hold_pose(self.target)
            return UsdGeom.Xformable(self.camera_prims[self.aimed_camera]).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        finally:
            for name, value in now.items():
                self.axes[name].value = value
            self.pose()

    def look(self, down_deg):
        axis = self.gaze_axis()
        if axis is None:
            return self.mount_down_deg
        low, high = (self.mount_down_deg + degrees(limit) for limit in axis.limits)
        reached = min(max(down_deg, low), high)
        axis.target = self.gaze_target = radians(reached - self.mount_down_deg)
        self.target = self.upright(self.target)
        self.aiming = True
        return reached

    def gaze_axis(self):
        return None

    def extend_axis(self):
        return None

    def lean_forward(self):
        axis = self.extend_axis()
        if axis is None:
            return
        low, high = axis.value, axis.limits[1]
        for _ in range(LEAN_STEPS):
            axis.target = high
            try:
                self.upright(self.target)
                break
            except SkillFailed:
                high = (low + high) / 2
        else:
            axis.target = low
        self.target = self.upright(self.target)

    def stop_leaning(self):
        self.lean_to(lambda axis: axis.value)

    def stand_upright(self):
        self.lean_to(lambda axis: 0.0)

    def lean_to(self, target):
        axis = self.extend_axis()
        if axis is not None:
            axis.target = target(axis)
            self.target = self.upright(self.target)

    def rest(self):
        self.settle("carry" if self.held else "rest")

    def free_hand(self):
        return next((side for side in self.hands if side not in self.hold), None)

    def pour(self, top, steps=()):
        across = self.root_xform.Get().TransformDir(ACROSS)
        self.tilt_target = Gf.Rotation(across, POUR_TIP_DEG).TransformDir(UP)
        try:
            self.reach(self.resting(top), steps=steps)
        except SkillFailed:
            self.tilt_target = None
            raise

    def stop_pouring(self):
        self.tilt_target = None
        self.settle("carry")

    def pose_arms(self, name, then=None):
        self.target = self.arm_angles(name)
        self.then = then
        self.release_aim_from_hand()

    def release_aim_from_hand(self):
        """Reaching carries a camera on the hand away from whatever it was aimed at."""
        self.aiming = self.aiming and self.cameras[self.aimed_camera].link not in self.hands.values()

    def carry(self):
        side, grasp = next(iter(self.hold.items()))
        self.held.place(grasp.frame.GetInverse() * self.contact(side))

    def grip(self, side):
        return self.hold[side].kind if side in self.hold else "power"

    def contact(self, side):
        return self.contacts[side][self.grip(side)] * self.kinematics.world(self.hands[side])

    def base_angles(self, pose):
        working = set(self.hold) or {self.dominant}
        angles = {}
        for side in self.hands:
            angles.update(self.poses[pose if side in working else "rest"][side])
        return angles

    def arm_angles(self, pose):
        return self.upright(self.base_angles(pose))

    def upright(self, angles):
        now = {name: axis.value for name, axis in self.axes.items()}
        for axis in self.axes.values():
            axis.value = axis.target
        try:
            for side in self.hold:
                seeds = ({name: self.angles[name] for name in self.wrists[side]}, {}, {name: 0.0 for name in self.wrists[side]})
                for seed in seeds:
                    found, error = self.solved({**angles, **seed}, self.wrists[side], lambda trial: self.upright_error(trial, side), REACHED_M)
                    if within(error, REACHED_M):
                        break
                angles = found
            return angles
        finally:
            for name, value in now.items():
                self.axes[name].value = value
            self.pose()

    def upright_error(self, angles, side):
        self.hold_pose(angles)
        return np.array(tuple(self.hold_error(side) * TURN_M))

    def hold_error(self, side):
        return turn_vector(Gf.Rotation(self.held_rotation(side).TransformDir(UP), UP if self.tilt_target is None else self.tilt_target))

    def held_rotation(self, side):
        return self.hold[side].frame.ExtractRotation().GetInverse() * self.contact(side).ExtractRotation()

    def heading_error(self):
        return (self.heading_deg - self.yaw_deg + 180.0) % 360.0 - 180.0

    def follow_route(self, dt):
        if not self.route:
            return
        self.face(self.route[0])
        if abs(self.heading_error()) <= self.turn_deg_s * dt and self.advance_to(self.route[0], dt):
            self.route.pop(0)

    def advance_to(self, point, dt):
        x, y = point
        distance = hypot(x - self.at[0], y - self.at[1])
        step = self.speed_m_s * dt
        if distance <= step:
            self.travelled += distance
            self.at = [x, y, 0.0]
            return True
        self.travelled += step
        self.at = [self.at[0] + (x - self.at[0]) * step / distance, self.at[1] + (y - self.at[1]) * step / distance, 0.0]
        return False

    def turn(self, dt):
        error = self.heading_error()
        step = self.turn_deg_s * dt
        self.yaw_deg = self.heading_deg if abs(error) <= step else self.yaw_deg + copysign(step, error)

    def move_arm(self, dt):
        step = self.arm_rad_s * dt
        self.angles = {
            name: goal if abs(goal - self.angles[name]) <= step else self.angles[name] + copysign(step, goal - self.angles[name])
            for name, goal in self.target.items()
        }

    def sweep(self):
        fov_deg = self.cameras[self.viewing].fov_deg
        return 1 if fov_deg >= 360.0 else ceil(360.0 / max(fov_deg - SWEEP_OVERLAP_DEG, 1.0))

    def capture(self, image_id, people, name):
        if name not in self.lenses:
            self.lenses[name] = Lens(self.camera_prims[name].GetPrim(), self.cameras[name].resolution)
        return self.lenses[name].grab(image_id, people)

    def open_feeds(self, kind, resolution=None):
        return [Feed(kind, f"{self.id}_{name}", self.camera_prims[name].GetPrim(), resolution or camera.resolution) for name, camera in self.cameras.items()]

    def close(self):
        for lens in self.lenses.values():
            lens.close()
