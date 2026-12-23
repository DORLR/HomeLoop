from math import copysign, hypot, isfinite

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from homeloop.sim.entities.base import Entity
from homeloop.sim.stage import bbox_cache, label, oriented, world_corners

AXES = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}
SWING_DEG_S = 90.0
SLIDE_M_S = 0.3
AJAR_DEG = 8.0
AJAR_M = 0.02
SWEEP_STEPS = 8


class Articulated(Entity):
    def __init__(self, open=False, **fields):
        super().__init__(**fields)
        self.joints = []
        self.open = open

    @property
    def open(self):
        return any(joint.open for joint in self.joints) if self.joints else bool(self.opened)

    @open.setter
    def open(self, parts):
        """True or False for a thing with one moving part, else the names of the parts that stand open."""
        self.opened = parts
        names = [joint.name for joint in self.joints]
        ambiguous = parts is True and len(names) > 1
        unknown = isinstance(parts, list) and not set(parts) <= set(names)
        if self.joints and (ambiguous or unknown):
            raise ValueError(f"{self.id} opens by its parts {names}, so name the open ones from them, not {parts!r}")
        for joint in self.joints:
            joint.open = parts is True or (isinstance(parts, list) and joint.name in parts)

    def articulate(self, direction=1.0):
        self.joints = joints(self.prim, direction)
        self.open = self.opened
        for joint in self.joints:
            joint.move(joint.target(joint.open))

    def part(self, name):
        return next((joint for joint in self.joints if joint.name == name), None)

    @property
    def idle(self):
        return all(joint.position == joint.target(joint.open) for joint in self.joints)

    @property
    def ajar(self):
        return any(abs(joint.position) > joint.ajar_at for joint in self.joints)

    def sweep(self, open):
        """Everywhere the moving parts pass through on their way, which is what a body has to stand clear of."""
        return [solid for joint in self.joints for solid in joint.sweep(open)]

    def handle(self, point):
        """The handle nearest a body standing at a point, which is what a hand takes to work a part that moves."""
        return nearest([handle for joint in self.joints for handle in joint.handles()], point)

    def body(self):
        parts = [prim for joint in self.joints for prim in joint.prims]
        cache = bbox_cache()
        box = Gf.Range3d()
        for shape in shapes(self.prim, parts):
            box.UnionWith(cache.ComputeRelativeBound(shape, self.prim).ComputeAlignedRange())
        if box.IsEmpty():
            raise ValueError(f"{self.prim.GetPath()} has no geometry")
        placed = UsdGeom.Xformable(self.prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return oriented(world_corners(Gf.BBox3d(box, placed)), placed)

    def step(self, home, dt):
        for joint in self.joints:
            error = joint.target(joint.open) - joint.position
            if error:
                riders, start = home.riding(self, joint), joint.origin()
                joint.move(joint.position + copysign(min(abs(error), joint.speed * dt), error))
                for rider in riders:
                    rider.move(Gf.Vec3d(*rider.at) + joint.origin() - start)


class Joint:
    def __init__(self, name, prim, parts, direction):
        revolute = prim.IsA(UsdPhysics.RevoluteJoint)
        joint = UsdPhysics.RevoluteJoint(prim) if revolute else UsdPhysics.PrismaticJoint(prim)
        self.name = name
        self.open = False
        self.open_at = direction * max(joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get(), key=abs)
        self.speed, self.ajar_at = (SWING_DEG_S, AJAR_DEG) if revolute else (SLIDE_M_S, AJAR_M)
        axis = AXES[joint.GetAxisAttr().Get()]
        self.motion = (lambda value: Gf.Matrix4d().SetRotate(Gf.Rotation(axis, value))) if revolute else (lambda value: Gf.Matrix4d().SetTranslate(axis * value))
        if len({part.GetPrim().GetParent() for part in parts}) > 1:
            raise ValueError(f"{prim.GetPath()}: parts fixed to a moving part must share its parent")
        frame = Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Quatd(joint.GetLocalRot1Attr().Get())), Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
        self.pivot = frame * parts[0].GetLocalTransformation()
        self.prims = [part.GetPrim() for part in parts]
        self.parts = [(part.GetLocalTransformation(), part.MakeMatrixXform()) for part in parts]
        self.move(0.0)

    def target(self, open):
        return self.open_at if open else 0.0

    def handles(self):
        cache = bbox_cache()
        return [cache.ComputeWorldBound(child).ComputeAlignedRange().GetMidpoint() for part in self.prims for child in part.GetChildren()
                if child.GetName().startswith(("handle", "knob", "pull"))]

    def handle(self, point):
        return nearest(self.handles(), point)

    def bounds(self):
        box = Gf.Range3d()
        for prim in self.prims:
            box.UnionWith(bbox_cache().ComputeWorldBound(prim).ComputeAlignedRange())
        return box

    def origin(self):
        return UsdGeom.Xformable(self.prims[0]).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()

    def sweep(self, open):
        return [box for step in range(SWEEP_STEPS + 1) for box in self.boxes(self.target(open) * step / SWEEP_STEPS)]

    def poses(self, position):
        motion = self.pivot.GetInverse() * self.motion(position) * self.pivot
        return [pose * motion for pose, _ in self.parts]

    def move(self, position):
        self.position = position
        for (_, transform), pose in zip(self.parts, self.poses(position)):
            transform.Set(pose)

    def boxes(self, position):
        """A box per shape of the moving parts, so a knob at hand height is not a slab down to the floor."""
        cache = bbox_cache()
        parent = UsdGeom.Xformable(self.prims[0].GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        frame = self.poses(position)[0] * parent
        return [oriented(world_corners(Gf.BBox3d(bound.GetRange(), bound.GetMatrix() * pose * parent)), frame)
                for prim, pose in zip(self.prims, self.poses(position)) for shape in shapes(prim)
                for bound in [cache.ComputeRelativeBound(shape, prim)] if not bound.GetRange().IsEmpty()]


def joints(prim, direction=1.0):
    found = [each for each in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if each.IsA(UsdPhysics.Joint)]
    fixed = {}
    for each in found:
        joint = UsdPhysics.Joint(each)
        if each.IsA(UsdPhysics.FixedJoint) and joint.GetBody0Rel().GetTargets():
            fixed.setdefault(joint.GetBody0Rel().GetTargets()[0], []).append(joint.GetBody1Rel().GetTargets()[0])
    stage = prim.GetStage()
    moving = [(each, UsdPhysics.Joint(each).GetBody1Rel().GetTargets()[0]) for each in found
              if (each.IsA(UsdPhysics.RevoluteJoint) or each.IsA(UsdPhysics.PrismaticJoint)) and bounded(each)]
    parts = [Joint(body.name, each, [UsdGeom.Xformable(stage.GetPrimAtPath(path)) for path in attached(body, fixed)], direction)
             for each, body in moving if label(stage.GetPrimAtPath(body))]
    names = [part.name for part in parts]
    if len(set(names)) < len(names):
        raise ValueError(f"{prim.GetPath()} has parts that share a name: {sorted(names)}")
    return parts


def nearest(places, point):
    return min(places, key=lambda place: hypot(place[0] - point[0], place[1] - point[1]), default=None)


def bounded(prim):
    """Whether a joint stops somewhere. A castor or a clock hand turns forever and is nothing to open."""
    joint = UsdPhysics.RevoluteJoint(prim) if prim.IsA(UsdPhysics.RevoluteJoint) else UsdPhysics.PrismaticJoint(prim)
    return all(isfinite(attr.Get() or 0.0) for attr in (joint.GetLowerLimitAttr(), joint.GetUpperLimitAttr()))


def shapes(prim, skip=()):
    prims = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
    for each in prims:
        if each in skip or each.IsA(UsdGeom.Boundable):
            prims.PruneChildren()
            if each not in skip:
                yield each


def attached(path, fixed):
    return [path] + [each for child in fixed.get(path, []) for each in attached(child, fixed)]
