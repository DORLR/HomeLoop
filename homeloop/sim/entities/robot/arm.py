from math import degrees, isfinite, radians

from pxr import Gf, Usd, UsdGeom, UsdPhysics

AXES = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}


class Kinematics:
    def __init__(self, body):
        self.links = {prim.GetName(): prim for prim in body.GetChildren() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
        joints = [joint_of(prim) for prim in Usd.PrimRange(body) if prim.IsA(UsdPhysics.Joint)]
        children = {joint["child"] for joint in joints}
        self.root = next(name for name in self.links if name not in children)
        self.joints = parent_first(joints, self.root)
        self.root_pose = UsdGeom.Xformable(self.links[self.root]).GetLocalTransformation()
        self.transforms = {name: UsdGeom.Xformable(prim).MakeMatrixXform() for name, prim in self.links.items()}
        self.masses = {name: mass_of(prim) for name, prim in self.links.items() if prim.HasAPI(UsdPhysics.MassAPI)}

    def pose(self, angles, lean=0.0, shift=(0.0, 0.0, 0.0)):
        tilted = Gf.Matrix4d().SetRotate(Gf.Rotation(AXES["Y"], degrees(lean))) * self.root_pose
        poses = {self.root: tilted * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*shift))}
        for joint in self.joints:
            motion = Gf.Matrix4d(1.0)
            if joint["name"] in angles and joint["sliding"]:
                motion.SetTranslate(AXES[joint["axis"]] * angles[joint["name"]])
            elif joint["name"] in angles:
                motion.SetRotate(Gf.Rotation(AXES[joint["axis"]], degrees(angles[joint["name"]])))
            poses[joint["child"]] = joint["child_frame"].GetInverse() * motion * joint["parent_frame"] * poses[joint["parent"]]
        for name, pose in poses.items():
            self.transforms[name].Set(pose)

    def world(self, link):
        return UsdGeom.Xformable(self.links[link]).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    def centre_of_mass(self):
        total = sum(mass for mass, _ in self.masses.values())
        weighted = sum((self.world(name).Transform(centre) * mass for name, (mass, centre) in self.masses.items()), Gf.Vec3d(0.0))
        return weighted / total

    def chain(self, link):
        """The joints from the root out to a link."""
        above = {joint["child"]: joint for joint in self.joints}
        joints = []
        while link != self.root:
            joints.append(above[link])
            link = above[link]["parent"]
        return joints[::-1]

    def limits(self, joint):
        return next(entry["limits"] for entry in self.joints if entry["name"] == joint)

    def span(self, joint):
        low, high = self.limits(joint)
        sliding = next(entry["sliding"] for entry in self.joints if entry["name"] == joint)
        return (low, high) if sliding else (radians(low), radians(high))


def parent_first(joints, root):
    placed, ordered, pending = {root}, [], list(joints)
    while pending:
        ready = [joint for joint in pending if joint["parent"] in placed]
        if not ready:
            raise ValueError(f"joints {[joint['name'] for joint in pending]} do not hang from {root}")
        ordered += ready
        placed |= {joint["child"] for joint in ready}
        pending = [joint for joint in pending if joint not in ready]
    return ordered


def joint_of(prim):
    joint = UsdPhysics.Joint(prim)
    sliding = prim.IsA(UsdPhysics.PrismaticJoint)
    moving = UsdPhysics.PrismaticJoint(prim) if sliding else UsdPhysics.RevoluteJoint(prim)
    return {
        "name": prim.GetName(),
        "parent": joint.GetBody0Rel().GetTargets()[0].name,
        "child": joint.GetBody1Rel().GetTargets()[0].name,
        "sliding": sliding,
        "axis": moving.GetAxisAttr().Get(),
        "limits": (moving.GetLowerLimitAttr().Get(), moving.GetUpperLimitAttr().Get()),
        "parent_frame": transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
        "child_frame": transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()),
    }


def transform(position, rotation):
    return Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Quatd(rotation)), Gf.Vec3d(position))


def mass_of(prim):
    mass = UsdPhysics.MassAPI(prim)
    centre = mass.GetCenterOfMassAttr().Get()
    return mass.GetMassAttr().Get() or 0.0, Gf.Vec3d(0.0) if centre is None or not all(map(isfinite, centre)) else Gf.Vec3d(centre)
