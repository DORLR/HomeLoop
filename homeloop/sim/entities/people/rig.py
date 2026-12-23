from functools import partial
from math import sqrt

from pxr import Gf

from homeloop.sim.entities.people.pose import Pose

ARMS = ("L_Clavicle", "R_Clavicle")
LEGS = (("L_Thigh", "L_Calf", "L_Foot"), ("R_Thigh", "R_Calf", "R_Foot"))


class Rig:
    def __init__(self, joints, joint_names=None):
        indices = {path: index for index, path in enumerate(joints)}
        self.names = [path.rsplit("/", 1)[-1] for path in joints]
        self.parents = [indices[path.rsplit("/", 1)[0]] if "/" in path else None for path in joints]
        self._indices = dict(indices)
        for index, name in enumerate(self.names):
            if self.names.count(name) == 1:
                self._indices[name] = index
        for name, target in (joint_names or {}).items():
            index = self.index(target)
            self._indices[name] = index
            self.names[index] = name

    def index(self, name):
        try:
            return self._indices[name]
        except KeyError:
            raise ValueError(f"rig has no unambiguous joint {name!r}; use its full path or configure joint_names") from None

    @property
    def legs(self):
        return [[self.index(name) for name in leg] for leg in LEGS]

    def joint_transform(self, pose, name):
        return self.transform(pose.translations, [rotation_of(quat) for quat in pose.rotations], pose.scales, self.index(name))

    def hip(self, pose):
        return self.joint_transform(pose, "Hip").ExtractTranslation()

    def overlay(self, base, top, roots):
        rotations = [top.rotations[joint] if self.under(joint, roots) else rotation for joint, rotation in enumerate(base.rotations)]
        return Pose(base.translations, rotations, base.scales)

    def under(self, joint, roots):
        roots = {self.index(name) for name in roots}
        while joint is not None and joint not in roots:
            joint = self.parents[joint]
        return joint is not None

    def ankles(self, pose):
        rotations = [rotation_of(quat) for quat in pose.rotations]
        return [self.transform(pose.translations, rotations, pose.scales, foot).ExtractTranslation() for _, _, foot in self.legs]

    def fit_legs(self, pose, ankles):
        translations, rotations = pose.translations, [rotation_of(quat) for quat in pose.rotations]
        space = partial(self.transform, translations, rotations, pose.scales)
        for (thigh, calf, foot), ankle in zip(self.legs, ankles):
            hip, knee = space(thigh).ExtractTranslation(), space(calf).ExtractTranslation()
            flat = space(foot).ExtractRotation()
            upper, lower = (knee - hip).GetLength(), (space(foot).ExtractTranslation() - knee).GetLength()
            distance = min((ankle - hip).GetLength(), upper + lower)
            along = (ankle - hip).GetNormalized()
            forward = Gf.Cross(space(calf).TransformDir(Gf.Vec3d.XAxis()), along).GetNormalized()
            cosine = (upper**2 + distance**2 - lower**2) / (2 * upper * distance)
            bent = hip + (along * cosine + forward * sqrt(max(0.0, 1 - cosine**2))) * upper
            self.turn(rotations, space, thigh, Gf.Rotation(knee - hip, bent - hip))
            self.turn(rotations, space, calf, Gf.Rotation(space(foot).ExtractTranslation() - bent, hip + along * distance - bent))
            rotations[foot] = flat * space(calf).ExtractRotation().GetInverse()
        return Pose(translations, [quat_of(rotation) for rotation in rotations], pose.scales)

    def turn(self, rotations, space, joint, rotation):
        parent_index = self.parents[joint]
        parent = space(parent_index).ExtractRotation() if parent_index is not None else Gf.Rotation(Gf.Vec3d.XAxis(), 0.0)
        rotations[joint] = space(joint).ExtractRotation() * rotation * parent.GetInverse()

    def transform(self, translations, rotations, scales, joint):
        """A joint's transform in the skeleton's space, composed down its own chain of parents."""
        local = Gf.Matrix4d().SetScale(Gf.Vec3d(scales[joint])) * Gf.Matrix4d().SetTransform(rotations[joint], Gf.Vec3d(translations[joint]))
        parent = self.parents[joint]
        return local * self.transform(translations, rotations, scales, parent) if parent is not None else local


def rotation_of(quat):
    return Gf.Rotation(Gf.Quatd(quat.GetReal(), Gf.Vec3d(quat.GetImaginary())))


def quat_of(rotation):
    quat = rotation.GetQuat()
    return Gf.Quatf(quat.GetReal(), Gf.Vec3f(quat.GetImaginary()))
