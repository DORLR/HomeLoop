import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdSkel

from homeloop.sim.entities.people.pose import Pose
from homeloop.sim.entities.people.rig import ARMS, Rig


class Clip:
    def __init__(self, prim, joints, timecodes_per_s):
        self.prim = prim
        clip = UsdSkel.Animation(prim)
        if not clip:
            raise ValueError(f"missing animation clip: {prim.GetPath()}")
        order = list(clip.GetJointsAttr().Get())
        if set(order) != set(joints):
            raise ValueError(f"clip {prim.GetPath()} must animate the character's skeleton joints")
        self.order = [order.index(joint) for joint in joints]
        self.attributes = (clip.GetTranslationsAttr(), clip.GetRotationsAttr(), clip.GetScalesAttr())
        samples = sorted({time for attribute in self.attributes for time in attribute.GetTimeSamples()})
        self.start = samples[0] if samples else 0.0
        self.end = samples[-1] if samples else 0.0
        self.timecodes_per_s = timecodes_per_s
        self.duration = (self.end - self.start) / timecodes_per_s

    def sample(self, seconds, hold):
        elapsed = min(seconds, self.duration) if hold else seconds % self.duration if self.duration else 0.0
        time = Usd.TimeCode(self.start + elapsed * self.timecodes_per_s)
        values = [attribute.Get(time) for attribute in self.attributes]
        return Pose(*([component[index] for index in self.order] for component in values))


class Animation:
    def __init__(self, person, joint_names=None):
        stage = person.GetStage()
        self.timecodes_per_s = stage.GetTimeCodesPerSecond()
        self._clips_prim = person.GetChild("clips")
        self._clips = {}
        skeletons = [UsdSkel.Skeleton(prim) for prim in Usd.PrimRange(person) if prim.IsA(UsdSkel.Skeleton)]
        if len(skeletons) != 1:
            raise ValueError(f"character {person.GetPath()} needs one skeleton; found {len(skeletons)}")
        self.skeleton = skeletons[0]
        self._joints = list(self.skeleton.GetJointsAttr().Get())
        self.rig = Rig(self._joints, joint_names)
        pose = UsdSkel.Animation.Define(stage, person.GetPath().AppendChild("pose"))
        pose.CreateJointsAttr(self._joints)
        self.attributes = (pose.CreateTranslationsAttr(), pose.CreateRotationsAttr(), pose.CreateScalesAttr())
        UsdSkel.BindingAPI.Apply(self.skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets([pose.GetPath()])

    def require(self, names):
        for name in names:
            self._clip(name)
        if "walk" in names:
            for key in ("strideM", "strideS"):
                value = self.metadata("walk", key)
                if not 0 < value < float("inf"):
                    raise ValueError(f"walk {key} must be finite and positive")

    def _clip(self, name):
        if name not in self._clips:
            prim = self._clips_prim.GetChild(name)
            if not prim:
                raise ValueError(f"character {self._clips_prim.GetParent().GetPath()} has no clip {name!r}")
            self._clips[name] = Clip(prim, self._joints, self.timecodes_per_s)
        return self._clips[name]

    def sample(self, name, seconds=0.0, hold=False, arms=None):
        pose = self._clip(name).sample(seconds, hold)
        return self.rig.overlay(pose, self.sample(arms), ARMS) if arms else pose

    def duration(self, name):
        return self._clip(name).duration

    def current(self):
        values = [attribute.Get() for attribute in self.attributes]
        return None if values[0] is None else Pose(*(list(value) for value in values))

    def show(self, pose):
        for attribute, values in zip(self.attributes, (pose.translations, pose.rotations, pose.scales)):
            attribute.Set(values)

    def metadata(self, clip, key):
        value = self._clip(clip).prim.GetCustomDataByKey(key)
        if value is None:
            raise ValueError(f"clip {clip!r} is missing metadata {key!r}")
        return value

    def joint_local_point(self, clip, joint, point):
        return self.rig.joint_transform(self.sample(clip), joint).GetInverse().Transform(Gf.Vec3d(point))

    def joint_world_point(self, joint, offset):
        transform = self.rig.joint_transform(self.current(), joint)
        to_world = self.skeleton.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return to_world.Transform(transform.Transform(offset))

    def joints(self):
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root.Find(self.skeleton.GetPrim()), Usd.PrimDefaultPredicate)
        query = cache.GetSkelQuery(self.skeleton)
        time = Usd.TimeCode.Default()
        to_world = self.skeleton.ComputeLocalToWorldTransform(time)
        return {name: (joint * to_world).ExtractTranslation() for name, joint in zip(self.rig.names, query.ComputeJointSkelTransforms(time))}

    def surface(self):
        """The visible skin and clothes as they are posed now, in world space."""
        root = UsdSkel.Root.Find(self.skeleton.GetPrim())
        cache = UsdSkel.Cache()
        cache.Populate(root, Usd.PrimDefaultPredicate)
        time = Usd.TimeCode.Default()
        transforms = cache.GetSkelQuery(self.skeleton).ComputeSkinningTransforms(time)
        to_world = np.array(self.skeleton.ComputeLocalToWorldTransform(time))
        points = []
        for binding in cache.ComputeSkelBindings(root, Usd.PrimDefaultPredicate):
            for target in binding.GetSkinningTargets():
                if UsdGeom.Imageable(target.GetPrim()).ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                skinned = UsdGeom.Mesh(target.GetPrim()).GetPointsAttr().Get()
                target.ComputeSkinnedPoints(transforms, skinned, time)
                points.append(np.asarray(skinned, dtype=float))
        body = np.vstack(points)
        return body @ to_world[:3, :3] + to_world[3, :3]
