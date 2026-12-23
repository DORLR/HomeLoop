import os
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import pairwise
from math import atan2, degrees
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

import clean_insignia
from download_assets import DOWNLOAD_WORKERS, FETCHED, SOURCE, retrieve
from homeloop.sim.entities.people.animation import Animation
from homeloop.sim.entities.people.pose import Pose, blend
from homeloop.sim.entities.people.rig import ARMS, quat_of, rotation_of

PEOPLE = Path(__file__).resolve().parents[1] / "assets" / "people"
CHARACTERS = "Assets/Isaac/5.1/Isaac/People/Characters"
BODY = PEOPLE / "body.usda"
COVERED_M = 0.05
FRAMES_PER_S = 24
AUTHORED_FRAMES_PER_S = 60
WALK_CLIP = "stand_walk_1_skelanim"
WALK_FROM_FRAME = 130
WALK_SEARCH_FRAMES = 160
PEAK_SPAN = 20
LOOP_BLEND_FRAMES = 8
PLANTED_GAP_M = 0.02
RIG_FORWARD_DEG = -90.0
AXES = {"x": Gf.Vec3d.XAxis(), "y": Gf.Vec3d.YAxis(), "z": Gf.Vec3d.ZAxis()}
PRONE = [
    ("Hip", "x", 90), ("NeckTwist01", "y", 35), ("Head", "y", 35), ("L_Thigh", "x", -7), ("R_Thigh", "x", -7), ("L_Foot", "x", 60), ("R_Foot", "x", 60),
    ("L_Thigh", "z", -4), ("R_Thigh", "z", 4), ("L_Upperarm", "z", -25), ("R_Upperarm", "z", 25), ("L_Upperarm", "x", -8), ("R_Upperarm", "x", -8),
    ("NeckTwist01", "x", 30),
]
# limbs bent while upright, where the axes read plainly, then the whole body laid on its back and rolled onto its side
SIDE_LYING = [
    ("L_Thigh", "x", -55), ("R_Thigh", "x", -40), ("L_Calf", "x", 75), ("R_Calf", "x", 60), ("L_Foot", "x", 20), ("R_Foot", "x", 20),
    ("Spine01", "x", 15), ("Spine02", "x", 8), ("NeckTwist01", "x", 10),
    ("L_Upperarm", "x", -60), ("R_Upperarm", "x", -45), ("L_Forearm", "x", -70), ("R_Forearm", "x", -50),
    ("L_Thigh", "z", 10), ("R_Thigh", "z", 27), ("R_Calf", "y", -13), ("R_Upperarm", "z", 48),
    ("Hip", "x", -90), ("Hip", "y", 90),
]
KNEEL = [("L_Calf", "x", 90), ("R_Calf", "x", 90), ("L_Foot", "x", 30), ("R_Foot", "x", 30)]
CARRY_BOX_CENTER = Gf.Vec3d(0.0017065894602531525, -0.3129129629203048, 1.1314458733999027)
CARRY = [
    ("L_Upperarm", (0.94349, 0.33012, 0.02929), 334.3386), ("L_Forearm", (-0.84142, 0.35629, -0.40628), 42.1379),
    ("L_ForearmTwist02", (0.21648, 0.91113, 0.35067), 13.4168), ("L_Hand", (0.80936, 0.56142, 0.17247), 40.6469),
    ("L_Pinky1", (0.12141, -0.98393, 0.13091), 26.6352), ("L_Pinky2", (-0.38406, -0.88546, 0.26166), 26.2727),
    ("L_Pinky3", (-0.20319, -0.78938, 0.5793), 68.4686), ("L_Ring1", (0.37498, -0.92581, -0.04763), 12.2058),
    ("L_Ring2", (-0.09022, 0.84601, -0.52548), 71.5891), ("L_Ring3", (-0.03872, -0.82646, 0.56167), 163.6306),
    ("L_Mid1", (0.5471, -0.25435, -0.79749), 7.1106), ("L_Mid2", (-0.12856, -0.90843, 0.39779), 46.0279),
    ("L_Mid3", (-0.13688, -0.81166, 0.56786), 20.9701), ("L_Index1", (0.57046, 0.67201, -0.4722), 10.505),
    ("L_Index2", (-0.19327, -0.43988, -0.87701), 9.7301), ("L_Index3", (-0.1239, -0.8317, 0.54123), 68.4723),
    ("L_Thumb1", (-0.93279, 0.33023, 0.1444), 21.8541), ("L_Thumb2", (-0.89977, 0.35289, 0.25668), 10.9993),
    ("R_Upperarm", (-0.85528, 0.51814, -0.0057), 11.8927), ("R_Forearm", (-0.91588, -0.33474, 0.22161), 59.0522),
    ("R_ForearmTwist02", (0.24855, -0.90632, -0.34178), 16.3475), ("R_Hand", (0.67629, -0.60094, -0.42603), 40.2201),
    ("R_Ring1", (0.52763, 0.74156, 0.41436), 22.8012), ("R_Ring2", (-0.15304, 0.93129, -0.33058), 31.5575),
    ("R_Ring3", (-0.12504, 0.82347, -0.55341), 63.0131), ("R_Mid1", (0.50856, 0.15353, 0.84722), 7.0545),
    ("R_Mid2", (-0.34531, 0.87485, 0.3397), 10.2022), ("R_Mid3", (-0.13536, 0.8086, -0.57257), 63.0158),
    ("R_Thumb1", (-0.2484, -0.94404, -0.21699), 36.6318), ("R_Index1", (-0.15675, -0.94932, 0.27245), 17.5044),
    ("R_Index2", (-0.09398, 0.94431, -0.31534), 37.4657), ("R_Index3", (-0.12424, 0.82801, -0.54677), 63.0149),
    ("R_Pinky1", (0.39338, 0.81405, 0.42728), 37.2319), ("R_Pinky2", (-0.44506, 0.8732, -0.1986), 21.2101),
    ("R_Pinky3", (0.20222, -0.78597, 0.58426), 296.9846),
]
FALLING = {
    "standing": ("stand_idle_loop_skelanim", 0.0, [], None),
    "crumpled": (
        "stand_idle_loop_skelanim", 0.0,
        [
            ("L_Thigh", "x", -45), ("R_Thigh", "x", -40), ("L_Calf", "x", 85), ("R_Calf", "x", 80), ("L_Foot", "x", -40), ("R_Foot", "x", -40),
            ("Spine01", "x", 25), ("Spine02", "x", 10), ("NeckTwist01", "x", 15), ("L_Upperarm", "x", -40), ("R_Upperarm", "x", -35),
        ],
        (0.0, 0.0),
    ),
    "kneeling": (
        "stand_idle_loop_skelanim", 0.0,
        [*KNEEL, ("Spine01", "x", 15), ("Spine02", "x", 8), ("NeckTwist01", "x", 20), ("L_Upperarm", "x", -10), ("R_Upperarm", "x", -10)],
        (0.0, -0.33),
    ),
    "prone": ("stand_idle_loop_skelanim", 0.0, PRONE, (0.0, -0.69)),
}
CLEANED_TEXTURES = (
    ("female_adult_police_02", "textures/female_adult_police_02_BaseColor.png", "female_adult_police_02_BaseColor.png"),
    ("female_adult_police_03_new", "textures/famale_adult_police_03_BaseColor.png", "female_adult_police_03_BaseColor.png"),
)


def pack_aliases(character):
    return {name: (f"../clips/{character}.usd", f"/RetargetedAnims/{clip}")
            for name, clip in (("idle", "stand_idle_loop_skelanim"), ("look_around", "LookAround_skelanim"))}


def housemate(character, dress=False):
    """Turns are joint angles, so one recipe suits every character on this rig."""
    return {
        "character": character,
        "sources": (f"clips/{character}.usd",),
        "target": f"poses/{character}.usda",
        "dress": dress,
        "aliases": pack_aliases(character),
        "poses": {
            "sitting": ("Sit_skelanim", 2.5, [("Spine01", "x", -10), ("Spine02", "x", -4), ("NeckTwist01", "x", 6), ("Head", "x", -4)], None),
            "working": ("type_keyboard_skelanim", 0.0, [("L_Upperarm", "x", -6), ("R_Upperarm", "x", -6), ("L_Hand", "x", 30), ("R_Hand", "x", 30)], None),
            "cooking": ("stand_idle_loop_skelanim", 0.0, [("L_Upperarm", "x", -25), ("R_Upperarm", "x", -20), ("L_Forearm", "x", -65), ("R_Forearm", "x", -55)], None),
            "lying_on_side": ("stand_idle_loop_skelanim", 0.0, SIDE_LYING, (0.0, 0.0)),
        },
        "pose_data": {},
        "keyframes": FALLING,
        "clips": {"collapse": ["standing", ("crumpled", 0.35, "buckle"), ("kneeling", 0.25, "drop"), ("prone", 0.5, "drop")]},
    }


VISITOR = {
    "character": "male_adult_construction_03",
    "sources": ("clips/male_adult_construction_03.usd",),
    "target": "poses/male_adult_construction_03.usda",
    "dress": False,
    "aliases": pack_aliases("male_adult_construction_03"),
    "poses": {
        "carry": ("stand_idle_loop_skelanim", 0.0, CARRY, None),
        "press": ("stand_idle_loop_skelanim", 0.0, [*CARRY, ("R_Upperarm", "x", -35), ("R_Upperarm", "z", -10), ("R_Forearm", "x", 60)], None),
        "offer": ("stand_idle_loop_skelanim", 0.0, [("R_Upperarm", "x", -45)], None),
        "set_down": (
            "stand_idle_loop_skelanim", 0.0,
            [
                *CARRY,
                ("L_Thigh", "x", -75), ("R_Thigh", "x", -75), ("L_Calf", "x", 150), ("R_Calf", "x", 150),
                ("L_Foot", "x", -75), ("R_Foot", "x", -75), ("Spine01", "x", 45), ("Spine02", "x", 15),
                ("L_Upperarm", "x", -45), ("R_Upperarm", "x", -45), ("L_Forearm", "x", 45), ("R_Forearm", "x", 45),
            ],
            (0.0, 0.0),
        ),
    },
    "pose_data": {"carry": {"carryBoxCenter": CARRY_BOX_CENTER}},
    "keyframes": {},
    "clips": {},
}
SPECS = [
    housemate("F_Business_02", dress=True),
    *(housemate(character) for character in (
        "F_Medical_01", "M_Medical_01", "female_adult_police_01_new", "female_adult_police_02",
        "female_adult_police_03_new", "male_adult_construction_01_new", "male_adult_construction_05_new",
        "male_adult_police_04",
    )),
    VISITOR,
]


def buckle(weight):
    return weight * weight * (3 - 2 * weight)


def drop(weight):
    return weight * weight


def fetched(character):
    folder = f"{CHARACTERS}/{character}/"
    listing = urllib.request.urlopen(f"{SOURCE}?list-type=2&prefix={urllib.parse.quote(folder)}").read().decode()
    missing = [path for path in re.findall(r"<Key>(.*?)</Key>", listing)
               if "/.thumbs/" not in path and not (FETCHED / path).exists()]
    if missing:
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            list(pool.map(lambda path: retrieve(path, FETCHED / path), missing))
    return FETCHED / folder / f"{character}.usd"


EASES = {"buckle": buckle, "drop": drop}


class CharacterBuilder:
    def __init__(self, character, sources):
        self.stage = Usd.Stage.CreateInMemory()
        person = self.stage.DefinePrim("/person", "Xform")
        path = fetched(character)
        self.url = os.path.relpath(path, PEOPLE)
        self.stage.DefinePrim("/person/body").GetReferences().AddReference(str(path))
        clips = self.stage.DefinePrim("/person/clips", "Scope")
        for source in sources:
            clips.GetReferences().AddReference(str(PEOPLE / source))
        self.animation = Animation(person)
        self.root = UsdSkel.Root.Find(self.animation.skeleton.GetPrim())
        self.hip = self.animation.rig.index("Hip")
        self.clothes = self.animation.skeleton.GetPrim().GetParent().GetPath()

    def mesh(self, name):
        return self.stage.GetPrimAtPath(self.clothes.AppendChild(name))

    def in_asset(self, path):
        return Sdf.Path(str(path).replace("/person/body", "/Root", 1))

    def build(self, source, seconds, turns, hip):
        pose = self.animation.sample(source, seconds, hold=True)
        rotations = [rotation_of(quat) for quat in pose.rotations]
        rig = self.animation.rig
        space = partial(rig.transform, pose.translations, rotations, pose.scales)
        for name, axis, degrees_ in turns:
            vec = AXES[axis] if isinstance(axis, str) else Gf.Vec3d(*axis)
            rig.turn(rotations, space, rig.index(name), Gf.Rotation(vec, degrees_))
        pose = Pose(pose.translations, [quat_of(rotation) for rotation in rotations], pose.scales)
        if hip is None:
            return pose
        pose.translations[self.hip] = Gf.Vec3f(*hip, pose.translations[self.hip][2])
        return self.ground(pose)

    def ground(self, pose):
        pose.translations[self.hip] -= Gf.Vec3f(0, 0, self.lowest(pose))
        return pose

    def lowest(self, pose):
        self.animation.show(pose)
        cache = UsdSkel.Cache()
        cache.Populate(self.root, Usd.PrimDefaultPredicate)
        transforms = cache.GetSkelQuery(self.animation.skeleton).ComputeSkinningTransforms(Usd.TimeCode.Default())
        heights = []
        for binding in cache.ComputeSkelBindings(self.root, Usd.PrimDefaultPredicate):
            for target in binding.GetSkinningTargets():
                if UsdGeom.Imageable(target.GetPrim()).ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                points = UsdGeom.Mesh(target.GetPrim()).GetPointsAttr().Get()
                target.ComputeSkinnedPoints(transforms, points, Usd.TimeCode.Default())
                heights.append(min(point[2] for point in points))
        return min(heights)

    def bake(self, keyframes, keys):
        before = keyframes[keys[0]]
        frames = [before]
        for name, seconds, ease in keys[1:]:
            after = keyframes[name]
            starts, ends = self.animation.rig.ankles(before), self.animation.rig.ankles(after)
            count = round(seconds * FRAMES_PER_S)
            for frame in range(1, count + 1):
                weight = EASES[ease](frame / count)
                pose = self.animation.rig.fit_legs(blend(before, after, weight), [start + (end - start) * weight for start, end in zip(starts, ends)])
                frames.append(self.ground(pose))
            before = after
        return frames

    def stride(self):
        def at(frame):
            return self.animation.sample(WALK_CLIP, frame / self.animation.timecodes_per_s)

        frames = list(range(WALK_FROM_FRAME, WALK_FROM_FRAME + WALK_SEARCH_FRAMES))
        lifts = [self.animation.rig.ankles(at(frame))[0][2] for frame in frames]
        peaks = []
        for index, frame in enumerate(frames):
            if lifts[index] == max(lifts[max(0, index - PEAK_SPAN) : index + PEAK_SPAN + 1]) and not (peaks and frame - peaks[-1] <= PEAK_SPAN):
                peaks.append(frame)
        first, last = peaks[:2]
        cycle = [at(frame) for frame in range(first, last + 1)]
        slides = []
        for before, after in pairwise(self.animation.rig.ankles(pose) for pose in cycle):
            if abs(before[0][2] - before[1][2]) > PLANTED_GAP_M:
                foot = 0 if before[0][2] < before[1][2] else 1
                slides.append(np.array(before[foot] - after[foot])[:2])
        slides = np.array(slides)
        forward = slides.mean(axis=0)
        cycle = cycle[:-1]
        turn = Gf.Rotation(Gf.Vec3d.ZAxis(), RIG_FORWARD_DEG - degrees(atan2(forward[1], forward[0])))
        lead_in = [at(frame) for frame in range(first - LOOP_BLEND_FRAMES, first)]
        for index, pose in enumerate(lead_in):
            slot = len(cycle) - LOOP_BLEND_FRAMES + index
            cycle[slot] = blend(cycle[slot], pose, (index + 1) / (LOOP_BLEND_FRAMES + 1))
        frames = [self.turned(pose, turn) for pose in cycle + cycle[:1]]
        stride_m = float(np.median(np.linalg.norm(slides, axis=1))) * len(cycle)
        return frames, {"strideM": stride_m, "strideS": len(cycle) / AUTHORED_FRAMES_PER_S}

    def turned(self, pose, turn):
        translations, rotations = list(pose.translations), list(pose.rotations)
        translations[0] = Gf.Vec3f(turn.TransformDir(Gf.Vec3d(translations[0])))
        rotations[0] = quat_of(rotation_of(rotations[0]) * turn)
        return Pose(translations, rotations, pose.scales)


def skinning(prim):
    binding = UsdSkel.BindingAPI(prim)
    size = binding.GetJointIndicesPrimvar().GetElementSize()
    return np.array(binding.GetJointIndicesPrimvar().Get()).reshape(-1, size), np.array(binding.GetJointWeightsPrimvar().Get()).reshape(-1, size)


def under(taker, giver, taken, given, allowed=None):
    """Where one garment lies under another, the one beneath is skinned as the one over it is."""
    (take_indices, take_weights), (give_indices, give_weights) = taken, given
    gaps = np.linalg.norm(taker[:, None] - giver[None], axis=2)
    beneath = gaps.min(1) < COVERED_M
    if allowed is not None:
        beneath &= allowed
    size = max(take_indices.shape[1], give_indices.shape[1])
    indices, weights = np.zeros((len(taker), size), dtype=int), np.zeros((len(taker), size))
    indices[:, : take_indices.shape[1]], weights[:, : take_weights.shape[1]] = take_indices, take_weights
    nearest = gaps.argmin(1)[beneath]
    indices[beneath], weights[beneath] = 0, 0.0
    indices[beneath, : give_indices.shape[1]] = give_indices[nearest]
    weights[beneath, : give_weights.shape[1]] = give_weights[nearest]
    return indices, weights, size


def dress(character):
    names = ("opaque__fabric__shirt", "opaque__fabric__vest", "opaque__fabric__bluejeans")
    shirt, vest, jeans = (character.mesh(name) for name in names)
    shirt_points, vest_points, jeans_points = (
        np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get()) for prim in (shirt, vest, jeans))
    on_arms = np.array([character.animation.rig.under(joint, ARMS) for joint in range(len(character.animation.rig.names))])
    shirt_skin = skinning(shirt)
    off_arms = (shirt_skin[1] * on_arms[shirt_skin[0]]).sum(1) < 0.5
    mended = under(shirt_points, vest_points, shirt_skin, skinning(vest), off_arms)
    tucked = under(jeans_points, shirt_points, skinning(jeans), mended[:2])
    BODY.unlink(missing_ok=True)
    layer = Sdf.Layer.CreateNew(str(BODY))
    layer.defaultPrim = "Root"
    Sdf.PrimSpec(layer, "Root", Sdf.SpecifierDef, "Xform").referenceList.Prepend(Sdf.Reference(character.url))
    for garment, (indices, weights, size) in ((shirt, mended), (jeans, tucked)):
        spec = Sdf.CreatePrimInLayer(layer, character.in_asset(garment.GetPath()))
        for name, value_type, values in (
            ("primvars:skel:jointIndices", Sdf.ValueTypeNames.IntArray, Vt.IntArray(indices.ravel().tolist())),
            ("primvars:skel:jointWeights", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray(weights.ravel().tolist())),
        ):
            attribute = Sdf.AttributeSpec(spec, name, value_type)
            attribute.default = values
            attribute.SetInfo("interpolation", UsdGeom.Tokens.vertex)
            attribute.SetInfo("elementSize", size)
    layer.Save()


def write(stage, joints, name, frames, data=None):
    animation = UsdSkel.Animation.Define(stage, f"/poses/{name}")
    animation.CreateJointsAttr(joints)
    attributes = (animation.CreateTranslationsAttr(), animation.CreateRotationsAttr(), animation.CreateScalesAttr())
    for frame, pose in enumerate(frames):
        for attribute, values in zip(attributes, (pose.translations, pose.rotations, pose.scales)):
            attribute.Set(values, Usd.TimeCode(frame) if len(frames) > 1 else Usd.TimeCode.Default())
    for key, value in (data or {}).items():
        animation.GetPrim().SetCustomDataByKey(key, value)


def build(spec):
    character = CharacterBuilder(spec["character"], spec["sources"])
    joints = UsdSkel.Animation(character.stage.GetPrimAtPath("/person/pose")).GetJointsAttr().Get()
    walk, stride = character.stride()
    keyframes = {name: character.build(*pose) for name, pose in spec["keyframes"].items()}
    poses = {name: character.build(*pose) for name, pose in spec["poses"].items()}
    target = PEOPLE / spec["target"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(target))
    stage.SetDefaultPrim(stage.DefinePrim("/poses", "Scope"))
    for name, pose in poses.items():
        write(stage, joints, name, [pose], spec.get("pose_data", {}).get(name))
    for name, keys in spec["clips"].items():
        write(stage, joints, name, character.bake(keyframes, keys))
    write(stage, joints, "walk", walk, stride)
    for name, (asset, path) in spec["aliases"].items():
        UsdSkel.Animation.Define(stage, f"/poses/{name}").GetPrim().GetReferences().AddReference(asset, Sdf.Path(path))
    stage.Save()
    return character


def build_textures(wanted=()):
    textures = PEOPLE / "textures"
    textures.mkdir(parents=True, exist_ok=True)
    for character, source_rel, out_name in CLEANED_TEXTURES:
        if wanted and character not in wanted:
            continue
        target = textures / out_name
        if not target.exists():
            source = FETCHED / CHARACTERS / character / source_rel
            clean_insignia.main(str(source), str(target))


def main(wanted=None):
    wanted = wanted if wanted is not None else sys.argv[1:]
    for spec in SPECS:
        if wanted and spec["character"] not in wanted:
            continue
        character = build(spec)
        if spec["dress"]:
            dress(character)
    build_textures(wanted)


if __name__ == "__main__":
    main()
