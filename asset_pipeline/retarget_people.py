"""Retarget the shared People animations onto one character. Runs inside Isaac Sim."""

import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.kit.app  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.usd  # noqa: E402
import numpy as np  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdSkel, Vt  # noqa: E402

PEOPLE = Path(__file__).resolve().parents[1] / "assets" / "people"
CHARACTERS = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/People/Characters"
BIPED = f"{CHARACTERS}/Biped_Setup.usd"
ANIMATIONS = CHARACTERS.replace("/Characters", "/Animations")
RIG = "Human"
SOURCE = "/source"
TARGET = "/target"
LOOSE = "/loose"
SOURCE_SKELETON = f"{SOURCE}/biped_demo_meters/Root"
SOURCE_ANIMATIONS = f"{SOURCE}/CharacterAnimation/Animation"
RETARGETED = "/RetargetedAnims"
EXTENSIONS = ("omni.anim.shared.core", "omni.anim.retarget.core")
SWAY_M = 0.05
# every clip build_people.py samples, plus the two the visitors act out
CLIPS = ("stand_idle_loop_skelanim", "stand_walk_1_skelanim", "Sit_skelanim", "type_keyboard_skelanim",
         "LookAround_skelanim", "push_button_skelanim")


def enable_retargeting():
    manager = omni.kit.app.get_app().get_extension_manager()
    for extension in EXTENSIONS:
        manager.set_extension_enabled_immediate(extension, True)


def skeleton_of(stage, root):
    skeletons = [prim for prim in Usd.PrimRange(stage.GetPrimAtPath(root)) if prim.IsA(UsdSkel.Skeleton)]
    if len(skeletons) != 1:
        raise ValueError(f"{root} needs one skeleton; found {len(skeletons)}")
    return skeletons[0]


def sources(stage, clips):
    """Biped_Setup collects most clips; the rest are standalone files holding one animation each."""
    paths = []
    for clip in clips:
        collected = f"{SOURCE_ANIMATIONS}/{clip}"
        if not stage.GetPrimAtPath(collected):
            collected = f"{LOOSE}/{clip}"
            url = f"{ANIMATIONS}/{clip.removesuffix('_skelanim')}.skelanim.usd"
            stage.DefinePrim(collected).GetReferences().AddReference(url)
        paths.append(collected)
    return paths


def retarget(character, clips):
    import omni.anim.retarget.core as retargeting

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    for path, url in ((SOURCE, BIPED), (TARGET, f"{CHARACTERS}/{character}/{character}.usd")):
        stage.DefinePrim(path, "Xform").GetReferences().AddReference(url)
    stage.DefinePrim(RETARGETED, "Scope")
    app.update()
    target_skeleton = skeleton_of(stage, TARGET)
    for path in (SOURCE_SKELETON, target_skeleton.GetPath()):
        if not retargeting.auto_setup(RIG, Sdf.Path(str(path))):
            raise RuntimeError(f"could not set up retargeting for {path}")
    omni.kit.commands.execute(
        "CreateRetargetAnimations",
        source_skeleton_path=SOURCE_SKELETON,
        target_skeleton_path=str(target_skeleton.GetPath()),
        source_animation_paths=sources(stage, clips),
        target_animation_parent_path=RETARGETED,
        set_root_identity=True,
    )
    app.update()
    return stage


def hold_in_place(animation):
    """Retargeting walks the pelvis across the floor; the sim drives position itself, so pin it over the origin."""
    translations = animation.GetTranslationsAttr()
    samples = translations.GetTimeSamples()
    if len(samples) < 2:
        return
    track = np.array([translations.Get(sample) for sample in samples])[:, :, :2]
    pelvis = int(np.abs(track - track[0]).max(axis=2).max(axis=0).argmax())
    if np.abs(track[:, pelvis] - track[0, pelvis]).max() < SWAY_M:
        return
    for sample, values in zip(samples, track):
        placed = np.array(translations.Get(sample))
        placed[pelvis, :2] = 0.0
        translations.Set(Vt.Vec3fArray([Gf.Vec3f(*value) for value in placed.tolist()]), sample)


def export(stage, character, clips):
    target = PEOPLE / "clips" / f"{character}.usd"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    written = Usd.Stage.CreateNew(str(target))
    written.SetDefaultPrim(written.DefinePrim(RETARGETED, "Scope"))
    layer = stage.GetRootLayer()
    for clip in clips:
        source = f"{RETARGETED}/{clip}"
        if not stage.GetPrimAtPath(source):
            raise RuntimeError(f"retargeting produced no {source}")
        Sdf.CreatePrimInLayer(written.GetRootLayer(), source)
        Sdf.CopySpec(layer, Sdf.Path(source), written.GetRootLayer(), Sdf.Path(source))
        hold_in_place(UsdSkel.Animation(written.GetPrimAtPath(source)))
    written.Save()
    return target


def build(character, clips=CLIPS):
    enable_retargeting()
    target = export(retarget(character, clips), character, clips)
    print(f"{character}: {len(clips)} clips -> {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    for character in sys.argv[1:]:
        build(character)
    app.close()


if __name__ == "__main__":
    main()
