from dataclasses import dataclass

from pxr import Gf

FADE_S = 0.25


@dataclass
class Pose:
    translations: list[Gf.Vec3f]
    rotations: list[Gf.Quatf]
    scales: list[Gf.Vec3h]


def blend(start, target, weight):
    return Pose(
        [a + (b - a) * weight for a, b in zip(start.translations, target.translations)],
        [Gf.Slerp(weight, a, b) for a, b in zip(start.rotations, target.rotations)],
        [a + (b - a) * weight for a, b in zip(start.scales, target.scales)],
    )


def faded(start, target, elapsed, fade_s=FADE_S):
    if start is None or fade_s <= 0.0:
        return target
    return blend(start, target, min(1.0, elapsed / fade_s))
