from dataclasses import dataclass

from pxr import Gf, UsdGeom

KINDS = ("power", "precision", "lateral", "hook", "platform")
SIDES = ("right", "left")


@dataclass(frozen=True)
class Grasp:
    kind: str
    side: str
    frame: Gf.Matrix4d


def grasps_of(prim):
    scope = prim.GetChild("grasps")
    if not scope:
        return ()
    return tuple(grasp_of(child) for child in scope.GetChildren())


def grasp_of(prim):
    side, _, kind = prim.GetName().rpartition("_")
    if kind not in KINDS or (side and side not in SIDES):
        raise ValueError(f"{prim.GetPath()}: a grasp is named <kind> or <side>_<kind>, with kind in {KINDS}")
    return Grasp(kind, side or "right", UsdGeom.Xformable(prim).GetLocalTransformation())
