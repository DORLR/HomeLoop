from math import atan2, degrees, inf
from typing import NamedTuple

from pxr import Gf, UsdGeom, UsdShade

from homeloop.sim.entities.ambient import INDOOR_C
from homeloop.sim.entities.base import Entity
from homeloop.sim.entities.devices.stove import Stove
from homeloop.sim.entities.robot.grasps import grasps_of
from homeloop.sim.looks import surface
from homeloop.sim.stage import add_asset

TINT_ROUGHNESS = 0.35
HEATING_S = 250.0


class Contents(NamedTuple):
    heated_to_c: float
    smokes_from_c: float
    ignites_at_c: float
    smoke: str | None


CONTENTS = {
    "empty": Contents(heated_to_c=450.0, smokes_from_c=inf, ignites_at_c=inf, smoke=None),
    "oil": Contents(heated_to_c=450.0, smokes_from_c=280.0, ignites_at_c=385.0, smoke="bluish"),
    "food": Contents(heated_to_c=200.0, smokes_from_c=180.0, ignites_at_c=385.0, smoke="cooking"),
}


class Rigid(Entity):
    def __init__(self, asset, label, color=None, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.color = color

    def spawn(self, home):
        self.prim = add_asset(home.stage, self)
        if self.color:
            tint(home.stage, self.prim, self.color)
        self.grasps = grasps_of(self.prim)
        self.transform = UsdGeom.Xformable(self.prim).AddTransformOp()
        self.rest(home)

    def rest(self, home):
        on = self.at
        self.move((0.0, 0.0, 0.0))
        x, y, z = home.place(on, self)
        self.move((x, y, z - home.bounds(self).GetMin()[2]))

    def move(self, position):
        self.at = list(position)
        upright = Gf.Rotation(Gf.Vec3d(1, 0, 0), self.tilt_deg) * Gf.Rotation(Gf.Vec3d(0, 0, 1), self.yaw_deg)
        self.place(Gf.Matrix4d().SetTransform(upright, Gf.Vec3d(*position)))

    def face(self, yaw_deg):
        self.yaw_deg = yaw_deg
        self.move(self.at)

    def place(self, matrix):
        self.transform.Set(matrix)
        self.at = list(matrix.ExtractTranslation())
        forward = matrix.TransformDir(Gf.Vec3d(1, 0, 0))
        self.yaw_deg = degrees(atan2(forward[1], forward[0]))


class Cookware(Rigid):
    def __init__(self, contents="empty", temperature_c=INDOOR_C, burning=False, **fields):
        super().__init__(**fields)
        self.contents = contents
        self.temperature_c = temperature_c
        self.burning = burning

    @property
    def smoke(self):
        if self.burning:
            return "sooty"
        contents = CONTENTS[self.contents]
        return contents.smoke if self.temperature_c >= contents.smokes_from_c else None

    def step(self, home, dt):
        contents = CONTENTS[self.contents]
        target_c = contents.heated_to_c if self.heated(home) else home.climate().temperature_c[home.room_of(self)]
        self.temperature_c += (target_c - self.temperature_c) * dt / HEATING_S
        self.burning = self.burning or self.temperature_c >= contents.ignites_at_c

    def heated(self, home):
        stoves = [entity for entity in home.entities.values() if isinstance(entity, Stove) and entity.on]
        return any(home.resting(self, home.receptacle(home.entities[stove.heats])) for stove in stoves)


class Container(Rigid):
    def __init__(self, full=True, **fields):
        super().__init__(**fields)
        self.full = full


def tint(stage, prim, color):
    material = surface(stage, prim.GetPath().AppendChild("tint"), color, TINT_ROUGHNESS)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)
