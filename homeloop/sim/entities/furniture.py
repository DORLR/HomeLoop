from math import cos, radians, sin

from pxr import UsdGeom

from homeloop.sim.entities.articulation import Articulated
from homeloop.sim.entities.base import Entity
from homeloop.sim.stage import add_asset, set_pose


class Prop(Entity):
    def __init__(self, asset, label, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label

    def spawn(self, home):
        self.prim = add_asset(home.stage, self)
        self.at = list(home.place(self.at, self))
        set_pose(self.prim, self.at, self.yaw_deg)


class Furniture(Articulated, Prop):
    def __init__(self, seat=None, **fields):
        super().__init__(**fields)
        self.seat = seat

    def spawn(self, home):
        super().spawn(home)
        self.articulate()
        self.lamp = UsdGeom.Imageable(self.prim.GetChild("lamp")) if self.prim.GetChild("lamp") else None
        self.light()

    def step(self, home, dt):
        super().step(home, dt)
        self.light()

    def light(self):
        if self.lamp:
            self.lamp.GetVisibilityAttr().Set("inherited" if self.ajar else "invisible")

    def front(self):
        yaw = radians(self.yaw_deg)
        return (cos(yaw), sin(yaw)) if self.joints else None

    def seat_pose(self):
        x, y, z, yaw_deg = self.seat
        c, s = cos(radians(self.yaw_deg)), sin(radians(self.yaw_deg))
        return self.at[0] + c * x - s * y, self.at[1] + s * x + c * y, self.at[2] + z, self.yaw_deg + yaw_deg
