from math import copysign
from typing import Annotated

from pydantic import Field
from pxr import Gf, UsdGeom

from homeloop.sim.entities.base import Changes, Device
from homeloop.sim.entities.openings import frame_point
from homeloop.sim.stage import add_asset, asset_size, set_pose

ROLLED_SCALE = 0.06
ROLL_PERCENT_S = 25.0
CLEARANCE_M = 0.06
ROLLER_ABOVE_M = 0.09


class BlindChanges(Changes, total=False):
    position: Annotated[int, Field(ge=0, le=100)]


class Blind(Device):
    """A roller blind over a window, from position 0 all the way down to 100 all the way up."""

    accepts = BlindChanges

    def __init__(self, asset, label, window, position=100, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.window = window
        self.position = position
        self.rolled = position

    def state(self):
        return {"position": self.position}

    def spawn(self, home):
        window = home.entities[self.window]
        self.at, self.yaw_deg = frame_point(window, CLEARANCE_M, window.top_m + ROLLER_ABOVE_M - asset_size(self.asset)[2])
        self.prim = add_asset(home.stage, self)
        set_pose(self.prim, self.at, self.yaw_deg)
        self.panel = UsdGeom.Xformable(self.prim.GetChild("panel")).AddScaleOp()
        self.step(home, 0.0)

    def step(self, home, dt):
        error = self.position - self.rolled
        self.rolled += copysign(min(abs(error), ROLL_PERCENT_S * dt), error)
        self.panel.Set(Gf.Vec3d(1.0, 1.0, 1.0 - (1.0 - ROLLED_SCALE) * self.rolled / 100))
