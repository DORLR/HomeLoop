from math import copysign

from pxr import Gf, UsdGeom

from homeloop.sim.entities.base import Device
from homeloop.sim.entities.devices.blinds import BlindChanges
from homeloop.sim.entities.openings import frame_point
from homeloop.sim.stage import add_asset, asset_size, set_pose

BUNCHED_SCALE = 0.18
TRAVEL_PERCENT_S = 12.0
CLEARANCE_M = 0.12
ROD_ABOVE_M = 0.14


class Curtain(Device):
    """Curtains over a window, from position 0 drawn closed to 100 drawn fully open."""

    accepts = BlindChanges

    def __init__(self, asset, label, window, position=100, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.window = window
        self.position = position
        self.drawn = position

    def state(self):
        return {"position": self.position}

    def spawn(self, home):
        window = home.entities[self.window]
        self.at, self.yaw_deg = frame_point(window, CLEARANCE_M, window.top_m + ROD_ABOVE_M - asset_size(self.asset)[2])
        self.prim = add_asset(home.stage, self)
        set_pose(self.prim, self.at, self.yaw_deg)
        self.panels = [UsdGeom.Xformable(self.prim.GetChild(side)).AddScaleOp() for side in ("left", "right")]
        self.step(home, 0.0)

    def step(self, home, dt):
        error = self.position - self.drawn
        self.drawn += copysign(min(abs(error), TRAVEL_PERCENT_S * dt), error)
        for panel in self.panels:
            panel.Set(Gf.Vec3d(1.0, 1.0 - (1.0 - BUNCHED_SCALE) * self.drawn / 100, 1.0))
