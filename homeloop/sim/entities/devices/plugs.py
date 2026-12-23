from pxr import UsdGeom

from homeloop.sim.entities.base import Changes, Device
from homeloop.sim.stage import add_asset, set_pose


class PlugChanges(Changes, total=False):
    on: bool


class Plug(Device):
    accepts = PlugChanges

    def __init__(self, asset, label, powers, on=False, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.powers = powers
        self.on = on

    def state(self):
        return {"on": self.on}

    def spawn(self, home):
        self.prim = add_asset(home.stage, self)
        set_pose(self.prim, self.at, self.yaw_deg)

    def step(self, home, dt):
        for id in self.powers:
            powered = UsdGeom.Imageable(home.entities[id].prim.GetChild("powered"))
            powered.GetVisibilityAttr().Set("inherited" if self.on else "invisible")
