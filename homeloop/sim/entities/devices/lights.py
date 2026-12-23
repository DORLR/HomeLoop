from typing import Annotated

from pydantic import Field
from pxr import UsdGeom, UsdLux

from homeloop.sim.entities.base import Changes, Device, Entity
from homeloop.sim.entities.furniture import Prop
from homeloop.sim.entities.openings import flush
from homeloop.sim.stage import add_asset, asset_size, set_pose


class LightSwitch(Entity):
    def __init__(self, asset, label, wall=None, on=False, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.wall = wall
        self.on = on

    def spawn(self, home):
        if self.wall:
            self.at, self.yaw_deg = flush(home.walls[self.wall], self.at, asset_size(self.asset)[0])
        self.prim = add_asset(home.stage, self)
        set_pose(self.prim, self.at, self.yaw_deg)
        self.looks = {position: UsdGeom.Imageable(self.prim.GetChild("on" if position else "off")) for position in (True, False)}
        self.lights = [entity for entity in home.entities.values() if isinstance(entity, Light) and entity.switch == self.id]

    def press(self):
        self.on = not self.on
        self.shine()

    def step(self, home, dt):
        self.shine()

    def shine(self):
        for position, look in self.looks.items():
            look.GetVisibilityAttr().Set("inherited" if position == self.on else "invisible")
        for light in self.lights:
            light.shine()


class SwitchChanges(Changes, total=False):
    on: bool


class SmartLightSwitch(LightSwitch, Device):
    accepts = SwitchChanges

    def __init__(self, on=True, **fields):
        super().__init__(on=on, **fields)

    def state(self):
        return {"on": self.on}

    def set_state(self, changes):
        super().set_state(changes)
        self.shine()


class Light(Prop):
    brightness = 100

    def __init__(self, switch, **fields):
        super().__init__(**fields)
        self.switch = switch

    @property
    def lit(self):
        return self.wiring.on

    def spawn(self, home):
        super().spawn(home)
        self.wiring = home.entities[self.switch]
        powered = self.prim.GetChild("powered")
        self.powered = UsdGeom.Imageable(powered)
        self.bulb = UsdLux.LightAPI(powered.GetChild("bulb")).GetIntensityAttr()
        self.full = self.bulb.Get()
        self.shine()

    def shine(self):
        self.powered.GetVisibilityAttr().Set("inherited" if self.lit else "invisible")
        self.bulb.Set(self.full * self.brightness / 100)


class SmartLightChanges(Changes, total=False):
    on: bool
    brightness: Annotated[int, Field(ge=0, le=100)]


class SmartLight(Light, Device):
    accepts = SmartLightChanges

    def __init__(self, on=False, brightness=100, **fields):
        super().__init__(**fields)
        self.on = on
        self.brightness = brightness
        self.had_power = True

    def shine(self):
        if self.wiring.on and not self.had_power:
            self.on = True
        self.had_power = self.wiring.on
        super().shine()

    def state(self):
        return {"on": self.on, "brightness": self.brightness}

    @property
    def unavailable(self):
        return None if self.wiring.on else "its switch is off"

    @property
    def lit(self):
        return self.wiring.on and self.on

    def set_state(self, changes):
        super().set_state(changes)
        self.shine()
