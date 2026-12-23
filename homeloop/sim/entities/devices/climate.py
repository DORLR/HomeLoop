from typing import Annotated

from pydantic import Field

from homeloop.sim.entities.base import Changes, Device
from homeloop.sim.entities.openings import flush
from homeloop.sim.stage import add_asset, asset_size, set_pose


class ThermostatChanges(Changes, total=False):
    setpoint_c: Annotated[float, Field(ge=10.0, le=32.0)]
    heating: bool


class Thermostat(Device):
    accepts = ThermostatChanges

    def __init__(self, asset, label, wall, rooms, setpoint_c=21.0, heating=False, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.wall = wall
        self.rooms = rooms
        self.setpoint_c = setpoint_c
        self.heating = heating

    def state(self):
        return {"setpoint_c": self.setpoint_c, "heating": self.heating, "temperature_c": round(self.temperature_c, 1)}

    def spawn(self, home):
        self.at, self.yaw_deg = flush(home.walls[self.wall], self.at, asset_size(self.asset)[0])
        self.prim = add_asset(home.stage, self)
        set_pose(self.prim, self.at, self.yaw_deg)
        self.step(home, 0.0)

    def heats(self, room, temperature_c):
        return self.heating and room in self.rooms and temperature_c < self.setpoint_c

    def step(self, home, dt):
        self.temperature_c = home.climate().temperature_c[home.room_of(self)]
