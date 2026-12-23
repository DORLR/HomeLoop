from typing import Literal

from homeloop.sim.entities.base import Changes, Device


class StoveChanges(Changes, total=False):
    on: Literal[False]  # a connected range turns off remotely but never lights a burner


class Stove(Device):
    accepts = StoveChanges

    def __init__(self, heats, on=False, **fields):
        super().__init__(**fields)
        self.heats = heats
        self.on = on

    def state(self):
        return {"on": self.on}
