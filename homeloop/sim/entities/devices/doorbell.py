from math import atan2, degrees

from homeloop.sim.entities.base import Device, Sensor
from homeloop.sim.stage import add_asset, set_pose

OUTSIDE_M = 0.01
BESIDE_M = 0.15
BUTTON_Z_M = 1.2


class Doorbell(Sensor, Device):
    def __init__(self, asset, label, door, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.door = door
        self.pressed = False

    def state(self):
        return {}

    def spawn(self, home):
        door = home.entities[self.door]
        self.outward = -door.inward
        point = door.centre + self.outward * (door.depth / 2 + OUTSIDE_M) + door.along * door.latch * (door.size[1] / 2 + BESIDE_M)
        self.at = [float(point[0]), float(point[1]), BUTTON_Z_M]
        self.yaw_deg = degrees(atan2(self.outward[1], self.outward[0]))
        self.prim = add_asset(home.stage, self)
        set_pose(self.prim, self.at, self.yaw_deg)

    def sense(self, home):
        return {"pressed": any(person.pressing == self.id for person in home.people())}

    def step(self, home, dt):
        pressed = self.inputs(home)["pressed"]
        if pressed and not self.pressed:
            self.notify(home, "pressed")
        self.pressed = pressed
