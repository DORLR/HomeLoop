from math import inf

from homeloop.sim.entities.base import Sensor, Wearable

FALL_SPEED_M_S = 1.5
FLOOR_M = 0.5
LANDING_S = 2.0


class Watch(Sensor, Wearable):
    def __init__(self, **fields):
        super().__init__(**fields)
        self.head_z = 0.0
        self.dropped_at = -inf

    def sense(self, home):
        return {"head_z": home.entities[self.worn_by].joints()["Head"][2]}

    def step(self, home, dt):
        head_z = self.inputs(home)["head_z"]
        if (self.head_z - head_z) / dt > FALL_SPEED_M_S:
            self.dropped_at = home.time
        if head_z < FLOOR_M <= self.head_z and home.time - self.dropped_at < LANDING_S:
            self.notify(home, "fall_detected")
        self.head_z = head_z


class HelpButton(Sensor, Wearable):
    def __init__(self, **fields):
        super().__init__(**fields)
        self.pressed = False

    def sense(self, home):
        return {"pressed": home.entities[self.worn_by].pressing == self.id}

    def step(self, home, dt):
        pressed = self.inputs(home)["pressed"]
        if pressed and not self.pressed:
            self.notify(home, "pressed")
        self.pressed = pressed
