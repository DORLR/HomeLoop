from math import ceil

from homeloop.sim.entities.base import Device


class Cycle(Device):
    def __init__(self, appliance, running=False, remaining_s=0.0, **fields):
        super().__init__(**fields)
        self.appliance = appliance
        self.running = running
        self.remaining_s = remaining_s

    def state(self):
        return {"running": self.running, "remaining_min": ceil(self.remaining_s / 60)}

    def spawn(self, home):
        self.at = home.entities[self.appliance].at

    def step(self, home, dt):
        if not self.running:
            return
        self.remaining_s = max(0.0, self.remaining_s - dt)
        if not self.remaining_s:
            self.running = False
            self.notify(home, "cycle_finished")


class Washer(Cycle):
    pass


class Dryer(Cycle):
    pass
