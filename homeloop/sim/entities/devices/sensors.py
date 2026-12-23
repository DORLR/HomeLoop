from homeloop.sim.entities.base import Device, Sensor
from homeloop.sim.entities.openings import frame_point
from homeloop.sim.entities.smoke import Smoke
from homeloop.sim.entities.water import Water
from homeloop.sim.stage import add_asset, set_pose

SMOKE_THRESHOLD = 0.4
FRAME_GAP_M = 0.04
FRAME_PROUD_M = 0.01


class ContactSensor(Sensor, Device):
    def __init__(self, asset, label, opening, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.opening = opening

    def state(self):
        return {"open": self.open}

    def spawn(self, home):
        opening = home.entities[self.opening]
        self.at, self.yaw_deg = frame_point(opening, FRAME_PROUD_M, opening.top_m + FRAME_GAP_M)
        self.prim = add_asset(home.stage, self)
        set_pose(self.prim, self.at, self.yaw_deg)
        self.open = self.inputs(home)["open"]

    def sense(self, home):
        return {"open": home.entities[self.opening].ajar}

    def step(self, home, dt):
        open = self.inputs(home)["open"]
        if open != self.open:
            self.open = open
            self.notify(home, "opened" if open else "closed")


class SmokeSensor(Sensor, Device):
    def __init__(self, **fields):
        super().__init__(**fields)
        self.smoke = False

    def state(self):
        return {"smoke": self.smoke}

    def sense(self, home):
        plumes = [entity for entity in home.entities.values() if isinstance(entity, Smoke)]
        return {"smoke_density": sum(plume.density_at(home, self.at) for plume in plumes)}

    def step(self, home, dt):
        smoke = self.inputs(home)["smoke_density"] > SMOKE_THRESHOLD
        if smoke != self.smoke:
            self.smoke = smoke
            self.notify(home, "smoke_detected" if smoke else "smoke_cleared")


class LeakSensor(Sensor, Device):
    def __init__(self, asset, label, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.leak = False

    def state(self):
        return {"leak": self.leak}

    def spawn(self, home):
        self.prim = add_asset(home.stage, self)
        set_pose(self.prim, self.at, self.yaw_deg)

    def sense(self, home):
        return {"wet": any(isinstance(entity, Water) and entity.covers(self.at) for entity in home.entities.values())}

    def step(self, home, dt):
        leak = self.inputs(home)["wet"]
        if leak != self.leak:
            self.leak = leak
            self.notify(home, "leak_detected" if leak else "leak_cleared")


class SoilSensor(Sensor, Device):
    """Moisture in the soil around one plant, from 0 in dry soil to 1 just after watering."""

    def __init__(self, plant, **fields):
        super().__init__(**fields)
        self.plant = plant

    def state(self):
        return {"moisture": round(self.moisture, 2)}

    def spawn(self, home):
        self.at = home.entities[self.plant].at
        self.step(home, 0.0)

    def sense(self, home):
        return {"moisture": home.entities[self.plant].moisture}

    def step(self, home, dt):
        self.moisture = self.inputs(home)["moisture"]
