from homeloop.sim.entities.base import Changes, Device


class ValveChanges(Changes, total=False):
    open: bool


class Valve(Device):
    accepts = ValveChanges

    def __init__(self, supplies, open=True, **fields):
        super().__init__(**fields)
        self.supplies = supplies
        self.open = open

    def state(self):
        return {"open": self.open}
