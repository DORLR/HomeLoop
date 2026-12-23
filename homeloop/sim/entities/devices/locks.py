from homeloop.errors import SkillFailed
from homeloop.sim.entities.base import Changes, Device
from homeloop.sim.stage import add_asset

LATCH_INSET_M = 0.14
HANDLE_Z_M = 1.15


class LockChanges(Changes, total=False):
    locked: bool


class Lock(Device):
    accepts = LockChanges

    def __init__(self, asset, label, door, locked=True, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.door = door
        self.locked = locked
        self.reported = locked

    def state(self):
        return {"locked": self.locked}

    def set_state(self, changes):
        if changes.get("locked") and self.bolted.ajar:
            raise SkillFailed(f"the {self.door} is open")
        super().set_state(changes)
        self.reported = self.locked

    def holds(self, opening):
        return opening.id == self.door and self.locked

    def spawn(self, home):
        self.bolted = home.entities[self.door]
        self.at = self.bolted.at
        self.prim = add_asset(home.stage, self, self.bolted.leaf.GetPath())
        self.bolted.mount(self.prim, LATCH_INSET_M, HANDLE_Z_M)

    def step(self, home, dt):
        if self.locked != self.reported:
            self.reported = self.locked
            self.notify(home, "locked" if self.locked else "unlocked")
