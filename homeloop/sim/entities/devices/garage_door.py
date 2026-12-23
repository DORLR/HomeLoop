from homeloop.sim.entities.base import Changes, Device


class GarageDoorChanges(Changes, total=False):
    open: bool


class GarageDoorOpener(Device):
    accepts = GarageDoorChanges

    def __init__(self, door, **fields):
        super().__init__(**fields)
        self.door = door

    def state(self):
        return {"open": self.open}

    def holds(self, opening):
        return opening.id == self.door

    def spawn(self, home):
        door = home.entities[self.door]
        self.at = door.at
        self.open = self.reported = door.open

    def step(self, home, dt):
        door = home.entities[self.door]
        door.open = self.open
        if self.reported != self.open and door.idle:
            self.reported = self.open
            self.notify(home, "opened" if self.open else "closed")
