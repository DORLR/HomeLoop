from homeloop.sim.entities.people.activities.base import Program
from homeloop.sim.entities.people.motion import walk


class Leave(Program):
    """Walk out to a place and be gone from the home."""

    required_clips = {"idle", "walk"}

    def __init__(self, goal, pace=1.0):
        super().__init__()
        if not 0 < pace < float("inf"):
            raise ValueError("walking pace must be finite and positive")
        self.goal = goal
        self.pace = pace

    def program(self, person, home):
        person.place(person.at, person.yaw_deg)
        person.animation.show(person.animation.sample("idle"))
        yield
        yield from walk(person, home, home.place(self.goal, person), pace=self.pace)
        person.hide()
