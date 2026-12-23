from copy import deepcopy
from functools import partial

from homeloop.sim.entities.people.activities.break_in import BreakIn
from homeloop.sim.entities.people.activities.delivery import Deliver
from homeloop.sim.entities.people.activities.locomotion import Leave
from homeloop.sim.entities.people.activities.postures import Collapse, Sit, Sleep, Stand

ACTIVITIES = {
    "idle": Stand,
    "leaving": Leave,
    "cooking": partial(Stand, "cooking"),
    "watching_tv": partial(Sit, "sitting"),
    "working": partial(Sit, "working"),
    "sleeping": partial(Sleep, "lying_on_side"),
    "collapse": Collapse,
    "deliver": Deliver,
    "break_in": BreakIn,
}


def create(spec):
    options = {"name": spec} if isinstance(spec, str) else deepcopy(spec)
    name = options.pop("name")
    if name not in ACTIVITIES:
        raise ValueError(f"unknown activity {name!r}; choose from {', '.join(ACTIVITIES)}")
    return ACTIVITIES[name](**options)
