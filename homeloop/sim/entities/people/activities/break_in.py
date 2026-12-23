from homeloop.sim.entities.devices.lights import Light
from homeloop.sim.entities.devices.plugs import Plug
from homeloop.sim.entities.openings import Door
from homeloop.sim.entities.people.activities.base import Program
from homeloop.sim.entities.people.motion import stand, walk

THRESHOLD_M = 0.5
STARTLED_S = 2.0
RUN_PACE = 2.2


class BreakIn(Program):
    required_clips = {"idle", "walk", "look_around"}

    def __init__(self, goal, door):
        super().__init__()
        self.goal = goal
        self.door = door

    def program(self, person, home):
        start = list(person.at)
        person.place(person.at, person.yaw_deg)
        person.animation.show(person.animation.sample("idle"))
        yield
        door = home.find(self.door, Door)
        yield from walk(person, home, door.centre + door.inward * THRESHOLD_M)
        yield from walk(person, home, home.place(self.goal, person), until=lambda: room_is_lit(home, person))
        yield from stand(person, "look_around", arms="idle", until=lambda elapsed: room_is_lit(home, person))
        yield from stand(person, "look_around", arms="idle", seconds=STARTLED_S)
        yield from walk(person, home, door.centre - door.inward * THRESHOLD_M, pace=RUN_PACE)
        yield from walk(person, home, start, pace=RUN_PACE)
        person.hide()


def room_is_lit(home, person):
    room = home.room_of(person)
    lights = [entity for entity in home.entities.values() if isinstance(entity, Light) and entity.lit]
    lamps = [home.entities[id] for entity in home.entities.values() if isinstance(entity, Plug) and entity.on for id in entity.powers]
    return home.indoors(person.at) and any(home.room_of(entity) == room for entity in lights + lamps)
