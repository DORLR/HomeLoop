from homeloop.sim.entities.devices.doorbell import Doorbell
from homeloop.sim.entities.objects import Rigid
from homeloop.sim.entities.people.activities.base import Program
from homeloop.sim.entities.people.motion import stand, walk

AT_BELL_M = 0.55
HANDOFF_GAP_M = 0.3
PRESS_S = 1.2
PRESS_FADE_S = 0.4
PATIENCE_S = 90.0
THANKS_S = 2.0
BEND_S = 1.2


class Deliver(Program):
    required_clips = {"idle", "walk", "carry", "offer", "press", "set_down"}

    def __init__(self, parcel, doorbell, patience_s=PATIENCE_S):
        super().__init__()
        self.parcel = parcel
        self.doorbell = doorbell
        self.patience_s = patience_s

    def program(self, person, home):
        start = list(person.at)
        bell = home.find(self.doorbell, Doorbell)
        parcel = home.find(self.parcel, Rigid)
        door = home.entities[bell.door]
        person.place(person.at, person.yaw_deg)
        person.animation.show(person.animation.sample("idle"))
        yield
        person.carry(home, parcel)
        arms, handover_arms = person.carrying.arms, person.carrying.handover_arms
        yield from walk(person, home, bell.at[:2] + bell.outward * AT_BELL_M, arms=arms)
        person.pressing = bell.id
        yield from stand(person, "press", seconds=PRESS_S, fade_s=PRESS_FADE_S, facing=bell.at)
        person.pressing = None
        parcel_depth = sum(abs(axis) * size for axis, size in zip(door.inward, home.bounds(parcel).GetSize()))
        waiting_m = door.depth / 2 + person.radius_m + parcel_depth / 2 + HANDOFF_GAP_M
        yield from walk(person, home, door.centre + bell.outward * waiting_m, arms=arms)
        yield from stand(
            person, arms=arms, facing=door.centre, until=lambda elapsed: home.robot.held is parcel or door.ajar or elapsed > self.patience_s
        )
        if door.ajar and home.robot.held is not parcel:
            if arms == handover_arms:
                yield from walk(person, home, door.centre + bell.outward * (waiting_m - HANDOFF_GAP_M), arms=arms)
            yield from stand(
                person, arms=handover_arms, facing=door.centre, until=lambda elapsed: home.robot.held is parcel or (elapsed > self.patience_s and not door.ajar)
            )
        if home.robot.held is not parcel:
            yield from stand(person, "set_down", seconds=BEND_S, fade_s=BEND_S)
            person.put_down()
            yield from stand(person, seconds=BEND_S, fade_s=BEND_S)
        yield from stand(person, seconds=THANKS_S, facing=door.centre)
        yield from walk(person, home, start)
        person.hide()
