from math import inf

from homeloop.sim.entities.people.navigation import locks, route_to, thumb_turned
from homeloop.sim.entities.people.pose import FADE_S, faded
from homeloop.sim.navigation import REPLAN_S


def walk(person, home, goal, arms=None, pace=1.0, until=lambda: False):
    route = route_to(home, person, goal)
    stride_m = person.animation.metadata("walk", "strideM")
    stride_s = person.animation.metadata("walk", "strideS")
    if stride_m <= 0.0 or stride_s <= 0.0:
        raise ValueError("walk clip strideM and strideS must be positive")
    start = person.animation.current()
    elapsed = blending = travelled = retry = dt = 0.0
    waiting = False
    while route.blocked or route.points:
        if until():
            return True
        retry += dt
        if retry >= REPLAN_S or waiting:
            route = route_to(home, person, goal)
            retry = 0.0
        door = None if route.blocked else route.closed_door(home, person)
        stopped = route.blocked or door is not None
        if not route.blocked and not route.points:
            break
        if stopped != waiting:
            start, blending = person.animation.current(), 0.0
        waiting = stopped
        if stopped:
            if door is not None:
                if door in thumb_turned(home, person):
                    for lock in locks(home, door):
                        lock.locked = False
                door.open = door.open or not home.held(door)
                person.face(door.centre, dt)
            target = person.animation.sample("idle", elapsed, arms=arms)
        else:
            person.face(route.points[0], dt)
            travelled += route.advance(person, stride_m / stride_s * pace * dt)
            phase = travelled / stride_m * person.animation.duration("walk")
            target = person.animation.sample("walk", phase, arms=arms)
        person.place(person.at, person.yaw_deg)
        person.animation.show(faded(start, target, blending))
        dt = yield
        elapsed += dt
        blending += dt
    return False


def stand(person, clip="idle", arms=None, seconds=inf, until=lambda elapsed: False, fade_s=FADE_S, facing=None):
    start = person.animation.current()
    elapsed = dt = 0.0
    while elapsed < seconds and not until(elapsed):
        if facing is not None:
            person.face(facing, dt)
        person.place(person.at, person.yaw_deg)
        target = person.animation.sample(clip, elapsed, arms=arms)
        person.animation.show(faded(start, target, elapsed, fade_s))
        dt = yield
        elapsed += dt
