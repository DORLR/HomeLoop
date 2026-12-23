from math import atan2, degrees, dist

import numpy as np

from homeloop.errors import Inapplicable
from homeloop.sim.entities.devices.locks import Lock

# A person passes side-on what their body depth fits through: ANSUR II 95th-percentile waist depth
BODY_DEPTH_M = 0.30
DOOR_REACH_M = 0.9


def route_to(home, person, goal):
    """The way there through what stands there now, walking upright where it can and side-on where it must,
    or an Inapplicable if no one moving aside would open one."""
    unlocked, room = thumb_turned(home, person), home.room_at(goal)
    near = home.cells_in(room) if room else None
    passing_m = BODY_DEPTH_M / 2
    route = Route(home.occupancy(person, unlocked), person, goal, near)
    if route.blocked:
        route = Route(home.occupancy(person, unlocked, passing_m), person, goal, near)
    if route.blocked and Route(home.layout(person, unlocked, passing_m), person, goal, near).blocked:
        raise Inapplicable(f"{person.id} cannot walk to the {home.room_at(goal)}")
    return route


def thumb_turned(home, person):
    """A locked door opens by hand from indoors."""
    return [door for door in home.doors() if locks(home, door)] if home.indoors(person.at) else []


def locks(home, door):
    return [entity for entity in home.entities.values() if isinstance(entity, Lock) and entity.door == door.id]


class Route:
    def __init__(self, navigation, person, goal, near=None):
        """Where the goal is taken, the nearest free spot in the goal's own room, not through a door into another."""
        cells = np.argwhere(~navigation.blocked) if near is None else [cell for cell in near if navigation.free(cell)]
        target = navigation.nearest(goal, cells)
        self.points = navigation.path(person.at, target) if target is not None else None

    @property
    def blocked(self):
        return self.points is None

    def closed_door(self, home, person):
        for door in home.doors():
            if door.open and door.idle:
                continue
            if dist(person.at[:2], door.centre) < DOOR_REACH_M and crosses_route(door, person.at, self.points, person.radius_m):
                return door
        return None

    def advance(self, person, distance):
        travelled = 0.0
        while self.points:
            x, y, z = person.at
            target = self.points[0]
            gap = dist((x, y), target)
            remaining = distance - travelled
            if gap > remaining:
                person.at = [x + (target[0] - x) * remaining / gap, y + (target[1] - y) * remaining / gap, z]
                return distance
            self.points.pop(0)
            person.at = [target[0], target[1], z]
            travelled += gap
        return travelled


def crosses_route(door, start, points, radius_m):
    return any(door.crosses(before, after, radius_m) for before, after in zip([start, *points], points))


def standing_position(home, person, anchor):
    position = list(home.place(anchor, person))
    if isinstance(anchor, str) and anchor in home.entities:
        support = home.entities[anchor]
        position[2] = support.at[2]
        navigation = home.navigation.sized(person.radius_m, position[2] + person.height_m)
        room = home.room_of(support)
        cells = home.cells_in(room) if room is not None else np.argwhere(~navigation.blocked)
        point = navigation.nearest(position, (cell for cell in cells if navigation.free(cell)))
        if point is None:
            raise Inapplicable(f"no standing space near {anchor!r} for {person.id!r}")
        position[:2] = point
        person.yaw_deg = degrees(atan2(support.at[1] - point[1], support.at[0] - point[0]))
    return position
