import math
from functools import partial
from importlib import import_module

import numpy as np
from pxr import Usd, UsdGeom
from scipy.ndimage import binary_closing
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from homeloop.errors import Inapplicable, SkillFailed
from homeloop.sim.entities.ambient import Climate
from homeloop.sim.entities.articulation import Articulated
from homeloop.sim.entities.camera import Camera
from homeloop.sim.entities.devices.climate import Thermostat
from homeloop.sim.entities.furniture import Furniture, Prop
from homeloop.sim.entities.objects import Rigid
from homeloop.sim.entities.openings import Door, WallOpening
from homeloop.sim.entities.people.person import Person
from homeloop.sim.entities.robot.mobile_manipulator import MobileManipulator
from homeloop.sim.navigation import CELL_M, EDGE_M, Band, Navigation
from homeloop.sim.stage import bbox_cache, box_of, build_stage, dwelling, edge_distance, inside, oriented, rings, surface_m, surfaces, wall_solids, world_corners

DT = 1 / 30
RESTING_M = 0.03
# How finely a surface is stepped across looking for a clear place to set something down
STEP_M = 0.05
AGENT_MARGIN_M = 0.1
# How far off a floor's edge a thing fixed to the wall behind it can stand
AGAINST_M = 0.25


class Home:
    def __init__(self, episode_config, stage):
        self.rooms = episode_config["rooms"]
        self.entities = {id: create(id, fields) for id, fields in episode_config["entities"].items()}
        for entry in episode_config["timeline"]:
            for id, fields in entry["set"].items():
                if isinstance(self.entities[id], Person) and "activity" in fields:
                    self.entities[id].prepare_activity(fields["activity"])
        self.outdoor_c = episode_config["outdoor_c"]
        hours, minutes = episode_config["clock"].split(":")
        self.start_s = int(hours) * 3600 + int(minutes) * 60
        self.time = 0.0
        self.end_time = math.inf
        self.listeners = []
        self.observers = []
        self.tracer = None
        self.due = []
        for entry in episode_config["timeline"]:
            self.at(entry["at_s"], partial(self.apply, entry))
        self.robot = next(entity for entity in self.entities.values() if isinstance(entity, MobileManipulator))
        self.walls = episode_config["walls"]
        openings = self.openings()
        cuts = {id: [] for id in self.walls}
        for entity in openings:
            cuts[entity.wall].append(entity.opening())
        self.stage = build_stage(stage, episode_config["ground"], self.walls, self.rooms, cuts, episode_config["roofs"], episode_config["paint"])
        furniture = [entity for entity in self.entities.values() if isinstance(entity, Furniture)]
        self.wall_solids = wall_solids(self.walls, cuts)
        walked = wall_solids(self.walls, {id: [entity.opening() for entity in openings if entity.wall == id and entity.label != "window"]
                                          for id in self.walls})
        corners = [corner for room in self.rooms.values() for corner in room["outline"]]
        outdoors = [rings(room) for room in self.rooms.values() if not dwelling(room)]
        # the grid grows piece by piece: a piece placed on another needs to know where the robot stands to reach it
        self.navigation = Navigation(corners, walked, self.robot.footprint(), outdoors)
        for entity in furniture:
            entity.spawn(self)
            self.navigation = self.navigation.around([entity.body()], 0.0)
        for entity in openings:
            entity.spawn(self)
        for entity in self.entities.values():
            if entity not in furniture + openings:
                entity.spawn(self)

    def advance(self, seconds, until=lambda: False):
        for _ in range(round(min(seconds, self.end_time - self.time) / DT)):
            self.step()
            if until():
                return True
        return until()

    def step(self):
        from homeloop.sim.app import app

        while self.due and self.due[0][0] <= self.time:
            self.due.pop(0)[1]()
        for entity in self.entities.values():
            entity.step(self, DT)
        app.update()
        self.time += DT
        for observe in self.observers:
            observe(self)

    def at(self, seconds, action):
        self.due.append((seconds, action))
        self.due.sort(key=lambda entry: entry[0])

    def apply(self, entry):
        before = {id: {field: getattr(self.entities[id], field) for field in fields} for id, fields in entry["set"].items()}
        self.edit(entry["set"])
        if "for_s" in entry:
            self.at(self.time + entry["for_s"], partial(self.edit, before))

    def edit(self, changes):
        for id, fields in changes.items():
            self.entities[id].edit(**fields)
            if "at" in fields and isinstance(self.entities[id], Rigid):
                self.entities[id].rest(self)
        if self.tracer:
            self.tracer("environment_edit", changes=changes)

    def notify(self, entity, type, **data):
        for entity_class, listener in self.listeners:
            if isinstance(entity, entity_class):
                listener(entity, type, data)

    def find(self, id, kind):
        if not isinstance(self.entities.get(id), kind):
            raise SkillFailed(f"no {kind.__name__.lower()} {id!r}")
        return self.entities[id]

    def people(self):
        return [entity for entity in self.entities.values() if isinstance(entity, Person)]

    def doors(self):
        return [entity for entity in self.entities.values() if isinstance(entity, Door)]

    def openings(self):
        return [entity for entity in self.entities.values() if isinstance(entity, WallOpening)]

    def thermostats(self):
        return [entity for entity in self.entities.values() if isinstance(entity, Thermostat)]

    def aired(self):
        return {self.room_of(opening) for opening in self.openings() if opening.ajar and not self.indoors(opening.outside)}

    def held(self, opening):
        return any(entity.holds(opening) for entity in self.entities.values())

    def layout(self, mover, unlocked=(), radius_m=None):
        """What stands in a mover's way; a person passing side-on is sized by radius_m rather than how wide they stand."""
        if mover is self.robot:
            return self.navigation.around(self.things(unlocked), 0.0)
        fitted = self.navigation.sized(mover.radius_m if radius_m is None else radius_m, mover.at[2] + mover.height_m)
        return fitted.around(self.things(unlocked), 0.0)

    def occupancy(self, mover, unlocked=(), radius_m=None):
        return self.layout(mover, unlocked, radius_m).around(self.others(mover), AGENT_MARGIN_M)

    def others(self, mover):
        if mover is self.robot:
            return [person.body() for person in self.people() if person.present()]
        return [self.solid(self.robot)]

    def things(self, unlocked=()):
        carried = [self.robot.held] + [person.carrying.object for person in self.people() if person.carrying]
        passable = [door for door in self.doors() if door in unlocked or not (door.open or self.held(door))]
        loose = [self.solid(entity) for entity in self.entities.values() if isinstance(entity, Rigid) and entity not in carried]
        swung = [box for entity in self.entities.values() if isinstance(entity, Articulated) and entity not in passable
                 for joint in entity.joints for box in joint.boxes(joint.target(joint.open))]
        return loose + swung

    def obstructions(self, thing):
        """Everything a line of sight to a thing can meet: walls, what stands in the home, and the people in it."""
        others = [entity for entity in self.entities.values()
                  if entity not in (thing, self.robot, self.robot.held) and entity.prim is not None]
        return (self.wall_solids
                + [entity.body() if isinstance(entity, Furniture) else self.solid(entity) for entity in others if isinstance(entity, (Prop, Rigid))]
                + [box for entity in others if isinstance(entity, Articulated) for joint in entity.joints for box in joint.boxes(joint.position)]
                + [person.body() for person in self.people() if person is not thing and person.present()])

    def touches(self, point, margin_m):
        """Whether a wall, a person, or the drawn surface of anything else but the robot and what it holds lies within margin_m of a point."""
        boxes = self.wall_solids + [person.body() for person in self.people() if person.present()]
        near = [entity for entity in self.entities.values()
                if entity not in (self.robot, self.robot.held) and entity.prim is not None and isinstance(entity, (Prop, Rigid, Articulated))
                and self.solid(entity).within(point, margin_m)]
        return any(box.within(point, margin_m) for box in boxes) or any(surface_m(surfaces(entity.prim), point) <= margin_m for entity in near)

    def climate(self):
        return next(entity for entity in self.entities.values() if isinstance(entity, Climate))

    def place(self, at, thing=None):
        if isinstance(at, dict):
            (relation, target), = at.items()
            entity = self.entities[target]
            box = self.receptacle(entity, relation == "in")
            return self.settled(box, thing, box.GetMidpoint() if relation == "in" else self.reached_from(entity, box), target)
        if not isinstance(at, str):
            return tuple(at)
        if at in self.rooms:
            fitted = self.navigation.sized(thing.radius_m, thing.height_m) if isinstance(thing, Person) else self.navigation
            spot = self.spot_in(at, fitted.largest_region(self.cells_in(at)), fitted)
            if spot is None:
                raise Inapplicable(f"nothing of that size fits in the {at}")
            return (*spot, 0.0)
        entity = self.entities[at]
        if entity.prim is None:
            return tuple(entity.at)
        box = self.receptacle(entity)
        if thing is not None and not isinstance(thing, Person) and isinstance(entity, Furniture):
            return self.settled(box, thing, self.reached_from(entity, box), at)
        x, y, _ = box.GetMidpoint()
        return (x, y, box.GetMax()[2])

    def reached_from(self, entity, surface):
        """The spot nearest a surface the robot can stand on, so what is put there can be picked up again."""
        room = self.room_of(entity)
        standing = [self.navigation.point(cell) for cell in self.cells_in(room)
                    if self.navigation.free(cell) and not self.navigation.turning[cell]]
        return min(standing, key=lambda point: distance_to(surface, point), default=np.mean(self.rooms[room]["outline"], axis=0))

    def settled(self, surface, thing, near, name):
        """Where a thing comes to rest, laid across the surface when that is the only way round it fits."""
        spot, turned = self.spot_on(surface, thing, near)
        if spot is None:
            size = self.bounds(thing).GetSize()
            raise Inapplicable(f"the {name} is smaller than the {size[0]:.2f} by {size[1]:.2f} m put on it")
        if turned:
            thing.yaw_deg = (thing.yaw_deg + 90) % 360
        return spot

    def spot_on(self, surface, thing, near):
        """The clearest spot nearest where a thing is wanted, and whether it had to be turned a quarter to fit."""
        size = self.bounds(thing).GetSize() / 2
        for turned, half in ((False, size), (True, (size[1], size[0], size[2]))):
            spot = self.laid_on(surface, half, near)
            if spot is not None:
                return spot, turned
        return None, False

    def footprint(self, thing, yaw_deg):
        """The half-sizes a thing covers standing upright at a heading, measured at the origin and put back."""
        pose = thing.transform.Get()
        thing.yaw_deg = yaw_deg
        thing.move((0.0, 0.0, 0.0))
        try:
            return self.bounds(thing).GetSize() / 2
        finally:
            thing.place(pose)

    def laid_on(self, surface, half, near):
        """Where a thing of these half-sizes goes on a surface, or nothing when the surface is smaller than it."""
        low, high, middle = surface.GetMin(), surface.GetMax(), surface.GetMidpoint()
        fit = lambda point: tuple(min(max(point[axis], min(low[axis] + half[axis], middle[axis])),
                                      max(high[axis] - half[axis], middle[axis])) for axis in (0, 1))
        spots = {fit(point) for point in self.across(surface, half)}
        if not spots:
            return None
        taken = list(self.standing_on(surface, high[2] + 2 * half[2]))
        free = [spot for spot in spots if not any(overlapping(spot, half, box) for box in taken)]
        wanted = fit(near)
        spot = min(free or spots, key=lambda spot: math.hypot(spot[0] - wanted[0], spot[1] - wanted[1]))
        under = [box.GetMax()[2] for box in taken if overlapping(spot, half, box)]
        return spot + (max([high[2], *under]),)

    def across(self, surface, half):
        """Places a thing of that size sits on a surface, stepped across it."""
        low, high = surface.GetMin(), surface.GetMax()
        for axis in (0, 1):
            if high[axis] - low[axis] < 2 * half[axis]:
                return
        for x in np.arange(low[0] + half[0], high[0] - half[0] + STEP_M, STEP_M):
            for y in np.arange(low[1] + half[1], high[1] - half[1] + STEP_M, STEP_M):
                yield (x, y)

    def standing_on(self, surface, below):
        """What already stands on a surface low enough to be in the way, part by part: a lampshade is not its base."""
        top = surface.GetMax()[2]
        cache = bbox_cache()
        for entity in self.entities.values():
            if entity.prim is None or entity in (self.robot, self.robot.held) or not isinstance(entity.at, (list, tuple)) or abs(entity.at[2] - top) > RESTING_M:
                continue
            if not crosses(self.bounds(entity), surface):
                continue
            for part in Usd.PrimRange(entity.prim, Usd.TraverseInstanceProxies()):
                if not part.IsA(UsdGeom.Gprim):
                    continue
                box = cache.ComputeWorldBound(part).ComputeAlignedRange()
                if not box.IsEmpty() and box.GetMin()[2] < below and crosses(box, surface):
                    yield box

    def cells_in(self, room):
        outline = self.rooms[room]["outline"]
        (r0, c0), (r1, c1) = self.navigation.cell(np.min(outline, axis=0)), self.navigation.cell(np.max(outline, axis=0))
        cells = {(row, column) for row in range(r0, r1 + 1) for column in range(c0, c1 + 1)}
        return {cell for cell in cells if inside(self.navigation.point(cell), self.rooms[room])}

    def airways(self, room, passing):
        """How far each cell of the home's air lies from a room's floor, and the floor cell it is nearest, by way of doorways, open doors and open sides."""
        cuts = {id: [opening.opening() for opening in passing if opening.wall == id] for id in self.walls}
        corners = [corner for each in self.rooms.values() for corner in each["outline"]]
        # a band at the floor takes the pieces that stand on it: air passes under a lintel and through every cut to the floor
        grid = Navigation(corners, wall_solids(self.walls, cuts), [Band(0.0, EDGE_M, *[CELL_M / 2] * 4)], [])
        gaps = [[opening.centre + opening.along * along * opening.size[1] / 2 + opening.inward * across * opening.depth / 2
                 for along, across in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for opening in passing]
        air = binary_closing(grid.covered([rings(each) for each in self.rooms.values() if dwelling(each)] + [[gap] for gap in gaps])) & ~grid.blocked
        cells = np.arange(air.size).reshape(air.shape)
        starts, ends, lengths = [], [], []
        for step in ((0, 1), (1, 0), (1, 1), (1, -1)):
            joined = air & np.roll(air, -step[0], axis=0) & np.roll(air, -step[1], axis=1) & np.roll(air, (-step[0], -step[1]), axis=(0, 1))
            starts.append(cells[joined])
            ends.append(np.roll(cells, (-step[0], -step[1]), axis=(0, 1))[joined])
            lengths.append(np.full(len(starts[-1]), math.hypot(*step) * CELL_M))
        graph = coo_matrix((np.concatenate(lengths), (np.concatenate(starts), np.concatenate(ends))), shape=(air.size, air.size)).tocsr()
        floor = cells[air & grid.covered([rings(self.rooms[room])])]
        distance, _, exits = dijkstra(graph, directed=False, indices=floor, min_only=True, return_predecessors=True)
        return grid, distance, exits

    def spot_in(self, room, cells, navigation):
        in_room = [cell for cell in cells if inside(navigation.point(cell), self.rooms[room])]
        return navigation.nearest(np.mean(self.rooms[room]["outline"], axis=0), in_room)

    def solid(self, entity):
        bound = bbox_cache().ComputeWorldBound(entity.prim)
        return oriented(world_corners(bound), bound.GetMatrix())

    def bounds(self, entity):
        return box_of(entity.prim)

    def receptacle(self, entity, into=False, part=None):
        if into:
            cavity = self.cavity(entity, part)
            if cavity is None:
                raise SkillFailed(f"nothing goes into the {entity.label}")
            return cavity
        declared = guide(entity.prim, "surface")
        return box_of(declared, ["guide"]) if declared else self.bounds(entity)

    def cavity(self, entity, part=None):
        """The space inside a moving part, or inside the body itself when part is None."""
        parts = entity.joints if isinstance(entity, Articulated) else []
        declared = guide(part.prims[0], "inside") if part else guide(entity.prim, "inside", [prim for joint in parts for prim in joint.prims])
        return box_of(declared, ["guide"]) if declared else None

    def cavities(self, entity):
        parts = entity.joints if isinstance(entity, Articulated) else []
        return [cavity for part in [None, *parts] for cavity in [self.cavity(entity, part)] if cavity]

    def riding(self, entity, part):
        cavity = self.cavity(entity, part)
        return [thing for thing in self.entities.values() if isinstance(thing, Rigid) and self.within(thing, cavity, entity)] if cavity else []

    def resting(self, entity, receptacle):
        thing = self.bounds(entity)
        x, y, _ = thing.GetMidpoint()
        over = receptacle.GetMin()[0] <= x <= receptacle.GetMax()[0] and receptacle.GetMin()[1] <= y <= receptacle.GetMax()[1]
        level = receptacle.GetMin()[2] <= thing.GetMin()[2] <= receptacle.GetMax()[2] + RESTING_M
        return self.robot.held is not entity and over and level

    def contained(self, entity, container):
        return any(self.within(entity, cavity, container) for cavity in self.cavities(container))

    def within(self, entity, inside, container):
        """Whether a thing sits in a cavity, on its floor or on what already fills it, below the container's rim."""
        thing = self.bounds(entity)
        x, y, _ = thing.GetMidpoint()
        over = inside.GetMin()[0] <= x <= inside.GetMax()[0] and inside.GetMin()[1] <= y <= inside.GetMax()[1]
        below_rim = inside.GetMin()[2] <= thing.GetMin()[2] <= self.bounds(container).GetMax()[2]
        return self.robot.held is not entity and over and below_rim

    def distance(self, entity, point):
        return distance_to(self.bounds(entity), point)

    def indoors(self, point):
        """Inside the dwelling: on one of its floors, or in a wall with no other floor against it, as a doorway between two rooms is."""
        on = [room for room in self.rooms.values() if inside(point, room)]
        against = on or [room for room in self.rooms.values() if edge_distance(point, room) <= AGAINST_M]
        return bool(against) and all(dwelling(room) for room in against)

    def room_of(self, entity):
        return self.room_at(entity.at)

    def room_at(self, point):
        """The room a point is in, or the one whose floor it is against: a wall's fittings stand off the floor's edge."""
        here = next((id for id, room in self.rooms.items() if inside(point, room)), None)
        if here:
            return here
        near = min(self.rooms, key=lambda id: off_floor(point, self.rooms[id]), default=None)
        return near if near and off_floor(point, self.rooms[near]) <= AGAINST_M else None

    def open_feeds(self, kind, resolution=None):
        """Feeds of every debug camera; kind names their render products apart from another viewer's of the same cameras."""
        cameras = [entity for entity in self.entities.values() if isinstance(entity, Camera) and "debug" in entity.feeds]
        return {"house": [camera.open_feed(kind, resolution) for camera in cameras], "robot": self.robot.open_feeds(kind, resolution)}

    def close(self):
        for entity in self.entities.values():
            entity.close()

    def hour(self):
        return (self.start_s + self.time) / 3600 % 24

    def clock(self):
        hours, seconds = divmod(int(self.start_s + self.time) % 86400, 3600)
        return f"{hours:02}:{seconds // 60:02}:{seconds % 60:02}"


def create(id, fields):
    fields = dict(fields)
    module, name = fields.pop("class").rsplit(".", 1)
    package = f"homeloop.sim.entities.{module}"
    return getattr(import_module(package), name)(id=id, **fields)


def distance_to(box, point):
    nearest = [min(max(value, low), high) for value, low, high in zip(point, box.GetMin(), box.GetMax())]
    return math.dist(point, nearest)


def crosses(box, surface):
    return all(box.GetMin()[axis] < surface.GetMax()[axis] and box.GetMax()[axis] > surface.GetMin()[axis] for axis in (0, 1))


def overlapping(spot, half, box):
    """Whether a thing of that size at that spot would stand inside something already there."""
    return all(abs(spot[axis] - box.GetMidpoint()[axis]) < half[axis] + box.GetSize()[axis] / 2 for axis in (0, 1))


def off_floor(point, room):
    """How far a point lies outside a room's floor, and zero on it."""
    return 0.0 if inside(point, room) else edge_distance(point, room)


def guide(prim, name, skip=()):
    prims = iter(Usd.PrimRange(prim))
    for each in prims:
        if each in skip:
            prims.PruneChildren()
        elif each.GetName() == name and UsdGeom.Imageable(each).GetPurposeAttr().Get() == UsdGeom.Tokens.guide:
            return each
    return None
