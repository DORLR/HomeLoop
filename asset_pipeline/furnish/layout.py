"""A home being furnished: what is placed, what must stay clear, and where a piece can stand."""
from collections import Counter
from dataclasses import dataclass
from random import Random

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, box
from shapely.ops import polylabel, unary_union

from catalog_types import Part
from furnish.reach import GRID_M, cut_off, unreachable
from furnish.roles import HUNG, NEEDS, ROLES, STOUT, VARIANTS, stout, upright, within
from furnish.shapes import direction, edges, longest, parts, turn
from homeloop.sim.stage import grown
from swiss_dwellings import OUTDOORS, Opening

STEP_M = 0.05
GAP_M = 0.02
PASSAGE_M = 0.9
# How far inside the wall behind it a source draws a room's floor
BACKED_M = 0.1
# A gap in a room's boundary narrower than a doorway is a jog in the drawing, not a way in
DOORWAY_M = 0.6
FRONT_M = 0.6
THRESHOLD_M = 0.6
SILL_SLACK_M = 0.2
POOL_TRIES = 12
AHEAD_M = 2.0


@dataclass
class Placed:
    type: str
    at: tuple
    yaw_deg: float


@dataclass
class Doorway:
    opening: Opening
    offset: float
    width: float
    hinge: str
    sides: dict


class Layout:
    def __init__(self, plan, catalog, robot_radius_m, seed=0):
        self.plan = plan
        self.catalog = catalog
        self.robot_radius_m = robot_radius_m
        self.rng = Random(f"{plan.source}:{seed}" if seed else plan.source)
        self.walls = {f"wall_{index}": wall for index, wall in enumerate(plan.walls)}
        ends = grown({id: {"from": wall.start, "to": wall.end, "thickness": wall.thickness} for id, wall in self.walls.items()})
        self.wall_shapes = unary_union([wall.reaching(*ends[id]) for id, wall in self.walls.items()])
        self.floor = unary_union([room.shape for room in plan.rooms.values()])
        self.entities = {}
        self.placed = {}
        self.solid = []
        self.keepout = []
        self.reserved = []
        self.used = Counter()
        self.windows = []
        self.glazing = []
        self.passages = []
        self.doorways = []
        self.thresholds = []
        self.walkways = []
        self.swings = []
        self.leaves = []
        self.grid = None
        self.grids = None
        self.backing = self.wall_shapes.buffer(BACKED_M)
        self.standing = self.floor.buffer(GAP_M).difference(self.wall_shapes)
        self.keepout += [self.passage(id) for id in plan.rooms]

    def add(self, id, type=None, **fields):
        while id in self.entities:
            id = bumped(id)
        self.entities[id] = {**({"type": type.type, "asset": type.asset} if isinstance(type, Part) else {"type": type} if type else {}), **fields}
        return id

    def put(self, id, type, at, yaw_deg, solid=True, **fields):
        at, yaw = tuple(round(float(value), 3) for value in at), turn(yaw_deg)
        id = self.add(id, type=type, at=list(at), **({"yaw_deg": yaw} if yaw else {}), **fields)
        self.placed[id] = Placed(type, at, yaw)
        self.used[type] += 1
        if solid:
            self.solid.append(self.footprint(type, at, yaw))
        return id

    def footprint(self, type, at, yaw_deg, front_m=0.0):
        return affinity.translate(self.outline(type, yaw_deg, front_m), at[0], at[1])

    def outline(self, type, yaw_deg, front_m=0.0):
        """A piece's footprint, or the floor in front of it, turned about the piece's origin."""
        (x0, y0), (x1, y1) = self.catalog.bounds(type)
        rectangle = box(x1, y0, x1 + front_m, y1) if front_m else box(x0, y0, x1, y1)
        return affinity.rotate(rectangle, yaw_deg, origin=(0, 0))

    def free(self, shape, room):
        if not shape.within(self.plan.rooms[room].shape.buffer(0.03)) or shape.intersects(unary_union(self.solid + self.keepout + self.reserved)):
            return False
        return self.passable(shape)

    def against(self, room, type, score, front_m=FRONT_M, height_m=0.0, top_m=None):
        (x0, y0), (x1, y1) = self.catalog.bounds(type)
        width = y1 - y0
        top = height_m + (self.catalog.top(type) if top_m is None else top_m)
        blocked = unary_union(self.solid + self.keepout + self.reserved + [shape for shape, sill in self.windows if sill < top - SILL_SLACK_M])
        solid, walkways = unary_union(self.solid), unary_union(self.walkways)
        inside = self.plan.rooms[room].shape.buffer(0.03)
        candidates = []
        for edge in edges(self.plan.rooms[room].shape):
            body, ahead = self.outline(type, edge.yaw_deg), self.outline(type, edge.yaw_deg, front_m)
            for s in np.arange(0.0, edge.length - width + 1e-6, STEP_M):
                at = (*edge.point(s + y1, GAP_M - x0), height_m)
                shape, front = affinity.translate(body, at[0], at[1]), affinity.translate(ahead, at[0], at[1])
                backed = edge.part(s, width).within(self.backing)
                if backed and shape.within(inside) and front.within(self.standing) and not shape.intersects(blocked) and not front.intersects(solid):
                    candidates.append((shape.intersects(walkways), score(edge, s, width), at, edge.yaw_deg, shape))
        candidates.sort(key=lambda candidate: candidate[:2])
        for _, _, at, yaw, shape in candidates:
            if self.passable(shape):
                return self.snug(type, at, yaw), yaw
        return None

    def snug(self, type, at, yaw_deg, reach_m=0.45):
        """Slide a piece back until the wall behind it stops it: a floor is drawn inside the walls it stands in."""
        back = -direction(yaw_deg)
        for step in np.arange(GAP_M, reach_m, GAP_M):
            moved = (at[0] + back[0] * step, at[1] + back[1] * step, at[2])
            if self.footprint(type, moved, yaw_deg).intersects(self.wall_shapes):
                step -= GAP_M
                return (at[0] + back[0] * step, at[1] + back[1] * step, at[2])
        return at

    def ways_in(self, room):
        """The stretches of a room's boundary someone walks through: a doorway wide, no wall behind, floor beyond."""
        shape = self.plan.rooms[room].shape
        beyond = self.floor.difference(shape).buffer(GAP_M)
        return [part for part in parts(shape.exterior.difference(self.backing))
                if part.length >= DOORWAY_M and part.intersects(beyond)]

    def passage(self, room):
        """The floor inside a room's ways in that stays clear."""
        shape = self.plan.rooms[room].shape
        return unary_union([way.buffer(PASSAGE_M, cap_style=2) for way in self.ways_in(room)]).intersection(shape)

    def passable(self, shape):
        """A piece may not shut the robot out of a room with every door open, nor be the one that cuts most of a room off from its way in."""
        before, opened = self.standing_grids()
        if set(unreachable(self, opened.adding(shape))) - set(unreachable(self, opened)):
            return False
        after = before.adding(shape)
        near = shape.buffer(self.robot_radius_m + GRID_M)
        return not any(cut_off(self, after, id) and not cut_off(self, before, id)
                       for id, room in self.plan.rooms.items() if room.shape.intersects(near))

    def standing_grids(self):
        """The grid round the pieces standing now, and the same with every door's leaf open; rebuilt when the pieces change."""
        if self.grids is None or self.grids[0] != self.solid:
            self.grids = list(self.solid), self.grid.among(self.solid), self.grid.among(self.solid, self.leaves)
        return self.grids[1:]

    def middle(self, room, type, clearance_m):
        """Spots clear of the walls that leave the room passable, nearest its middle first."""
        shape = self.plan.rooms[room].shape
        centre = polylabel(shape, 0.05)
        yaw = longest(shape).yaw_deg
        solid, doorways, soft = unary_union(self.solid + self.reserved), unary_union(self.passages + self.swings), unary_union(self.keepout + self.walkways)
        x0, y0, x1, y1 = shape.bounds
        candidates = []
        outlines = {yaw_deg: self.outline(type, yaw_deg) for yaw_deg in (yaw, yaw + 90)}
        for spot in ((x, y) for x in np.arange(x0, x1, 0.1) for y in np.arange(y0, y1, 0.1)):
            for yaw_deg, outline in outlines.items():
                footprint = affinity.translate(outline, *spot)
                if (footprint.within(shape) and (area := footprint.buffer(clearance_m)).within(self.standing)
                        and not area.intersects(solid) and not footprint.intersects(doorways)):
                    candidates.append((footprint.intersects(soft), Point(spot).distance(centre), (*spot, 0.0), yaw_deg, area))
        candidates.sort(key=lambda candidate: candidate[:2])
        for _, _, at, yaw_deg, area in candidates:
            if self.passable(area):
                yield at, yaw_deg

    def shuffled(self, role):
        """A bounded draw from the role's pool, least used first."""
        pool = self.pool(role)
        drawn = self.rng.sample(pool, min(POOL_TRIES, len(pool)))
        return sorted(drawn, key=lambda type: self.used[type])

    def in_doorway(self, shape):
        return shape.intersects(unary_union(self.passages + self.swings))

    def in_threshold(self, shape):
        """Where someone steps through a way in: a door's swing, and the threshold either side of any opening."""
        return shape.intersects(unary_union(self.thresholds + self.swings))

    def surface(self, kinds):
        """A surface kind, then a material of it, so a source's material count does not weight the kind."""
        return self.rng.choice(self.catalog.floors[self.rng.choice(kinds)])

    def pool(self, role):
        """A role's curated types plus every imported asset that measures up to it, cached on the catalog."""
        if role not in self.catalog.pools:
            labels, across, up, deep = ROLES[role]
            needs = NEEDS.get(role)
            curated = [type for type in VARIANTS[role] if not needs or self.catalog.entries[type].get(needs)]
            self.catalog.pools[role] = curated + sorted(
                name for name, entry in self.catalog.entries.items()
                if entry.get("label") in labels and name not in self.catalog.unfit and within(entry.get("size_m"), across, up, deep)
                and (not needs or entry.get(needs)) and (role not in STOUT or stout(entry["size_m"])) and (role not in HUNG or upright(entry["size_m"])))
        return self.catalog.pools[role]

    def fit(self, role, attempt):
        return next(((type, found) for type in self.shuffled(role) if (found := attempt(type))), (None, None))

    def room_of(self, point):
        return next((id for id, room in self.plan.rooms.items() if room.shape.contains(Point(point))), None)

    def indoors(self, room):
        return self.plan.rooms[room].kind not in OUTDOORS


def open_ahead(layout, side):
    """How far the floor runs straight out from the middle of a side, up to AHEAD_M."""
    start = side.point(side.length / 2, 0.05)
    ray = LineString([start, start + side.inward * AHEAD_M])
    beyond = ray.difference(layout.floor)
    return AHEAD_M if beyond.is_empty else Point(start).distance(beyond)


def bumped(id):
    stem, _, number = id.rpartition("_")
    return f"{stem}_{int(number) + 1}" if number.isdigit() else f"{id}_2"


def flush(layout, type, edge, s):
    (x0, y0), (x1, y1) = layout.catalog.bounds(type)
    return (*edge.point(s + y1, GAP_M - x0), 0.0), edge.yaw_deg


def wall_id(layout, wall):
    return next(id for id, each in layout.walls.items() if each is wall)
