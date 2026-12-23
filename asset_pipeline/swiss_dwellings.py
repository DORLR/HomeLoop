"""Swiss Dwellings v3.0.0 apartments (CC BY 4.0, doi:10.5281/zenodo.7788422) as home plans."""
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from math import atan2, degrees

import numpy as np
from shapely import affinity, wkt
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split, unary_union

ROOM_KINDS = {
    "LIVING_ROOM": "living_room", "LIVING_DINING": "living_room", "DINING": "dining_room", "KITCHEN": "kitchen",
    "KITCHEN_DINING": "kitchen", "BEDROOM": "bedroom", "ROOM": "bedroom", "BATHROOM": "bathroom", "CORRIDOR": "hallway",
    "CORRIDORS_AND_HALLS": "hallway", "STOREROOM": "storeroom", "WINTERGARTEN": "winter_garden", "BALCONY": "balcony",
    "LOGGIA": "loggia", "TERRACE": "terrace", "GARDEN": "garden", "PATIO": "patio", "STUDIO": "office",
}
OUTDOORS = {"balcony", "loggia", "terrace", "garden", "patio", "porch"}
SLOT_KINDS = {"KITCHEN": "kitchen", "SINK": "sink", "TOILET": "toilet", "BATHTUB": "bathtub", "SHOWER": "shower",
              "WASHING_MACHINE": "washer", "BUILT_IN_FURNITURE": "wardrobe"}
OPENING_KINDS = {"DOOR": "door", "ENTRANCE_DOOR": "entrance", "WINDOW": "window"}
ATTRIBUTION = "Swiss Dwellings v3.0.0 (Standfest et al., 2022, doi:10.5281/zenodo.7788422), CC BY 4.0"
RAILING_M = 1.0
PORCH_M = (2.2, 1.8)
MERGE_GAP_M = 0.02
# A door and a window the source draws through each other leave this much reveal between them
DOOR_CLEAR_M = 0.05
# What is left of a window a door runs through is a window only if it is this wide
NARROWEST_M = 0.3
PROBE_M = (0.2, 0.4, 0.6)


@dataclass
class Wall:
    start: np.ndarray
    end: np.ndarray
    thickness: float
    height: float

    @property
    def length(self):
        return float(np.linalg.norm(self.end - self.start))

    @property
    def along(self):
        return (self.end - self.start) / self.length

    @property
    def across(self):
        return np.array([-self.along[1], self.along[0]])

    @property
    def shape(self):
        return self.reaching(0.0, 0.0)

    def reaching(self, back_m, ahead_m):
        return LineString([self.start - self.along * back_m, self.end + self.along * ahead_m]).buffer(self.thickness / 2, cap_style="flat")

    def position(self, point):
        return float(np.dot(np.asarray(point) - self.start, self.along))


@dataclass
class Room:
    kind: str
    shape: object
    ceiling_m: float | None
    shared: bool = False


@dataclass
class Opening:
    kind: str
    wall: Wall
    offset_m: float
    width_m: float
    sill_m: float
    height_m: float

    def point(self, along_m, across_m=0.0):
        return self.wall.start + self.wall.along * along_m + self.wall.across * across_m

    @property
    def centre(self):
        return self.point(self.offset_m + self.width_m / 2)


@dataclass
class Slot:
    kind: str
    shape: object


@dataclass
class Plan:
    source: str
    walls: list
    rooms: dict
    openings: list
    slots: list


def read(path, apartments):
    csv.field_size_limit(sys.maxsize)
    rows = defaultdict(list)
    with open(path) as file:
        for row in csv.DictReader(file):
            if row["apartment_id"] in apartments:
                rows[row["apartment_id"]].append(row)
    return rows


def plan(apartment, rows):
    items = attached([(row["entity_type"], row["entity_subtype"], wkt.loads(row["geometry"]), float(row["elevation"]), float(row["height"]))
                      for row in rows])
    floor_m = min(elevation for kind, _, _, elevation, _ in items if kind == "area")
    turn = dominant_angle([shape for _, subtype, shape, _, _ in items if subtype == "WALL"])
    items = [(kind, subtype, affinity.rotate(shape, -turn, origin=(0, 0)), elevation - floor_m, height) for kind, subtype, shape, elevation, height in items]
    low = np.min([shape.bounds[:2] for _, _, shape, _, _ in items], axis=0)
    items = [(kind, subtype, affinity.translate(shape, -low[0], -low[1]), elevation, height) for kind, subtype, shape, elevation, height in items]
    ceiling_m = max(height for kind, subtype, _, _, height in items if kind == "area" and subtype in ROOM_KINDS)
    walls = merged([wall for kind, subtype, shape, _, height in items if kind == "separator"
                    for wall in walls_of(shape, RAILING_M if subtype == "RAILING" else ceiling_m)])
    rooms = named([(ROOM_KINDS[subtype], subtype, shape.buffer(0).simplify(0.005)) for kind, subtype, shape, _, _ in items
                   if kind == "area" and subtype in ROOM_KINDS], ceiling_m)
    openings = separated(joined([opening_of(OPENING_KINDS[subtype], shape, elevation, height, walls) for kind, subtype, shape, elevation, height in items
                                 if kind == "opening"]))
    slots = [Slot(SLOT_KINDS[subtype], shape) for kind, subtype, shape, _, _ in items if kind == "feature" and subtype in SLOT_KINDS]
    rooms["porch"] = Room("porch", porch(entrance_of(openings, rooms), rooms, walls), ceiling_m, shared=True)
    return Plan(apartment, walls, rooms, openings, slots)


def attached(items):
    """What joins the entrance through areas and walls: a room the source places apart from the flat, such as a cellar, is not in it."""
    joined = unary_union([shape.buffer(MERGE_GAP_M) for kind, _, shape, _, _ in items if kind in ("area", "separator")])
    entrances = [shape for _, subtype, shape, _, _ in items if subtype == "ENTRANCE_DOOR"]
    home = max(getattr(joined, "geoms", [joined]), key=lambda part: (any(part.intersects(door) for door in entrances), part.area))
    return [item for item in items if item[2].intersects(home)]


def dominant_angle(shapes):
    angles, weights = [], []
    for shape in shapes:
        corners = np.array(shape.minimum_rotated_rectangle.exterior.coords[:3])
        for a, b in ((corners[0], corners[1]), (corners[1], corners[2])):
            angles.append(atan2(b[1] - a[1], b[0] - a[0]))
            weights.append(np.linalg.norm(b - a))
    mean = np.angle(np.sum(np.array(weights) * np.exp(4j * np.array(angles)))) / 4
    return degrees(mean)


def walls_of(shape, height):
    rectangle = shape.minimum_rotated_rectangle
    if shape.area >= 0.98 * rectangle.area:
        pieces = [(rectangle, rectangle.area)]
    else:
        pieces = [(piece.minimum_rotated_rectangle, piece.area) for piece in convex_parts(shape.simplify(0.005))]
    return [wall for rectangle, area in pieces if (wall := wall_of(rectangle, area, height))]


def convex_parts(shape):
    """Cut at a reflex corner along the shorter of its edges carried on, which crosses the wall rather than running down it."""
    if shape.area >= 0.99 * shape.convex_hull.area:
        return [shape]
    for cut in sorted(cuts(shape), key=lambda cut: cut.length):
        parts = [part for part in split(shape, cut).geoms if part.area > 1e-4]
        if len(parts) > 1:
            return [convex for part in parts for convex in convex_parts(part)]
    return [shape]


def cuts(shape):
    corners = np.array(shape.exterior.coords[:-1])
    inward = 1 if shape.exterior.is_ccw else -1
    for before, corner, after in zip(np.roll(corners, 1, axis=0), corners, np.roll(corners, -1, axis=0)):
        (ax, ay), (bx, by) = corner - before, after - corner
        if (ax * by - ay * bx) * inward < -1e-9:
            for direction in (corner - before, corner - after):
                direction = direction / np.linalg.norm(direction)
                crossing = LineString([corner, corner + direction * shape.length]).intersection(shape)
                span = next((part for part in getattr(crossing, "geoms", [crossing]) if part.distance(Point(corner)) < 1e-6), None)
                if span is not None and span.length > 1e-3:
                    yield LineString([corner, corner + direction * (span.length + 1e-3)])


def wall_of(rectangle, area, height):
    """A wall along the rectangle's long side, as thick as the area it stands for over its length."""
    corners = np.array(rectangle.exterior.coords[:4])
    sides = [corners[1] - corners[0], corners[2] - corners[1]]
    long, _ = sorted(range(2), key=lambda index: -np.linalg.norm(sides[index]))
    thickness = area / float(np.linalg.norm(sides[long]))
    if thickness < 0.01:
        return None
    middle = corners.mean(axis=0)
    half = sides[long] / 2
    return Wall(np.round(middle - half, 3), np.round(middle + half, 3), round(thickness, 3), height)


def merged(walls):
    groups = defaultdict(list)
    for wall in walls:
        if wall.along[0] < -1e-6 or (abs(wall.along[0]) <= 1e-6 and wall.along[1] < 0):
            wall = Wall(wall.end, wall.start, wall.thickness, wall.height)
        key = (round(degrees(atan2(wall.along[1], wall.along[0])) * 2) / 2, round(float(np.dot(wall.start, wall.across)), 2), round(wall.thickness, 2), wall.height)
        groups[key].append(wall)
    result = []
    for group in groups.values():
        axis = group[0].along
        group.sort(key=lambda wall: float(np.dot(wall.start, axis)))
        current = group[0]
        for wall in group[1:]:
            if np.dot(wall.start - current.end, axis) <= MERGE_GAP_M:
                if np.dot(wall.end - current.end, axis) > 0:
                    current = Wall(current.start, wall.end, current.thickness, current.height)
            else:
                result.append(current)
                current = wall
        result.append(current)
    return result


def named(areas, ceiling_m):
    """Rooms by kind, largest first; only a room the plan leaves generic becomes the living room or an office."""
    kinds = defaultdict(list)
    for kind, subtype, shape in areas:
        kinds[kind].append((shape, subtype))
    for shapes in kinds.values():
        shapes.sort(key=lambda each: -each[0].area)
    if not kinds["living_room"] and (plain := generic(kinds["bedroom"])):
        kinds["living_room"].append(kinds["bedroom"].pop(plain[0]))
    if len(kinds["bedroom"]) >= 3 and (plain := generic(kinds["bedroom"])):
        kinds["office"].append(kinds["bedroom"].pop(plain[-1]))
    rooms = {}
    for kind, shapes in kinds.items():
        for index, (shape, _) in enumerate(shapes):
            rooms[room_id(kind, index)] = Room(kind, shape, None if kind in OUTDOORS else ceiling_m)
    return rooms


def generic(rooms):
    return [index for index, (_, subtype) in enumerate(rooms) if subtype == "ROOM"]


def room_id(kind, index):
    if kind == "bedroom":
        return "primary_bedroom" if index == 0 else f"bedroom_{index + 1}"
    return kind if index == 0 else f"{kind}_{index + 1}"


def opening_of(kind, shape, elevation, height, walls):
    wall = max(walls, key=lambda wall: shape.intersection(wall.shape.buffer(0.01)).area)
    positions = [wall.position(point) for point in shape.exterior.coords]
    start, end = max(min(positions), 0.0), min(max(positions), wall.length)
    return Opening(kind, wall, round(start, 3), round(end - start, 3), round(max(elevation, 0.0), 3), round(height, 3))


def joined(openings):
    openings = sorted(openings, key=lambda opening: (*opening.wall.start, *opening.wall.end, opening.kind, opening.offset_m))
    result = [openings[0]]
    for opening in openings[1:]:
        last = result[-1]
        if opening.wall is last.wall and opening.kind == last.kind and opening.offset_m - (last.offset_m + last.width_m) <= MERGE_GAP_M:
            end = max(last.offset_m + last.width_m, opening.offset_m + opening.width_m)
            result[-1] = Opening(last.kind, last.wall, last.offset_m, round(end - last.offset_m, 3), min(last.sill_m, opening.sill_m), max(last.height_m, opening.height_m))
        else:
            result.append(opening)
    return result


def separated(openings):
    """A window a door runs through is the source drawing both in one wall: the door stands and the window keeps what is left of it."""
    doors = [opening for opening in openings if opening.kind != "window"]
    kept = []
    for opening in openings:
        if opening.kind != "window":
            kept.append(opening)
            continue
        spans = [(opening.offset_m, opening.offset_m + opening.width_m)]
        for door in doors:
            if door.wall is opening.wall:
                low, high = door.offset_m - DOOR_CLEAR_M, door.offset_m + door.width_m + DOOR_CLEAR_M
                spans = [part for start, end in spans for part in ((start, min(end, low)), (max(start, high), end))]
        kept += [replace(opening, offset_m=round(start, 3), width_m=round(end - start, 3))
                 for start, end in spans if end - start >= NARROWEST_M]
    return kept


def entrance_of(openings, rooms):
    """The entrance a resident uses: the one into a hallway, else the widest into the flat."""
    return max((opening for opening in openings if opening.kind == "entrance"), key=lambda opening: used(opening, rooms))


def used(opening, rooms):
    middle = opening.offset_m + opening.width_m / 2
    faced = {rooms[id].kind for side in (1, -1) for depth in PROBE_M
             if (id := room_at(rooms, opening.point(middle, side * (opening.wall.thickness / 2 + depth))))}
    return "hallway" in faced, bool(faced), opening.width_m


def porch(entrance, rooms, walls):
    wall = entrance.wall
    outward = -1.0 if room_at(rooms, entrance.point(entrance.offset_m + entrance.width_m / 2, wall.thickness / 2 + 0.2)) else 1.0
    width, depth = PORCH_M
    middle = entrance.offset_m + entrance.width_m / 2
    corners = [entrance.point(middle + along, outward * across) for along, across in
               ((-width / 2, wall.thickness / 2), (width / 2, wall.thickness / 2), (width / 2, wall.thickness / 2 + depth), (-width / 2, wall.thickness / 2 + depth))]
    blocked = unary_union([room.shape for room in rooms.values()] + [wall.shape for wall in walls])
    area = Polygon(corners).difference(blocked.buffer(0.01))
    return max(getattr(area, "geoms", [area]), key=lambda part: part.area)


def room_at(rooms, point):
    return next((id for id, room in rooms.items() if room.shape.contains(Point(point))), None)
