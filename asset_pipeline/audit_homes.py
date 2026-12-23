"""Audit every generated home for mistakes a person would see or an episode would trip on.

audit_homes.py [--corpus DIR] [--limit N] [--jobs N] [--output audit.json]

Furniture into a wall or facing one, pieces through each other, a doorway or a door's swing
blocked, a room whose furniture cuts most of it off from its door, a window in a wall no room stands behind,
a wall item across a window or a door, a switch or thermostat off the wall it names, a light switch behind a wardrobe, a smoke sensor
within 300 mm of a light, a thing resting on nothing, and what a home cannot do without: a
fridge, a cooker, a sink, a toilet, a basin, a shower, a bed in each bedroom, somewhere to keep
clothes, a table to eat at, a light, a switch and a camera in every room, and bathroom cameras
that feed only the debug view. Prints each check's count with examples and writes every home's
findings.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import atan2, cos, pi, sin
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ruamel.yaml import YAML
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from catalog_types import Catalog, Part
from furnish.cameras import OCCLUDING_M, bulk, frame, sight
from furnish.devices import COOKING_CLEAR_M, SMOKE_CLEAR_M
from furnish.reach import ROBOT_RADIUS_M
from furnish.shapes import floor
from swiss_dwellings import RAILING_M

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / "assets" / "materials"
# A switch is hidden when tall furniture stands against it, not when it stands beside it
SWITCH_CLEAR_M = 0.05
# How far off a floor's edge a thing fixed to the wall behind it can stand
AGAINST_M = 0.25
# How far a thing hung on a wall may stand from it
HUNG_CLEAR_M = 0.2
# A camera earns its place by seeing this much of the room it watches
CAMERA_SEES = 0.3
# How far off a wall face the sim steps when it asks which side a room is on
SWING_STEP_M = 0.3
# Less standing room than this, a robot-sized patch, is a nook rather than somewhere to go
NOOK_M2 = 0.1
# A roofless room's camera is fixed to a wall, so it stands no farther from one than its bracket
CAMERA_ON_WALL_M = 0.3
LEAF_M = 0.04
# Homes write positions to the millimetre
ROUNDING_M = 0.001
# What keeps a home out of the corpus: a piece furnishing placed wrongly, or something every flat has that it left out.
# A home with no dining table, wardrobe or sofa stays; a small flat often has no room for one.
DISQUALIFYING = {
    "into a wall or outside", "facing a wall", "floor clash", "door swing blocked", "doorway blocked",
    "room mostly cut off from its door", "window opens into no room", "wall item over an opening",
    "door swings into a room it does not border", "an open door cuts its room in two",
    "wall items in the same place",
    "wall item at odd height", "wall item off its wall", "resting on nothing", "footprint unreadable",
    "switch behind furniture", "wall device off its wall", "smoke sensor at a light", "smoke sensor by the range", "kitchen without fridge",
    "kitchen without cooker", "kitchen without sink", "home without toilet", "home without basin",
    "home without shower or bath", "bathroom with no fixture", "bedroom without bed", "room without light",
    "room without switch", "room without camera", "bathroom camera not debug-only", "robot start not a room",
    "type not in catalog", "asset file missing", "material missing", "door unreadable",
    "plug switches nothing",
}
# What hangs on a wall rather than standing on something, and what of it may cover a window
HUNG = {"painting", "mirror", "tv", "clock", "towel_rack", "towel_ring", "towel_holder", "range_hood"}
# Fittings a home screws to a wall, which stand above the floor with nothing under them
FIXED = {"sink", "basin", "washbasin", "shelf"}
COVERS = {"curtain", "blinds"}
# What a washroom counts as somewhere to wash your hands
BASINS = {"vanity", "sink", "sink_cabinet", "basin"}
CHAIRS = {"chair", "stool", "ottoman", "armchair"}
TABLES = {"table", "desk", "dining_table", "coffee_table", "kitchen_island", "counter"}
catalog = None


def start():
    global catalog
    catalog = Catalog()


def parts(shape):
    return [part for part in getattr(shape, "geoms", [shape]) if not part.is_empty]


def part(fields):
    asset = str(fields.get("asset", ""))
    return Part(fields["type"], asset) if asset.startswith("sized/") else fields["type"]


def axis(wall):
    (ax, ay), (bx, by) = wall["from"], wall["to"]
    length = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
    return (ax, ay), ((bx - ax) / length, (by - ay) / length), length


def width_of(fields):
    """An opening's width, which its sized asset carries in centimetres."""
    return int(re.search(r"_(\d+)", Path(fields["asset"]).stem).group(1)) / 100


def kind(room_id):
    base = re.sub(r"_\d+$", "", room_id)
    return "bedroom" if base == "primary_bedroom" else base


def footprint(fields):
    (x0, y0), (x1, y1) = catalog.bounds(part(fields))
    at = fields["at"]
    return affinity.translate(affinity.rotate(box(x0, y0, x1, y1), fields.get("yaw_deg", 0.0), origin=(0, 0)), at[0], at[1])


def ahead(fields):
    """A point a quarter metre in front of a piece, which someone must be able to stand on to use it."""
    (x0, y0), (x1, y1) = catalog.bounds(part(fields))
    yaw = fields.get("yaw_deg", 0.0) * pi / 180
    x, y = x1 + 0.25, (y0 + y1) / 2
    return Point(fields["at"][0] + x * cos(yaw) - y * sin(yaw), fields["at"][1] + x * sin(yaw) + y * cos(yaw))


def half_width(type):
    (x0, y0), (x1, y1) = catalog.bounds(type)
    return max(x1 - x0, y1 - y0) / 2


def holding(room, blocking, ways):
    """How many separate pieces of standing room hold a way in or out, so two means one cannot be driven to from another."""
    free = [piece for piece in parts(room.buffer(-ROBOT_RADIUS_M).difference(blocking)) if piece.area > NOOK_M2]
    return sum(1 for piece in free if any(piece.intersects(way) for way in ways))


def split_by(room, blocking, ways, leaf):
    """Whether opening the leaf leaves the room's ways in and out in more pieces than it found them in."""
    inside = [way for way in ways if room.intersects(way)]
    return holding(room, unary_union([blocking, leaf]), inside) > holding(room, blocking, inside)


def cut_off(room, blocking, entries):
    """Standing room a robot could use but no door or open side leads to, and the standing room they do lead to."""
    free = [piece for piece in parts(room.buffer(-ROBOT_RADIUS_M).difference(blocking)) if piece.area > NOOK_M2]
    reached = sum(piece.area for piece in free if piece.intersects(entries))
    return sum(piece.area for piece in free) - reached, reached


def label_of(fields):
    entry = catalog.entries.get(fields.get("type"), {})
    return entry.get("label") or fields.get("type"), entry.get("class", "")


def on_wall(wall, at):
    (ax, ay), (ux, uy), length = axis(wall)
    return (at[0] - ax) * ux + (at[1] - ay) * uy, abs(-(at[0] - ax) * uy + (at[1] - ay) * ux), length


def swung_into(home, rooms, fields):
    """Whether the room a door swings into lies on either side of the wall it hangs in.

    `openings.toward_room` steps off each face looking for the room and raises where neither is it,
    which loses the home at load rather than at the audit.
    """
    wall = home["walls"][fields["wall"]]
    (ax, ay), (ux, uy), _ = axis(wall)
    middle = fields["offset_m"] + width_of(fields) / 2
    mx, my = ax + ux * middle, ay + uy * middle
    step = wall["thickness"] / 2 + SWING_STEP_M
    return any(rooms[fields["swing"]].contains(Point(mx - uy * side * step, my + ux * side * step))
               for side in (1.0, -1.0))


def door_shapes(home, id, fields):
    wall = home["walls"][fields["wall"]]
    (ax, ay), (ux, uy), _ = axis(wall)
    width = width_of(fields)
    start = fields["offset_m"]
    mid = (ax + ux * (start + width / 2), ay + uy * (start + width / 2))
    normal = (-uy, ux)
    rooms = {id: floor(room) for id, room in home["rooms"].items()}
    step = wall["thickness"] / 2 + SWING_STEP_M
    probe = lambda sign: Point(mid[0] + normal[0] * sign * step, mid[1] + normal[1] * sign * step)
    swing = fields.get("swing")
    sign = 1 if swing and rooms.get(swing) and rooms[swing].contains(probe(1)) else -1
    hinge_along = start if fields.get("hinge") == "start" else start + width
    hx, hy = ax + ux * hinge_along + normal[0] * sign * wall["thickness"] / 2, ay + uy * hinge_along + normal[1] * sign * wall["thickness"] / 2
    toward = 1 if fields.get("hinge") == "start" else -1
    a0 = atan2(uy * toward, ux * toward)
    a1 = atan2(normal[1] * sign, normal[0] * sign)
    turn = (a1 - a0 + pi) % (2 * pi) - pi
    arc = [(hx, hy)] + [(hx + width * cos(a0 + turn * t / 12), hy + width * sin(a0 + turn * t / 12)) for t in range(13)]
    leaf = LineString([(hx, hy), arc[-1]]).buffer(LEAF_M / 2)
    return Polygon(arc).buffer(0), passages_of(home, fields), leaf


def passages_of(home, fields):
    """The floor either side of a way through a wall that must stay clear to walk it."""
    wall = home["walls"][fields["wall"]]
    (ax, ay), (ux, uy), _ = axis(wall)
    width = width_of(fields)
    mid = (ax + ux * (fields["offset_m"] + width / 2), ay + uy * (fields["offset_m"] + width / 2))
    normal = (-uy, ux)
    passages = []
    for side in (1, -1):
        step = wall["thickness"] / 2 + SWING_STEP_M
        cx, cy = mid[0] + normal[0] * side * step, mid[1] + normal[1] * side * step
        passages.append(affinity.rotate(box(cx - (width - 0.1) / 2, cy - 0.25, cx + (width - 0.1) / 2, cy + 0.25), atan2(uy, ux), origin=(cx, cy), use_radians=True))
    return passages


def watched(rooms, room, camera, blocking):
    """The share of a room inside its camera's picture that the camera has a clear line to."""
    at = camera["at"][:2]
    picture = frame(at, camera["at"][2], camera["look_at"], catalog.entries["dome_camera"]["resolution"])
    return sight(at, blocking).intersection(picture).intersection(rooms[room]).area / rooms[room].area


def opens_into(home, rooms, indoor, fields):
    """The room a window looks into, as an episode reads it: a step in from the wall face, on the roofed side."""
    wall = home["walls"][fields["wall"]]
    (ax, ay), (ux, uy), _ = axis(wall)
    along = fields["offset_m"] + width_of(fields) / 2
    step = wall["thickness"] / 2 + SWING_STEP_M
    point = lambda side: Point(ax + ux * along - uy * side * step, ay + uy * along + ux * side * step)
    at = point(1) if any(rooms[id].contains(point(1)) for id in indoor) else point(-1)
    return next((id for id, shape in rooms.items() if shape.contains(at)), None)


def audit(path):
    home = YAML(typ="safe").load(open(path))
    name = Path(path).stem
    found = defaultdict(list)
    rooms = {id: floor(room).buffer(0) for id, room in home["rooms"].items()}
    indoor = {id for id, room in home["rooms"].items() if "ceiling_m" in room and not room.get("shared")}
    floor_area = unary_union(list(rooms.values())).buffer(0.03)
    entities = home["entities"]
    for id, room in home["rooms"].items():
        for field in ("floor", "tiles"):
            if field in room and not (MATERIALS / f"{room[field]}.usda").exists():
                found["material missing"].append(f"{id}.{field}={room[field]}")
    if not (MATERIALS / f"{home['ground']}.usda").exists():
        found["material missing"].append(f"ground={home['ground']}")
    solids, resting, placed = {}, {}, {}
    for id, fields in entities.items():
        at = fields.get("at")
        if not isinstance(at, list) or not fields.get("type"):
            continue
        label, cls = label_of(fields)
        if fields["type"] not in catalog.entries:
            found["type not in catalog"].append(f"{id}:{fields['type']}")
            continue
        entry = catalog.entries[fields["type"]]
        if "asset" in entry and not str(fields.get("asset", "")).startswith("sized/") and not (ROOT / "assets" / entry["asset"]).exists():
            found["asset file missing"].append(f"{id}:{entry['asset']}")
        if cls.startswith(("devices.", "cameras", "sensors", "lights")) or "wall" in fields or cls.endswith(("Camera", "Light", "Switch", "Sensor", "Plug")):
            continue
        try:
            shape = footprint(fields)
        except Exception as error:
            found["footprint unreadable"].append(f"{id}:{error}")
            continue
        placed[id] = (shape, label, cls, at)
        if at[2] < 0.05 and cls != "furniture.Prop":
            solids[id] = (shape, label)
        elif at[2] >= 0.05:
            resting[id] = (shape, label, at)
    for id, (shape, label) in solids.items():
        outside = shape.difference(floor_area).area
        if outside > 0.02:
            found["into a wall or outside"].append(f"{id}({label}) {outside:.2f}m2")
        if label not in TABLES and not floor_area.contains(ahead(entities[id])):
            found["facing a wall"].append(f"{id}({label})")
    ids = list(solids)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            la, lb = solids[a][1], solids[b][1]
            if ({la, lb} & CHAIRS and {la, lb} & TABLES) or re.sub(r"_\d+$", "", a) == re.sub(r"_\d+$", "", b) == "dining_chair":
                continue
            overlap = solids[a][0].intersection(solids[b][0]).area
            if overlap > 0.02:
                found["floor clash"].append(f"{a}({la})x{b}({lb}) {overlap:.2f}m2")
    entries, leaves, doors = [], {}, []
    for id, fields in entities.items():
        if fields.get("type") in ("hinged_door", "glazed_door") and "wall" in fields:
            try:
                arc, passages, leaf = door_shapes(home, id, fields)
            except Exception as error:
                found["door unreadable"].append(f"{id}:{error}")
                continue
            entries += passages
            doors.append(passages)
            leaves[id] = (leaf, fields.get("swing"))
            for other, (shape, label) in solids.items():
                if shape.intersection(arc).area > 0.03:
                    found["door swing blocked"].append(f"{id} by {other}({label})")
                if any(shape.intersection(p).area > 0.03 for p in passages):
                    found["doorway blocked"].append(f"{id} by {other}({label})")
        elif fields.get("type") == "doorway":
            passages = passages_of(home, fields)
            entries += passages
            doors.append(passages)
            for other, (shape, label) in solids.items():
                if any(shape.intersection(p).area > 0.03 for p in passages):
                    found["doorway blocked"].append(f"{id} by {other}({label})")
    walls = unary_union([LineString([wall["from"], wall["to"]]).buffer(wall["thickness"] / 2 + 0.06, cap_style=2)
                         for wall in home["walls"].values()])
    open_sides = [room.exterior.difference(walls).buffer(ROBOT_RADIUS_M + 0.1) for room in rooms.values()]
    entries += open_sides
    blocking = unary_union([shape for shape, _ in solids.values()]).buffer(ROBOT_RADIUS_M)
    ways = [entry.representative_point() for entry in entries]
    outdoors = unary_union([shape for id, shape in rooms.items() if id not in indoor])
    for id, room in rooms.items():
        own = [unary_union(passages) for passages in doors if unary_union(passages).intersects(room)]
        inner = [way for way in own if not way.intersects(outdoors)] if id in indoor else own
        cut, reached = cut_off(room, blocking, unary_union((inner or own) + open_sides))
        if cut > reached:
            found["room mostly cut off from its door"].append(f"{id} {cut:.1f} of {cut + reached:.1f}m2")
    for id, (leaf, swing) in leaves.items():
        if swing in rooms and split_by(rooms[swing], blocking, ways, leaf):
            found["an open door cuts its room in two"].append(f"{id} -> {swing}")
    for id, (shape, label, at) in resting.items():
        if label in FIXED and shape.distance(walls) <= HUNG_CLEAR_M:
            continue
        if label in HUNG | COVERS:
            if not 0.6 <= at[2] <= 2.2:
                found["wall item at odd height"].append(f"{id}({label}) z={at[2]}")
            continue
        support = [other for other, (s, l, c, a) in placed.items() if other != id and a[2] < at[2] - 0.02
                   and s.buffer(0.02).contains(Point(at[0], at[1])) and a[2] + catalog.top(part(entities[other])) >= at[2] - 0.08]
        if not support:
            found["resting on nothing"].append(f"{id}({label}) z={at[2]}")
    spans = defaultdict(list)
    for id, fields in entities.items():
        if "wall" in fields and "offset_m" in fields and "asset" in fields:
            width, *height = (int(value) / 100 for value in Path(fields["asset"]).stem.rsplit("_", 1)[1].split("x"))
            low = fields.get("sill_m", 0.0) if "window" in fields["type"] else 0.0
            high = low + (height[0] if height else 2.1)
            spans[fields["wall"]].append((fields["offset_m"], fields["offset_m"] + width, low, high, id))
    for id, (shape, label, at) in resting.items():
        if label not in HUNG:
            continue
        for wall_id, wall in home["walls"].items():
            along, off, length = on_wall(wall, at)
            if not (0 <= along <= length and off < wall["thickness"] / 2 + 0.15):
                continue
            (x0, y0), (x1, y1) = catalog.bounds(entities[id]["type"])
            half, top = (y1 - y0) / 2, at[2] + catalog.top(entities[id]["type"])
            for start, end, low, high, opening in spans.get(wall_id, []):
                if along + half > start + ROUNDING_M and along - half < end - ROUNDING_M and top > low and at[2] < high:
                    found["wall item over an opening"].append(f"{id}({label}) over {opening}")
    seen_by = unary_union([walls] + [shape for id, (shape, label) in solids.items()
                                     if bulk(catalog, part(entities[id])) > OCCLUDING_M])
    for id, fields in entities.items():
        if "camera" in str(fields.get("type")) and isinstance(fields.get("at"), list) and "look_at" in fields:
            room = next((name for name, shape in rooms.items() if shape.contains(Point(fields["at"][0], fields["at"][1]))), None)
            at = Point(fields["at"][0], fields["at"][1])
            # a camera on the ceiling looks over whatever it hangs above
            blocking = unary_union([piece for piece in parts(seen_by) if not piece.contains(at)])
            share = watched(rooms, room, fields, blocking) if room and room in indoor else 1.0
            if share < CAMERA_SEES:
                found["camera sees little of its room"].append(f"{id} {share:.0%} of {room}")
    for id, fields in entities.items():
        if "window" in str(fields.get("type")) and "wall" in fields and not opens_into(home, rooms, indoor, fields):
            found["window opens into no room"].append(f"{id} on {fields['wall']}")
    for id, fields in entities.items():
        if fields.get("swing") in rooms and "wall" in fields and "asset" in fields \
                and not swung_into(home, rooms, fields):
            found["door swings into a room it does not border"].append(f"{id} -> {fields['swing']}")
    for id, (shape, label, at) in resting.items():
        if label in HUNG and shape.distance(walls) > HUNG_CLEAR_M:
            found["wall item off its wall"].append(f"{id}({label}) {shape.distance(walls):.2f}m")
    hung = [(id, shape, at[2], at[2] + catalog.top(entities[id]["type"])) for id, (shape, label, at) in resting.items() if label in HUNG]
    for index, (id, shape, low, high) in enumerate(hung):
        for other, its_shape, its_low, its_high in hung[index + 1:]:
            if min(high, its_high) - max(low, its_low) > ROUNDING_M and shape.intersection(its_shape).area > 0.005:
                found["wall items in the same place"].append(f"{id} and {other}")
    for id, fields in entities.items():
        if "wall" in fields and "offset_m" not in fields and isinstance(fields.get("at"), list):
            wall = home["walls"][fields["wall"]]
            along, off, length = on_wall(wall, fields["at"])
            if not (0 <= along <= length and off < wall["thickness"] / 2 + 0.1):
                found["wall device off its wall"].append(f"{id} on {fields['wall']}")
    for id, fields in entities.items():
        if fields.get("type") == "smart_light_switch" and isinstance(fields.get("at"), list):
            point = Point(fields["at"][0], fields["at"][1])
            for other, (shape, label) in solids.items():
                if catalog.top(part(entities[other])) > 1.0 and shape.distance(point) < SWITCH_CLEAR_M - ROUNDING_M:
                    found["switch behind furniture"].append(f"{id} behind {other}({label})")
    kinds = defaultdict(list)
    for id in rooms:
        kinds[kind(id)].append(id)
    labels_in = defaultdict(set)
    for id, (shape, label, cls, at) in placed.items():
        where = next((r for r, poly in rooms.items() if poly.contains(shape.centroid)), None)
        if where is None:
            near = min(rooms, key=lambda r: rooms[r].distance(shape.centroid), default=None)
            where = near if near and rooms[near].distance(shape.centroid) <= AGAINST_M else None
        labels_in[where].add(label)
        labels_in[where].add(entities[id]["type"])
    for id in kinds.get("kitchen", []):
        have = labels_in[id]
        for need, options in (("fridge", {"fridge"}), ("cooker", {"cooker", "range", "oven"}), ("sink", {"kitchen_sink", "sink"})):
            if not have & options:
                found[f"kitchen without {need}"].append(id)
    wet = set().union(*(labels_in[b] for b in kinds.get("bathroom", []))) if kinds.get("bathroom") else set()
    for id, fields in entities.items():
        for fed in fields.get("powers", []) if fields.get("type") == "smart_plug" else []:
            entry = catalog.entries.get(entities.get(fed, {}).get("type"), {})
            if not entry.get("powered"):
                found["plug switches nothing"].append(f"{id} powers {fed}({entities.get(fed, {}).get('type')})")
    for need, options in (("toilet", {"toilet"}), ("basin", BASINS), ("shower or bath", {"shower_tray", "bathtub", "shower", "bath"})):
        if not wet & options:
            found[f"home without {need}"].append(name)
    for id in kinds.get("bathroom", []):
        if not labels_in[id] & (BASINS | {"toilet", "shower_tray", "bathtub"}):
            found["bathroom with no fixture"].append(id)
    everything = set().union(*labels_in.values())
    if not everything & {"dining_table"} and not any(e.startswith("dining_table") for e in entities):
        found["home without dining table"].append(name)
    for id in kinds.get("bedroom", []):
        if not labels_in[id] & {"wardrobe", "dresser", "cabinet"}:
            found["bedroom without storage"].append(id)
    for id in kinds.get("bedroom", []):
        if not (f"{id}_bed" in entities or (id == "primary_bedroom" and "primary_bed" in entities)):
            found["bedroom without bed"].append(id)
    for id in kinds.get("living_room", []):
        if id == "living_room" and "sofa" not in entities:
            found["living room without sofa"].append(id)
    for id in ("sofa", "primary_bed", *[e for e in entities if e.endswith("_bed")]):
        if id in entities and not catalog.entries.get(entities[id]["type"], {}).get("seat"):
            found["sat on, no seat"].append(f"{id}:{entities[id]['type']}")
    fittings = [(id, fields["at"], half_width(fields["type"])) for id, fields in entities.items()
                if catalog.entries.get(fields.get("type"), {}).get("label") == "ceiling_light" and isinstance(fields.get("at"), list)]
    for id, fields in entities.items():
        if fields.get("type") == "smoke_sensor":
            near = [light for light, at, half in fittings
                    if ((at[0] - fields["at"][0]) ** 2 + (at[1] - fields["at"][1]) ** 2) ** 0.5 < SMOKE_CLEAR_M + half - ROUNDING_M]
            if near:
                found["smoke sensor at a light"].append(f"{id} by {near[0]}")
    if "range" in placed and "kitchen_smoke_sensor" in entities:
        gap = placed["range"][0].distance(Point(entities["kitchen_smoke_sensor"]["at"][:2]))
        if gap < COOKING_CLEAR_M[-1] - ROUNDING_M:
            found["smoke sensor by the range"].append(f"{gap:.2f} m")
    for id in indoor:
        if f"{id}_light" not in entities:
            found["room without light"].append(id)
        if f"{id}_light_switch" not in entities:
            found["room without switch"].append(id)
    for id in [*indoor, "porch"]:
        camera = "front_door_camera" if id == "porch" else f"{id}_camera"
        if camera not in entities:
            found["room without camera"].append(id)
    full = unary_union([LineString([wall["from"], wall["to"]]).buffer(wall["thickness"] / 2, cap_style=2)
                        for wall in home["walls"].values() if wall["height"] > RAILING_M])
    for id in (id for id, room in home["rooms"].items() if "ceiling_m" not in room):
        camera = entities.get("front_door_camera" if id == "porch" else f"{id}_camera")
        if camera and full.distance(Point(camera["at"][:2])) > CAMERA_ON_WALL_M:
            found["camera hung on nothing"].append(id)
    for id in kinds.get("bathroom", []):
        camera = entities.get(f"{id}_camera")
        if camera and (camera.get("feeds") != ["debug"] or camera.get("privacy") != "block"):
            found["bathroom camera not debug-only"].append(f"{id}_camera")
    if not isinstance(entities.get("robot", {}).get("at"), str) or entities["robot"]["at"] not in rooms:
        found["robot start not a room"].append(str(entities.get("robot")))
    return name, {check: items for check, items in found.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=ROOT / "configs" / "homes" / "sd")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "audit.json")
    args = parser.parse_args()
    paths = sorted(str(path) for path in args.corpus.glob("*/*.yaml"))[:args.limit]
    with ProcessPoolExecutor(args.jobs, initializer=start) as workers:
        results = dict(workers.map(audit, paths, chunksize=8))
    per_check, homes_with, examples = Counter(), Counter(), defaultdict(list)
    for name, found in results.items():
        for check, items in found.items():
            per_check[check] += len(items)
            homes_with[check] += 1
            examples[check].append(f"{name}: {items[0]}")
    print(f"{len(results)} homes audited; {sum(1 for found in results.values() if not found)} have no finding")
    for check, count in per_check.most_common():
        print(f"  {check:32} {count:6} in {homes_with[check]:5} homes   e.g. {' | '.join(examples[check][:2])}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=0))


if __name__ == "__main__":
    main()
