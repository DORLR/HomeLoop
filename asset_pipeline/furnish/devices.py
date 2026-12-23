"""Lights, switches, sensors, the thermostat, the lock and the doorbell every home gets."""
from math import atan2, degrees

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union

from furnish.cameras import camera
from furnish.layout import wall_id
from furnish.shapes import centre, edges, parts

SWITCH_BEYOND_M = 0.15
SWITCH_Z_M = 1.1
# A balcony has no ceiling to hang a light from, so its light goes on the wall above head height
OUTDOOR_LIGHT_Z_M = 2.1
SWITCH_PLATE_M = 0.05
SMOKE_CLEAR_M = 0.3
# NFPA 72: no smoke alarm within 3 m of a cooking appliance, or within 1.8 m where 3 m leaves nowhere
COOKING_CLEAR_M = (3.0, 1.8)
# A pendant clears a head, or hangs this far over the table it lights
HEADROOM_M = 2.13
DINING_DROP_M = 0.75
PENDANT_M2 = 6.0
SHARE = 0.25


def devices(layout):
    rooms = layout.plan.rooms
    layout.covering = unary_union([layout.footprint(placed.type, placed.at, placed.yaw_deg) for placed in layout.placed.values()
                                   if placed.at[2] < 0.05 and layout.catalog.top(placed.type) > SWITCH_Z_M - 0.2])
    indoor = [id for id in rooms if layout.indoors(id)]
    lights = {}
    for id in indoor:
        spot = light_switch(layout, id)
        if spot:
            switch = layout.add(f"{id}_light_switch", type="smart_light_switch", **spot)
            fitting = ceiling_light(layout, id)
            lights[id] = fitting
            layout.add(f"{id}_light", type=fitting, at=[*np.round(light_spot(layout, id)[0], 3), rooms[id].ceiling_m], switch=switch)
    for id in rooms:
        if id not in indoor:
            outdoor_light(layout, id)
    for id, room in rooms.items():
        fields = camera(layout, id, room)
        if fields:
            layout.add("front_door_camera" if id == "porch" else f"{id}_camera", **fields)
    kitchen = next((id for id in indoor if rooms[id].kind == "kitchen"), None)
    halls = sorted((id for id in indoor if rooms[id].kind == "hallway"), key=lambda id: (-sleeping_off(layout, id), -rooms[id].shape.area))
    for name, room in (("kitchen_smoke_sensor", kitchen), ("hallway_smoke_sensor", halls[0] if halls else None)):
        spot = smoke_spot(layout, room, lights.get(room, "smart_ceiling_light")) if room else None
        if spot:
            layout.add(name, type="smoke_sensor", at=spot)
    if halls:
        thermostat(layout, halls[0], indoor)
    if "sink_cabinet" in layout.placed:
        supplied = [id for id in ("dishwasher", "washing_machine") if id in layout.placed]
        layout.add("main_valve", type="water_valve", at=[*np.round(layout.placed["sink_cabinet"].at[:2], 3), 0.2], supplies=supplied)
    layout.add("front_door_lock", type="smart_lock", door="front_door")
    layout.add("front_doorbell", type="doorbell", door="front_door")


def light_spot(layout, room):
    """Over the dining table where the room has one, else its middle; with the lowest a fitting may reach."""
    shape = layout.plan.rooms[room].shape
    table = next((placed for id, placed in layout.placed.items()
                  if id.startswith("dining_table") and shape.contains(Point(placed.at[:2]))), None)
    if table:
        return np.array(table.at[:2]), table.at[2] + layout.catalog.top(table.type) + DINING_DROP_M
    return np.array(centre(shape)), HEADROOM_M


def ceiling_light(layout, room):
    """A fitting with room to hang: one nothing walks into, no wider than a quarter of the floor it lights."""
    shape, ceiling = layout.plan.rooms[room].shape, layout.plan.rooms[room].ceiling_m
    x0, y0, x1, y1 = shape.bounds
    widest = min(x1 - x0, y1 - y0) * SHARE
    if shape.area < PENDANT_M2:
        return "smart_ceiling_light"
    drop = ceiling - light_spot(layout, room)[1]
    return next((type for type in layout.shuffled("ceiling_light")
                 if layout.catalog.entries[type]["size_m"][2] <= drop and half(layout, type) * 2 <= widest),
                "smart_ceiling_light")


def smoke_spot(layout, room, fitting):
    """The ceiling spot nearest the middle 300 mm from walls and the light (BS 5839-6), and clear of a kitchen's range (NFPA 72)."""
    shape, middle = layout.plan.rooms[room].shape, Point(light_spot(layout, room)[0])
    allowed = shape.buffer(-SMOKE_CLEAR_M).difference(middle.buffer(SMOKE_CLEAR_M + half(layout, fitting), quad_segs=64))
    stove = layout.placed.get("range") if layout.plan.rooms[room].kind == "kitchen" else None
    if stove:
        cooking = layout.footprint(stove.type, stove.at, stove.yaw_deg)
        for clear in COOKING_CLEAR_M:
            kept = allowed.difference(cooking.buffer(clear, quad_segs=64))
            if not kept.is_empty:
                break
        allowed = kept
    if allowed.is_empty:
        return None
    spot = nearest_points(allowed, middle)[0]
    return [round(spot.x, 3), round(spot.y, 3), layout.plan.rooms[room].ceiling_m - 0.04]


def half(layout, type):
    (x0, y0), (x1, y1) = layout.catalog.bounds(type)
    return max(x1 - x0, y1 - y0) / 2


def light_switch(layout, room):
    doorways = [doorway for doorway in layout.doorways if room in doorway.sides.values()]
    entered = lambda doorway: any(layout.plan.rooms[each].kind in ("hallway", "porch") for each in doorway.sides.values() if each != room)
    inside = (door_spots(room, [doorway for doorway in doorways if entered(doorway)]) + open_spots(layout, room)
              + door_spots(room, [doorway for doorway in doorways if not entered(doorway)]) + wall_spots(layout, room))
    spots = [(room, *spot) for spot in inside] + outside_spots(layout, room, doorways)
    _, wall, s, side = next((spot for spot in spots if fits(layout, *spot)), (None, None, None, None))
    if wall is None:
        return None
    at = wall.start + wall.along * s + wall.across * side * (wall.thickness / 2 + 0.05)
    return {"at": [*np.round(at, 3), SWITCH_Z_M], "wall": wall_id(layout, wall)}


def outside_spots(layout, room, doorways):
    """Beside the door on the other side, as a storeroom or a WC has its switch where no wall of its own takes one."""
    spots = []
    for doorway in sorted(doorways, key=lambda doorway: -doorway.width):
        beyond = next((each for each in doorway.sides.values() if each != room), None)
        if beyond and layout.indoors(beyond):
            spots += [(beyond, *spot) for spot in door_spots(beyond, [doorway])]
    return spots


def outdoor_light(layout, room):
    """A light and its switch for a balcony, terrace, garden or landing."""
    doorways = [way for way in layout.doorways if room in way.sides.values()]
    spots = ((room, *spot) for spot in door_spots(room, doorways) + wall_spots(layout, room))
    found = next((spot for spot in spots if fits(layout, *spot)), None)
    if found is None:
        return
    _, wall, along, side = found
    facing = wall.across * side
    at = np.round(wall.start + wall.along * along + facing * (wall.thickness / 2 + 0.05), 3)
    on_the_wall = {"at": [*at, SWITCH_Z_M], "wall": wall_id(layout, wall)}
    switch = layout.add(f"{room}_light_switch", type="smart_light_switch", **on_the_wall)
    ceiling_m = layout.plan.rooms[room].ceiling_m
    if ceiling_m:
        layout.add(f"{room}_light", type=ceiling_light(layout, room), at=[*np.round(light_spot(layout, room)[0], 3), ceiling_m], switch=switch)
        return
    layout.add(f"{room}_light", type="smart_wall_light", at=[*at, OUTDOOR_LIGHT_Z_M],
               yaw_deg=round(degrees(atan2(facing[1], facing[0])), 1), switch=switch)


def wall_spots(layout, room):
    shape = layout.plan.rooms[room].shape
    return walls_at(layout, shape, [edge.point(edge.length * fraction) for edge in sorted(edges(shape), key=lambda edge: -edge.length)
                                    for fraction in (0.5, 0.3, 0.7)])


def walls_at(layout, shape, points):
    """The wall nearest each point on a room's outline, how far along it, and which of its faces the room is on."""
    bodies = [wall.shape for wall in layout.plan.walls]
    found = []
    for point in points:
        wall = layout.plan.walls[int(np.argmin(shapely.distance(bodies, Point(point))))]
        side = 1.0 if shape.contains(Point(point + wall.across * 0.1)) else -1.0
        found.append((wall, wall.position(point), side))
    return found


def door_spots(room, doorways):
    spots = []
    for doorway in sorted(doorways, key=lambda doorway: -doorway.width):
        side = next(side for side, each in doorway.sides.items() if each == room)
        latch = (doorway.offset + doorway.width + SWITCH_BEYOND_M, doorway.offset - SWITCH_BEYOND_M)
        spots += [(doorway.opening.wall, s, side) for s in (latch if doorway.hinge == "start" else latch[::-1])]
    return spots


def open_spots(layout, room):
    shape = layout.plan.rooms[room].shape
    outline = orient(shape, 1.0).exterior
    unwalled = [part for part in parts(outline.difference(layout.wall_shapes.buffer(0.06))) if part.length]
    if not unwalled:
        return []
    widest = max(unwalled, key=lambda part: part.length)
    return walls_at(layout, shape, [np.array(outline.interpolate((outline.project(Point(end)) + away * SWITCH_BEYOND_M) % outline.length).coords[0])
                                    for end, away in ((widest.coords[0], -1), (widest.coords[-1], 1))])


def fits(layout, room, wall, s, side):
    face = lambda along: wall.start + wall.along * along + wall.across * side * (wall.thickness / 2 + 0.02)
    plate = LineString([face(s - SWITCH_PLATE_M), face(s + SWITCH_PLATE_M)])
    clear = all(opening.wall is not wall or s + SWITCH_PLATE_M < opening.offset_m or s - SWITCH_PLATE_M > opening.offset_m + opening.width_m
                for opening in layout.plan.openings)
    return (clear and plate.within(layout.plan.rooms[room].shape.buffer(0.03)) and plate.within(wall.shape.buffer(0.03))
            and not plate.buffer(0.1, cap_style=2).intersects(layout.covering))


def sleeping_off(layout, hall):
    return len({room for doorway in layout.doorways if hall in doorway.sides.values()
                for room in doorway.sides.values() if layout.plan.rooms[room].kind == "bedroom"})


def thermostat(layout, hall, rooms):
    wall, s, side = next((spot for spot in wall_spots(layout, hall) if fits(layout, hall, *spot)), (None, None, None))
    if wall is not None:
        at = wall.start + wall.along * s + wall.across * side * (wall.thickness / 2 + 0.02)
        layout.add("hallway_thermostat", type="thermostat", at=[*np.round(at, 3), 1.5], wall=wall_id(layout, wall), rooms=rooms)
