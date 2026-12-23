"""Furnish a home plan with catalog types: fixtures in their slots, furniture by room, devices and cameras by rule."""
import numpy as np
from shapely.geometry.polygon import orient

from furnish import devices, fixtures, openings, reach, rooms
from furnish.layout import Layout

# What a room can be floored with, as the surface kinds configs/materials records
FLOORS = {
    "kitchen": ("tile", "concrete"),
    "bathroom": ("tile",),
    "living_room": ("wood", "tile"),
    "dining_room": ("wood", "tile"),
    "hallway": ("wood", "tile", "carpet"),
    "bedroom": ("carpet", "wood"),
    "office": ("wood", "carpet"),
    "storeroom": ("concrete",),
    "winter_garden": ("tile",),
    "balcony": ("paving", "concrete"),
    "loggia": ("concrete", "paving"),
    "terrace": ("paving",),
    "garden": ("grass",),
    "patio": ("paving",),
    "porch": ("tile", "concrete"),
}
# What the ground around a building can be
SITE = ("grass", "ground", "paving")
# Rooms whose walls are tiled rather than painted
TILED = {"bathroom"}
PAINTS = [(0.64, 0.6, 0.53), (0.72, 0.71, 0.68), (0.78, 0.78, 0.77), (0.6, 0.62, 0.64), (0.55, 0.53, 0.49)]


def furnish(plan, catalog, robot_radius_m, seed=0):
    if "living_room" not in plan.rooms:
        raise ValueError("no living room for the robot to start in")
    layout = Layout(plan, catalog, robot_radius_m, seed)
    layout.add("robot", at="living_room")
    layout.add("daylight", type="daylight")
    layout.add("climate", type="climate")
    openings.openings(layout)
    layout.grid = reach.Grid(layout)
    fixtures.fixtures(layout)
    reach.walkways(layout)
    fixtures.basket(layout)
    rooms.furniture(layout)
    openings.radiators(layout)
    rooms.dressing(layout)
    devices.devices(layout)
    return layout


def home(layout):
    outlines = {}
    for id, room in layout.plan.rooms.items():
        shape = orient(room.shape, 1.0)
        outlines[id] = {"outline": corners(shape.exterior)}
        if shape.interiors:
            outlines[id]["holes"] = [corners(hole) for hole in shape.interiors]
        outlines[id]["floor"] = layout.surface(FLOORS[room.kind])
        if room.kind in TILED:
            outlines[id]["tiles"] = layout.surface(("tile",))
        if room.ceiling_m:
            outlines[id]["ceiling_m"] = room.ceiling_m
        if room.shared:
            outlines[id]["shared"] = True
    walls = {id: {"from": [round(float(v), 3) for v in wall.start], "to": [round(float(v), 3) for v in wall.end],
                  "thickness": wall.thickness, "height": wall.height} for id, wall in layout.walls.items()}
    return {"ground": layout.surface(SITE), "paint": list(layout.rng.choice(PAINTS)), "walls": walls, "roofs": [], "rooms": outlines,
            "entities": layout.entities}


def corners(ring):
    return [[round(x, 3), round(y, 3)] for x, y in ring.coords[:-1]]


def dump(home, header):
    lines = [f"# {line}" for line in header] + [f"ground: {home['ground']}", f"paint: {flow(home['paint'])}", "walls:"]
    lines += [f"  {id}: {flow(fields)}" for id, fields in home["walls"].items()]
    lines += [f"roofs: {flow(home['roofs'])}", "rooms:"] + [f"  {id}: {flow(fields)}" for id, fields in home["rooms"].items()]
    lines += ["entities:"] + [f"  {id}: {flow(fields)}" for id, fields in home["entities"].items()]
    return "\n".join(lines) + "\n"


def flow(value):
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key}: {flow(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(flow(item) for item in value) + "]"
    if isinstance(value, (float, np.floating)):
        return repr(round(float(value), 3))
    return str(value)
