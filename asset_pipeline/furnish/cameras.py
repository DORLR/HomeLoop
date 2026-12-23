"""A camera per room, looking at what the room holds from where it sees the most of it."""
from math import radians, tan

import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import nearest_points, unary_union

from furnish.openings import front_entrance
from furnish.shapes import centre, convex_corners, direction, edges, longest, parts, rays
from swiss_dwellings import RAILING_M

CAMERA_DROP_M = 0.15
# A room open to the sky has no ceiling, so its camera is screwed to a full-height wall above reach
WALL_MOUNT_M = 2.2
WALL_OFF_M = 0.15
# How far a camera stands off the corner, wall, tall piece or hob beside it
CAMERA_OFF_M = 0.4
# A camera hangs anywhere on the ceiling, so the ceiling is searched this finely
CEILING_STEP_M = 0.75
OCCLUDING_M = 1.4
CAMERA_FOV_DEG = 82.0
EYE_M = 0.8
SIGHT_M = 30.0
CAMERA_BACK_M = 1.5
# A camera needs some way to face, so it never hangs right over what it looks at
LOOK_OFF_M = 0.3
PRIVACY = {"bathroom": "block", "bedroom": "block", "living_room": "mask_people", "dining_room": "mask_people",
           "office": "mask_people", "hallway": "mask_people", "winter_garden": "mask_people"}
AGENT_FEEDS = {"kitchen", "living_room", "bedroom", "office", "dining_room", "porch"}


def camera(layout, id, room):
    """A camera the agent watches hangs by a wall where a home would fit one; a debug-only one hangs wherever sees most.

    Either looks at the middle of what it sees of the room.
    """
    if id == "porch":
        return doorbell(layout, room)
    lens = room.ceiling_m - CAMERA_DROP_M if room.ceiling_m else WALL_MOUNT_M
    things = [(layout.footprint(placed.type, placed.at, placed.yaw_deg), placed) for placed in layout.placed.values()]
    tall = [shape for shape, placed in things if placed.at[2] + bulk(layout.catalog, placed.type) > OCCLUDING_M]
    hob = [shape for shape, placed in things if placed is layout.placed.get("range")]
    occluders = unary_union([layout.wall_shapes] + tall)
    crowd = unary_union(tall + hob).intersection(room.shape.difference(layout.wall_shapes))
    glare = unary_union(glaring(layout, lens))
    debug = room.kind not in AGENT_FEEDS
    views = {}
    for spot in candidates(layout, room, debug):
        if room.shape.contains(Point(spot)) and not (seen := sight(spot, occluders).intersection(room.shape)).is_empty:
            views[tuple(spot)] = seen, facing(room.shape, spot, aim(room.shape, seen, [shape for shape, _ in things]))
    if not views:
        return None
    mounts = [np.array(spot) for spot in views if not glare.intersects(Point(spot))] or [np.array(spot) for spot in views]
    doorways = unary_union(layout.thresholds)
    resolution = layout.catalog.entries["dome_camera"]["resolution"]
    target = lambda point: views[tuple(point)][1]
    share = lambda point: round(views[tuple(point)][0].intersection(frame(point, lens, (*target(point), EYE_M), resolution)).area / room.shape.area, 2)
    clear = lambda point: CAMERA_OFF_M if crowd.is_empty else round(min(Point(point).distance(crowd), CAMERA_OFF_M), 1)
    if debug:
        rank = lambda point: (clear(point), share(point))
    else:
        rank = lambda point: (clear(point), np.linalg.norm(point - target(point)) >= CAMERA_BACK_M, share(point),
                              Point(point).distance(doorways) >= CAMERA_BACK_M / 2)
    mount = max(mounts, key=rank)
    fields = {"type": "dome_camera", "at": [*np.round(mount, 3), round(lens, 2)],
              "look_at": [*np.round(target(mount), 3), EYE_M], "privacy": PRIVACY.get(room.kind, "none")}
    if debug:
        fields["feeds"] = ["debug"]
    return fields


def candidates(layout, room, debug):
    if not room.ceiling_m:
        return wall_mounts(layout, room)
    return by_walls(room) + over_floor(room) if debug else by_walls(room) or over_floor(room)


def facing(shape, mount, target):
    """A target at least LOOK_OFF_M across from its mount, down the room's length from one hung over it, so the camera has a way to face."""
    return target if np.linalg.norm(target - mount) >= LOOK_OFF_M else mount + longest(shape).along * LOOK_OFF_M


def aim(floor, seen, things):
    """The middle of what a mount sees of a room, each piece standing in it counted on top of the floor under it."""
    shapes = [seen] + [piece for piece in (thing.intersection(seen) for thing in things) if not piece.is_empty]
    middle = Point(np.average([shape.centroid.coords[0] for shape in shapes], axis=0, weights=[shape.area for shape in shapes]))
    return np.array((middle if floor.contains(middle) else nearest_points(floor, middle)[0]).coords[0])


def bulk(catalog, type):
    """How high a piece hides what stands behind it: a bed or sofa to its mattress or cushion, its headboard or back being a board at a wall."""
    seat = catalog.entries.get(type, {}).get("seat") if isinstance(type, str) else None
    return seat[2] if seat else catalog.top(type)


def glaring(layout, lens_m):
    """Round each light hung below a lens, the floor within which it would fill the frame's height."""
    width, height = layout.catalog.entries["dome_camera"]["resolution"]
    frame = 2 * tan(radians(CAMERA_FOV_DEG) / 2) * height / width
    hung = [(fields, layout.catalog.box(fields["type"])) for fields in layout.entities.values()
            if "at" in fields and "lights." in layout.catalog.entries.get(fields.get("type"), {}).get("class", "")]
    return [layout.footprint(fields["type"], fields["at"], fields.get("yaw_deg", 0.0)).buffer(max(np.subtract(high, low)) / frame)
            for fields, (low, high) in hung if fields["at"][2] + low[2] < lens_m and fields["at"][2] + high[2] > OCCLUDING_M]


def by_walls(room):
    """Spots on a room's ceiling a camera's width in from its corners and along its walls."""
    middle = np.array(centre(room.shape))
    corners = [corner + (middle - corner) / np.linalg.norm(middle - corner) * CAMERA_OFF_M for corner in convex_corners(room.shape)
               if np.linalg.norm(middle - corner) > CAMERA_OFF_M]
    return corners + [edge.point(s, CAMERA_OFF_M) for edge in edges(room.shape) for s in np.arange(CAMERA_OFF_M, edge.length - CAMERA_OFF_M, CEILING_STEP_M)]


def over_floor(room):
    """Spots anywhere over a room's floor, its middle among them."""
    x0, y0, x1, y1 = room.shape.bounds
    ceiling = room.shape.buffer(-WALL_OFF_M)
    return [np.array(centre(room.shape))] + [np.array(spot) for spot in ((x, y) for x in np.arange(x0, x1, CEILING_STEP_M) for y in np.arange(y0, y1, CEILING_STEP_M))
                                             if ceiling.contains(Point(spot))]


def wall_mounts(layout, room):
    """Spots on the walls round a roofless room that rise past its railings, where a camera can be fixed."""
    full = unary_union([wall.shape for wall in layout.plan.walls if wall.height > RAILING_M])
    return [edge.point(edge.length * share, WALL_OFF_M) for edge in edges(room.shape) for share in (0.25, 0.5, 0.75)
            if full.distance(Point(edge.point(edge.length * share))) < WALL_OFF_M]


def doorbell(layout, room):
    """A camera on the landing's ceiling across from the front door, watching whoever stands at it."""
    entrance, outward = front_entrance(layout)
    door = np.array(entrance.point(entrance.offset_m + entrance.width_m / 2, outward * (entrance.wall.thickness / 2 + 0.1)))
    mount = max(standing(room.shape, CAMERA_OFF_M), key=lambda spot: (spot[0] - door[0]) ** 2 + (spot[1] - door[1]) ** 2)
    return {"type": "dome_camera", "at": [*np.round(mount, 3), round(room.ceiling_m - CAMERA_DROP_M, 2)], "look_at": [*np.round(door, 3), 1.0],
            "privacy": "none"}


def standing(shape, clear):
    """The points of a room that keep a camera's width from every wall, or its middle where none do."""
    pieces = sorted(parts(shape.buffer(-clear)), key=lambda part: -part.area)
    return list(pieces[0].exterior.coords) if pieces else [centre(shape)]


def sight(point, occluders):
    """The floor a mount has a clear line to all round it."""
    ways = np.array([direction(angle) for angle in np.linspace(0.0, 360.0, 96, endpoint=False)])
    reach = 0.0 if occluders.covers(Point(point)) else rays(point, ways, occluders, SIGHT_M)[:, None]
    return Polygon(point + ways * reach).buffer(0)


def frame(point, lens_m, target, resolution):
    """The floor inside a camera's picture, from a mount at lens height looking at a target, cut off SIGHT_M away."""
    eye = np.array([*point, lens_m])
    ahead = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(ahead, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    across = tan(radians(CAMERA_FOV_DEG) / 2)
    high = across * resolution[1] / resolution[0]
    border = [(u, v) for t in np.linspace(-1.0, 1.0, 9) for u, v in ((t, -1.0), (t, 1.0), (-1.0, t), (1.0, t))]
    hits = []
    for u, v in border:
        ray = ahead + right * u * across + up * v * high
        flat = np.linalg.norm(ray[:2])
        reach = SIGHT_M if ray[2] > -1e-6 else min(lens_m / -ray[2] * flat, SIGHT_M)
        hits.append(eye[:2] + ray[:2] / max(flat, 1e-9) * reach)
    return MultiPoint(hits).convex_hull
