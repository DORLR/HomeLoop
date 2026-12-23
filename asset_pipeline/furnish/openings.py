"""Doors and windows in the walls the source drew, with the bands each keeps clear."""
from dataclasses import replace
from math import atan2, ceil, degrees

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from furnish.layout import Doorway, GAP_M, PASSAGE_M, THRESHOLD_M, wall_id
from furnish.shapes import band, floor5, parts, turn
from swiss_dwellings import OUTDOORS, entrance_of

WINDOW_BAND_M = 0.35
# A panel radiator is as wide as the window allows and as tall as its sill leaves room for
RADIATOR_M = (1.6, 0.6, 0.3)
# A window unit this wide is what a façade is divided into; a wider run is several of them
WIDEST_UNIT_M = 1.8
NARROWEST_M = 0.3
LEAF_M = 0.9
WIDEST_LEAF_M = 1.2
CURTAIN_ROD_M = 0.12
LEAF_THICKNESS_M = 0.04
# How far a fixture reaches past the slot the source drew for it
SLOT_REACH_M = 0.25
# How far off a wall face an episode steps to find the room an opening serves
INSIDE_M = 0.3
CURTAINED = {"living_room", "dining_room", "winter_garden"}


def openings(layout):
    front, _ = front_entrance(layout)
    for opening in layout.plan.openings:
        sides = {side: beyond(layout, opening, side) for side in (1, -1)}
        indoor = [side for side, room in sides.items() if room and layout.indoors(room)]
        if opening.kind == "window" and indoor:
            window(layout, opening, indoor[0], sides)
        # An entrance leads off the plan, so the flat on one side is enough
        elif opening.kind != "window" and (None not in sides.values() or opening.kind == "entrance" and indoor):
            wide = opening.width_m > WIDEST_LEAF_M
            if wide and len(indoor) == 2 and opening.kind != "entrance":
                doorway(layout, opening, sides)
                continue
            leaf = replace(opening, width_m=LEAF_M) if wide else opening
            door(layout, leaf, {side: room for side in sides if (room := beyond(layout, leaf, side))}, opening is front)
            if wide and indoor:
                glazing = replace(opening, kind="window", offset_m=opening.offset_m + LEAF_M, width_m=opening.width_m - LEAF_M, sill_m=0.0)
                window(layout, glazing, indoor[0], sides, opens=False)


def beyond(layout, opening, side):
    probes = (layout.room_of(opening.point(opening.offset_m + opening.width_m / 2, side * (opening.wall.thickness / 2 + depth))) for depth in (0.2, 0.4, 0.6))
    return next((room for room in probes if room), None)


def window(layout, opening, side, sides, opens=True):
    """A glazed run as the units a façade is divided into, each with its own sensor and blind."""
    for start, end in fronting(layout, opening, sides[side], side):
        if end - start >= NARROWEST_M:
            glaze(layout, opening, side, sides[side], start, end, opens)


def glaze(layout, opening, side, room, start, end, opens):
    height = floor5(opening.height_m)
    units = max(1, ceil((end - start) / WIDEST_UNIT_M))
    width = floor5((end - start) / units)
    offset = start + (end - start - width * units) / 2
    top = opening.sill_m + height
    for unit in range(units):
        at = offset + unit * width
        id = layout.add(f"{room}_window", type=layout.catalog.window(width, height, opens), wall=wall_id(layout, opening.wall),
                        offset_m=round(at, 3), sill_m=opening.sill_m)
        if opens:
            layout.add(f"{id}_contact", type="contact_sensor", opening=id)
        layout.windows += [(band(opening, at, width, each, opening.wall.thickness / 2, WINDOW_BAND_M), opening.sill_m) for each in (1, -1)]
        if layout.plan.rooms[room].kind in CURTAINED and top + CURTAIN_ROD_M + 0.05 < layout.plan.rooms[room].ceiling_m:
            layout.add(f"{id}_curtain", type=layout.catalog.curtain(width, round(top + CURTAIN_ROD_M, 2)), window=id)
        else:
            layout.add(f"{id}_blind", type=layout.catalog.blind(width, height), window=id)
        layout.glazing.append((room, opening, side, at, width))


def radiators(layout):
    """Heat under the windows, once the furniture that a room is arranged around stands where it stands."""
    for room, opening, side, offset, width in layout.glazing:
        radiator(layout, room, opening, side, offset, width)


def radiator(layout, room, opening, side, offset, width):
    """A panel radiator under a window, where a flat here puts its heat."""
    widest, tallest, lowest = RADIATOR_M
    span, height = floor5(min(width - 0.1, widest)), floor5(min(tallest, opening.sill_m - 0.08))
    if layout.plan.rooms[room].kind in OUTDOORS or height < lowest or span < 0.4:
        return
    type = layout.catalog.radiator(span, height)
    (x0, y0), (_, y1) = layout.catalog.bounds(type)
    inward = opening.wall.across * side
    at = opening.point(offset + width / 2 - (y0 + y1) / 2, side * (opening.wall.thickness / 2 + GAP_M - x0))
    yaw = degrees(atan2(inward[1], inward[0]))
    spot = layout.snug(type, (*at, 0.0), yaw)
    shape = layout.footprint(type, spot, yaw)
    if shape.within(layout.plan.rooms[room].shape.buffer(0.03)) and not shape.intersects(unary_union(layout.solid + layout.keepout)):
        layout.put(f"{room}_radiator", type, spot, turn(yaw))


def fronting(layout, opening, room, side):
    """The stretches of a run with the room a step in from its face: a wall can be longer than the room behind it, and a pillar can break it."""
    depth = side * (opening.wall.thickness / 2 + INSIDE_M)
    line = LineString([opening.point(opening.offset_m, depth), opening.point(opening.offset_m + opening.width_m, depth)])
    return [(min(along), max(along)) for along in ([opening.wall.position(point) for point in piece.coords]
                                                   for piece in parts(line.intersection(layout.plan.rooms[room].shape)))]


def door(layout, opening, sides, front):
    rooms = layout.plan.rooms
    width = max(round(opening.width_m * 20) / 20, 0.6)
    offset = opening.offset_m + (opening.width_m - width) / 2
    preferred = sorted(sides, key=lambda side: (not layout.indoors(sides[side]), rooms[sides[side]].kind == "hallway", rooms[sides[side]].shape.area))
    others = unary_union([wall.shape for wall in layout.plan.walls if wall is not opening.wall])
    obstacles = unary_union([slot.shape.buffer(SLOT_REACH_M) for slot in layout.plan.slots] + [others])
    options = [(side, hinge) for side in preferred for hinge in ("start", "end")]
    swings = {option: sweep(opening, offset, width, *option) for option in options}
    ways = {side: gates(layout, room) for side, room in sides.items()}
    side, hinge = min(options, key=lambda option: (cuts(layout, opening, offset, width, *option, sides[option[0]], ways[option[0]]),
                                                   round(swings[option].intersection(obstacles).area, 2), preferred.index(option[0]),
                                                   round(Point(pivot(opening, offset, width, *option)).distance(others), 1)))
    outdoor = next((room for room in sides.values() if not layout.indoors(room)), None)
    if front:
        id, fields = "front_door", {"type": layout.catalog.door(width, glazed=False), "label": "front_door"}
    else:
        nearest = sorted(sides.values(), key=lambda room: room != sides[side])
        served = outdoor or next((room for room in nearest if rooms[room].kind != "hallway"), sides[side])
        id, fields = f"{served}_door", {"type": layout.catalog.door(width, glazed=bool(outdoor) and opening.kind != "entrance")}
    id = layout.add(id, **fields, wall=wall_id(layout, opening.wall), offset_m=round(offset, 3), hinge=hinge, swing=sides[side])
    if outdoor or opening.kind == "entrance":
        layout.add(f"{id}_contact", type="contact_sensor", opening=id)
    layout.keepout.append(swings[(side, hinge)])
    layout.swings.append(swings[(side, hinge)])
    layout.leaves.append(leaf(opening, offset, width, side, hinge))
    layout.doorways.append(Doorway(opening, offset, width, hinge, sides))
    walked_through(layout, opening, offset, width)


def doorway(layout, opening, sides):
    """A wide opening between two rooms left open, as a flat's living and dining rooms often are."""
    width, height = floor5(opening.width_m), floor5(opening.height_m)
    offset = opening.offset_m + (opening.width_m - width) / 2
    served = next((room for room in sides.values() if layout.plan.rooms[room].kind != "hallway"), sides[1])
    layout.add(f"{served}_doorway", type=layout.catalog.doorway(width, height), wall=wall_id(layout, opening.wall), offset_m=round(offset, 3))
    layout.doorways.append(Doorway(opening, offset, width, None, sides))
    walked_through(layout, opening, offset, width)


def walked_through(layout, opening, offset, width):
    """The bands either side of a way through a wall that furniture keeps clear of."""
    layout.passages += [band(opening, offset, width, each, opening.wall.thickness / 2, PASSAGE_M) for each in (1, -1)]
    layout.keepout += layout.passages[-2:]
    layout.passages.append(band(opening, offset, width, 1, -opening.wall.thickness / 2 - 0.01, opening.wall.thickness + 0.02))
    layout.thresholds.append(band(opening, offset, width, 1, -opening.wall.thickness / 2 - THRESHOLD_M, opening.wall.thickness + 2 * THRESHOLD_M))


def pivot(opening, offset, width, side, hinge):
    return opening.point(offset if hinge == "start" else offset + width, side * opening.wall.thickness / 2)


def leaf(opening, offset, width, side, hinge):
    """The door itself, held open: a panel standing square to the wall it hangs in."""
    along = offset if hinge == "start" else offset + width
    return LineString([pivot(opening, offset, width, side, hinge),
                       opening.point(along, side * (opening.wall.thickness / 2 + width))]).buffer(LEAF_THICKNESS_M / 2)


def gates(layout, room):
    """A step inside each of a room's doorways, so a leaf standing in front of one shuts it off."""
    shape = layout.plan.rooms[room].shape
    points = [Point(other.point(other.offset_m + other.width_m / 2, side * (other.wall.thickness / 2 + GAP_M)))
              for other in layout.plan.openings if other.kind != "window" for side in (1, -1)]
    return [point for point in points + [way.centroid for way in layout.ways_in(room)] if shape.contains(point)]


def cuts(layout, opening, offset, width, side, hinge, room, ways):
    """Whether the open leaf parts a doorway from the others, so opening the door traps the robot."""
    shape = layout.plan.rooms[room].shape
    return joined(layout, shape.difference(leaf(opening, offset, width, side, hinge)), ways) < joined(layout, shape, ways)


def joined(layout, floor, ways):
    """The most doorways one piece of standing room reaches."""
    radius = layout.robot_radius_m
    return max((sum(piece.dwithin(gate, radius) for gate in ways) for piece in parts(floor.buffer(-radius))), default=0)


def sweep(opening, offset, width, side, hinge):
    along, start = (1.0, offset) if hinge == "start" else (-1.0, offset + width)
    corner = pivot(opening, offset, width, side, hinge)
    quadrant = Polygon([corner, opening.point(start + along * width, side * opening.wall.thickness / 2),
                        opening.point(start + along * width, side * (opening.wall.thickness / 2 + width)),
                        opening.point(start, side * (opening.wall.thickness / 2 + width))])
    return Point(corner).buffer(width, quad_segs=12).intersection(quadrant)


def front_entrance(layout):
    entrance = entrance_of(layout.plan.openings, {id: room for id, room in layout.plan.rooms.items() if id != "porch"})
    probe = entrance.point(entrance.offset_m + entrance.width_m / 2, entrance.wall.thickness / 2 + 0.2)
    return entrance, 1 if layout.room_of(probe) == "porch" else -1
