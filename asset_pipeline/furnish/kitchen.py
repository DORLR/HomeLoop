"""Kitchen runs: a sink, a cooker and a fridge along the walls a kitchen has."""
import numpy as np
from shapely.geometry import Point
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from furnish.layout import FRONT_M, GAP_M, STEP_M, open_ahead
from furnish.shapes import Edge, edges, floor5, rectangles
from furnish.walls import on_wall, span

ESSENTIAL = {"sink", "range", "fridge"}
SINK_M = 0.8
MODULE_M = 0.6
FRIDGE_M = 0.91
NARROW_FRIDGE_M = 0.6
# A fridge door swings its own width out, and someone stands in front of it
FRIDGE_FRONT_M = 0.9
FILLER_M = 0.3
WIDEST_COUNTER_M = 1.2
COUNTER_DEPTH_M = 0.65
# A fridge from the catalogues stands in the run only where it fills the width the run left it
FRIDGE_SLACK_M = 0.06

# A hood clears the hob by the height a cooker's manual asks for
HOOD_M = 1.55


def kitchen(layout, room, shapes):
    drawn = sorted((run_edge(layout, piece) for shape in shapes for piece in rectangles(shape)), key=lambda leg: -leg.length)
    walled = [leg for leg in drawn if backed(layout, leg)]
    needed = SINK_M + MODULE_M
    # A wall wins over the island the plan draws only if it also takes a fridge
    on_wall = needed + (NARROW_FRIDGE_M if len(walled) < len(drawn) else 0.0)
    legs = taking(walled, on_wall) or taking(worktops(layout, room), on_wall) or taking(drawn, needed)
    if not legs:
        return
    fridged = lambda: any(id.startswith("fridge") and layout.room_of(placed.at[:2]) == room for id, placed in layout.placed.items())
    if len(legs) > 1:
        edge, mirrored = away(legs[1], legs[0].segment())
        run(layout, edge, filled(*with_fridge(layout, legs[1], [], legs[1].length - COUNTER_DEPTH_M)), mirrored)
    parts, spare = [("sink", SINK_M), ("range", MODULE_M)], legs[0].length - SINK_M - MODULE_M
    if not fridged():
        parts, spare = with_fridge(layout, legs[0], parts, spare)
    if spare >= MODULE_M:
        parts.insert(1, ("dishwasher", MODULE_M))
        spare -= MODULE_M
    run(layout, legs[0], filled(parts, spare))
    if not fridged():
        standing = layout.catalog.fridge(NARROW_FRIDGE_M)
        spot = layout.against(room, standing, lambda edge, s, width: 0.0, front_m=FRIDGE_FRONT_M)
        if spot:
            layout.put("fridge", standing, *spot)


def worktops(layout, room):
    """Stretches of wall long enough for a sink and a cooker that no door, swing or keep-out interrupts."""
    taken = unary_union(layout.solid + layout.keepout + layout.swings)
    legs = []
    for edge in edges(layout.plan.rooms[room].shape):
        steps = np.arange(0.0, edge.length - STEP_M / 2, STEP_M)
        clear = [edge.part(s, STEP_M).within(layout.backing) and not edge.part(s, STEP_M).buffer(COUNTER_DEPTH_M, single_sided=True).intersects(taken)
                 for s in steps]
        start = None
        for s, free in zip([*steps, edge.length], [*clear, False]):
            if free and start is None:
                start = s
            elif not free and start is not None:
                if s - start >= SINK_M + MODULE_M:
                    legs.append(Edge(edge.point(start), edge.along, edge.inward, s - start))
                start = None
    return sorted(legs, key=lambda leg: -leg.length)


def with_fridge(layout, leg, parts, spare):
    """A fridge closes a run only where a wall stands behind it, never at the end of an island."""
    if not backed(layout, leg):
        return parts, spare
    for width in (FRIDGE_M, NARROW_FRIDGE_M):
        if spare >= width:
            return parts + [("fridge", width)], spare - width
    return parts, spare


def filled(parts, spare):
    """A worktop of the spare length between the cooker and the fridge, which no kitchen stands side by side."""
    if spare < FILLER_M:
        return parts
    at = next((index for index, (part, _) in enumerate(parts) if part == "fridge"), 0)
    return parts[:at] + [("counter", min(spare, WIDEST_COUNTER_M))] + parts[at:]


def run_edge(layout, shape):
    """The longest side of a kitchen slot that holds a sink and a cooker, wall-backed where one is, facing the most floor."""
    sides = list(edges(orient(shape.minimum_rotated_rectangle, 1.0), shortest_m=0.0))
    return max(sides, key=lambda side: (side.length >= SINK_M + MODULE_M, backed(layout, side), round(side.length, 1), open_ahead(layout, side)))


def taking(legs, length_m):
    return legs if legs and legs[0].length >= length_m else None


def backed(layout, side):
    return side.segment().intersection(layout.backing).length >= side.length / 2


def away(leg, first):
    """A second leg laid from its end away from the first, so the corner stays the first leg's."""
    if Point(leg.point(0.0)).distance(first) <= Point(leg.point(leg.length)).distance(first):
        return Edge(leg.point(leg.length), -leg.along, leg.inward, leg.length), True
    return leg, False


def run(layout, edge, parts, mirrored=False):
    """Lay a run from whichever end keeps more of the sink, cooker and fridge, then more of it."""
    kept = lambda placed: (len({part for part, _, _ in placed} & ESSENTIAL), len(placed))
    for part, type, at in max((laid(layout, edge, order, mirrored) for order in (parts, parts[::-1])), key=kept):
        name = {"sink": "sink_cabinet", "counter": "kitchen_counter"}.get(part, part)
        id = layout.put(name, type, at, edge.yaw_deg)
        layout.keepout.append(layout.footprint(type, at, edge.yaw_deg, FRONT_M + 0.3))
        top = layout.catalog.top(type)
        if part == "sink":
            layout.put("kitchen_sink", "kitchen_sink", (*at[:2], top), edge.yaw_deg, solid=False)
        elif part == "dishwasher":
            sensor = np.array(at[:2]) + edge.inward * (layout.catalog.bounds(type)[1][0] + 0.1)
            layout.add("kitchen_leak_sensor", type="leak_sensor", at=[*np.round(sensor, 3), 0.0])
        elif part == "range":
            stove(layout, id, at, edge, top)
        elif part == "counter" and "kitchen_appliance" not in layout.placed:
            appliance(layout, type, at, edge, top)


def laid(layout, edge, parts, mirrored):
    """A run's parts in order, each stepped past walls, doors and furniture, up to the first the run has no room left for."""
    solid, swings, s, placements = unary_union(layout.solid).buffer(-0.01), unary_union(layout.swings), 0.0, []
    floor = layout.floor.buffer(0.03)

    def module(part, type, s):
        (x0, y0), (x1, y1) = layout.catalog.bounds(type)
        for s in np.arange(s, max(s, edge.length - (y1 - y0)) + 1e-6, STEP_M):
            at = (*edge.point(s + (-y0 if mirrored else y1), GAP_M - x0), 0.0)
            shape = layout.footprint(type, at, edge.yaw_deg)
            if not (shape.intersects(solid) or shape.intersects(swings) or not shape.within(floor) or part == "fridge" and layout.in_threshold(shape)):
                return s, at
        return None, None

    for part, width in parts:
        type = {"sink": lambda: layout.catalog.cabinet(SINK_M), "counter": lambda: layout.catalog.cabinet(floor5(width)),
                "dishwasher": lambda: "counter_dishwasher", "range": lambda: "cooker", "fridge": lambda: stood(layout, width)}[part]()
        start, at = module(part, type, s)
        if start is None and part == "fridge" and width > NARROW_FRIDGE_M:
            type = stood(layout, NARROW_FRIDGE_M)
            start, at = module(part, type, s)
        if start is None:
            break
        placements.append((part, type, at))
        s = start + span(layout, type)
    return placements


def stood(layout, width):
    """A fridge from the catalogues that fills the run's slot, else the one drawn to it."""
    for type in layout.shuffled("fridge_unit"):
        (x0, y0), (x1, y1) = layout.catalog.bounds(type)
        if width - FRIDGE_SLACK_M <= y1 - y0 <= width and x1 - x0 <= COUNTER_DEPTH_M + FRIDGE_SLACK_M:
            return type
    return layout.catalog.fridge(width)


def stove(layout, range_id, at, edge, top):
    layout.add("stove", type="smart_stove", at=[*np.round(at[:2], 3), top], heats=range_id)
    pan = np.array(at[:2]) + edge.inward * 0.12 + edge.along * 0.15
    layout.put("stove_pan", "frying_pan", (*pan, top + 0.001), edge.yaw_deg + 90, solid=False)
    hood(layout, range_id, at, edge)


def appliance(layout, counter, at, edge, top):
    """A kettle or a toaster at the back of the worktop, which a kitchen in use has."""
    type = next(iter(layout.shuffled("worktop_appliance")), None)
    if type:
        back = layout.catalog.bounds(counter)[0][0] - layout.catalog.bounds(type)[0][0]
        spot = np.array(at[:2]) + edge.inward * back
        layout.put("kitchen_appliance", type, (*np.round(spot, 3), top), edge.yaw_deg, solid=False)


def hood(layout, range_id, at, edge):
    """The extractor over a cooker, high enough to stand at the hob under it."""
    (_, y0), (_, y1) = layout.catalog.bounds(layout.placed[range_id].type)
    type = layout.catalog.hood(floor5(y1 - y0))
    (x0, _), _ = layout.catalog.bounds(type)
    spot = edge.point(float(np.dot(np.array(at[:2]) - edge.start, edge.along)), GAP_M - x0)
    on_wall(layout, "kitchen_hood", type, (type, (*spot, HOOD_M), edge.yaw_deg), HOOD_M)
