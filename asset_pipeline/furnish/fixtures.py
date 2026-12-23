"""Bathroom fittings and the laundry, in the slots the source drew or where a home needs them."""
import numpy as np
from shapely.geometry import Point
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from furnish.kitchen import kitchen
from furnish.layout import FRONT_M, GAP_M, flush, open_ahead
from furnish.shapes import direction, edges, floor5
from furnish.walls import art_above, span

# The source sometimes gives two slots for one fitting; the second would stand inside the first
SLOT_CLASH_M2 = 0.02
SLIDE_M = 0.15
TUB_LONG_M = 1.2
TRAY_M = 0.7
SLIVER_M = 0.4
# The fixtures a bathroom can hold
WET = ("toilet", "sink", "shower", "bathtub")
# A fitting drawn for the slot may overrun it by this much and still be the one to use
FIT_SLACK_M = 0.03
# How many of the fittings that fit a slot are tried before the drawn one
REAL_TRIES = 4
# The rim of a basin a home hangs on its wall rather than stands on the floor
BASIN_TOP_M = 0.85
# A towel is hung where a hand reaches it, whatever it hangs beside
TOWEL_M = 1.15
# What a fitting leaves between its top and the ceiling
CEILING_GAP_M = 0.05


def fixtures(layout):
    kitchens = {}
    for slot in layout.plan.slots:
        room = layout.room_of(slot.shape.representative_point())
        if room is None or (slot.kind == "sink" and layout.plan.rooms[room].kind == "kitchen"):
            continue
        if slot.kind == "kitchen":
            kitchens.setdefault(room, []).append(slot.shape)
        elif slot.kind == "washer":
            laundry(layout, room, slot.shape)
        else:
            fixture(layout, room, slot)
    for id, room in layout.plan.rooms.items():
        if room.kind == "kitchen":
            kitchens.setdefault(id, [])
    for room, shapes in kitchens.items():
        kitchen(layout, room, shapes)
        bin(layout, room)
    fittings(layout)
    hangings(layout)


def fittings(layout):
    """A toilet and a basin for a bathroom the source left empty, and a shower if the home has none."""
    baths = sorted((id for id, room in layout.plan.rooms.items() if room.kind == "bathroom"),
                   key=lambda id: -layout.plan.rooms[id].shape.area)
    fitted = lambda id, kinds: any(f"{id}_{kind}" in layout.placed for kind in kinds)
    for id in baths:
        if not fitted(id, WET):
            for kind in ("toilet", "sink"):
                fit(layout, id, kind)
    for kind in ("toilet", "sink"):
        if not any(fitted(id, (kind,)) for id in baths):
            next((id for id in baths if fit(layout, id, kind)), None)
    if not any(fitted(id, ("shower", "bathtub")) for id in baths):
        next((id for id in baths if fit(layout, id, "shower")), None)


def bin(layout, room):
    """Somewhere to put the rubbish, which a kitchen has."""
    type, spot = layout.fit("bin", lambda type: layout.against(room, type, lambda edge, s, width: 0.0, front_m=0.3))
    if spot:
        layout.put(f"{room}_bin", type, *spot)


def hangings(layout):
    """A mirror over a basin and a rail for the towels, which every washroom has."""
    for id, room in layout.plan.rooms.items():
        if room.kind != "bathroom":
            continue
        basin = layout.placed.get(f"{id}_sink")
        if basin:
            art_above(layout, id, f"{id}_mirror", (basin.type, basin.at, basin.yaw_deg), role="mirror")
        for key in (f"{id}_bathtub", f"{id}_toilet"):
            rail = layout.placed.get(key)
            if rail and art_above(layout, id, f"{id}_towel_rack", (rail.type, rail.at, rail.yaw_deg), role="towel_rack", z=TOWEL_M):
                break


def real(layout, room, role, width, depth):
    """The fittings the catalogues hold that fit the slot the source drew and stand under its ceiling, largest first."""
    tall = (layout.plan.rooms[room].ceiling_m or 2.4) - CEILING_GAP_M
    fits = [type for type in layout.pool(role)
            if span(layout, type) <= width + FIT_SLACK_M and deep(layout, type) <= depth + FIT_SLACK_M
            and layout.catalog.top(type) <= tall]
    return sorted(fits, key=lambda type: -span(layout, type) * deep(layout, type))[:REAL_TRIES]


def shallowest(layout, role, width):
    """The shallowest fitting as wide as a slot, for a slot drawn shallower than any the catalogues hold."""
    return sorted((type for type in layout.pool(role) if span(layout, type) <= width + FIT_SLACK_M), key=lambda type: deep(layout, type))[:1]


def deep(layout, type):
    (x0, _), (x1, _) = layout.catalog.bounds(type)
    return x1 - x0


def fit(layout, room, kind):
    sizes = {"toilet": real(layout, room, "wc", 0.8, 0.8) + ["toilet"],
             "sink": real(layout, room, "basin", 0.8, 0.6) + real(layout, room, "wall_basin", 0.8, 0.6) + [layout.catalog.vanity(0.6), layout.catalog.vanity(0.45)],
             "shower": real(layout, room, "shower", 0.9, 0.9) + [layout.catalog.shower(0.9, 0.9), layout.catalog.shower(0.8, 0.8)]}[kind]
    type, spot = next(((type, spot) for type in sizes if (spot := layout.against(room, type, lambda edge, s, width: 0.0))), (None, None))
    if not spot:
        return False
    at, yaw = (*spot[0][:2], hung(layout, kind, type)), spot[1]
    layout.put(f"{room}_{kind}", type, at, yaw)
    layout.keepout.append(layout.footprint(type, at, yaw, FRONT_M))
    if kind == "sink":
        (x0, _), _ = layout.catalog.bounds(type)
        (_, y0), (_, y1) = layout.catalog.bounds(type)
        soap = np.array(at[:2]) + direction(yaw) * (x0 + 0.15) + direction(yaw + 90) * min(0.2, (y1 - y0) / 2 - 0.08)
        layout.put(f"{room}_soap", "soap_dispenser", (*np.round(soap, 3), at[2] + layout.catalog.top(type)), yaw, solid=False)
    return True


def hung(layout, kind, type):
    """A basin the catalogues hold as a wall unit hangs at the height a home fixes it; the rest stand."""
    return round(BASIN_TOP_M - layout.catalog.top(type), 3) if kind == "sink" and type in layout.pool("wall_basin") else 0.0


def fixture(layout, room, slot):
    back, depth = back_edge(layout, slot.shape, short=slot.kind == "toilet")
    width = floor5(back.length)
    kind = fitting(slot.kind, width, floor5(depth))
    if kind is None or f"{room}_{kind}" in layout.placed:
        return
    sizes = {
        "toilet": lambda: real(layout, room, "wc", width, depth) + ["toilet"],
        "sink": lambda: real(layout, room, "basin", width, depth)
                        + (real(layout, room, "wall_basin", width, depth) + shallowest(layout, "wall_basin", width) if back.segment().within(layout.backing) else [])
                        + [layout.catalog.vanity(each) for each in np.arange(min(max(width, 0.5), 1.4), 0.39, -0.05)],
        "shower": lambda: real(layout, room, "shower", width, depth) + [layout.catalog.shower(width, max(floor5(depth), TRAY_M))],
        "bathtub": lambda: real(layout, room, "bath", width, depth) + [layout.catalog.bathtub(width, floor5(depth))],
        "wardrobe": lambda: [layout.catalog.wardrobe(width)],
    }[kind]()
    beyond, doorways, options = slot.shape.buffer(FIT_SLACK_M), unary_union(layout.passages + layout.swings), []
    for type in sizes:
        s = (back.length - span(layout, type)) / 2
        at, yaw = seated(layout, room, type, back, s)
        shape = layout.footprint(type, at, yaw)
        if overrun(layout, shape) <= SLOT_CLASH_M2:
            options.append((round(shape.difference(beyond).intersection(doorways).area, 2), type, s, at, yaw))
    if not options:
        return
    _, type, s, at, yaw = min(options, key=lambda option: option[0])
    at = (*at[:2], hung(layout, kind, type))
    layout.put(f"{room}_{kind}", type, at, yaw)
    layout.keepout.append(layout.footprint(type, at, yaw, FRONT_M))
    if kind == "sink":
        slid = np.dot(np.subtract(at[:2], flush(layout, type, back, s)[0][:2]), back.inward)
        aside = min(0.2, span(layout, type) / 2 - 0.08)
        layout.put(f"{room}_soap", "soap_dispenser", (*back.point(back.length / 2 - aside, 0.15 + slid), at[2] + layout.catalog.top(type)), yaw, solid=False)


def overrun(layout, shape):
    """How much of a fitting stands in another piece or off the floor."""
    return shape.intersection(unary_union(layout.solid)).area + shape.difference(layout.floor).area


def fitting(kind, long, deep):
    """What a bath or shower slot holds: a bath if it is long enough, else a tray, and nothing in a sliver."""
    if kind not in ("bathtub", "shower"):
        return kind
    if min(long, deep) < SLIVER_M:
        return None
    if kind == "bathtub" and long >= TUB_LONG_M:
        return "bathtub"
    return "shower" if max(long, deep) >= TRAY_M else None


def seated(layout, room, type, back, s):
    """Against a slot's back edge, slid off it only as far as keeps the most of it in the room."""
    (x0, _), (_, y1) = layout.catalog.bounds(type)
    shape = layout.plan.rooms[room].shape
    spots = [(*back.point(s + y1, GAP_M + off - x0), 0.0) for off in sorted(np.arange(-SLIDE_M, SLIDE_M + 1e-6, 0.01), key=abs)]
    return min(spots, key=lambda at: round(layout.footprint(type, at, back.yaw_deg).difference(shape).area, 3)), back.yaw_deg


def back_edge(layout, shape, short=False):
    """A fixture's back: a long side, or a short one for a toilet; the best backed, then the most open in front."""
    sides = list(edges(orient(shape.minimum_rotated_rectangle, 1.0), shortest_m=0.0))
    longest = max(side.length for side in sides)
    deep = lambda side: max(other.length for other in sides if abs(np.dot(other.along, side.along)) < 0.5)
    back = max(sides, key=lambda side: (open_ahead(layout, side) >= deep(side) + FRONT_M, (side.length < longest * 0.9) == short,
                                        round(side.segment().intersection(layout.backing).length / side.length, 1), open_ahead(layout, side)))
    return back, deep(back)


def laundry(layout, room, shape):
    back, _ = back_edge(layout, shape)
    (_, y0), (x1, y1) = layout.catalog.bounds("washer")
    at, yaw = seated(layout, room, "washer", back, (back.length - (y1 - y0)) / 2)
    if overrun(layout, layout.footprint("washer", at, yaw)) > SLOT_CLASH_M2:
        return
    washer = layout.put("washing_machine", "washer", at, yaw)
    dryer = layout.put("tumble_dryer", "dryer", (*at[:2], layout.catalog.top("washer")), yaw, solid=False)
    layout.add("washer", type="smart_washer", appliance=washer)
    layout.add("dryer", type="smart_dryer", appliance=dryer)
    layout.keepout.append(layout.footprint("washer", at, yaw, FRONT_M + 0.3))
    sensor = np.array(at[:2]) + direction(yaw) * (x1 + 0.1)
    layout.add("laundry_leak_sensor", type="leak_sensor", at=[*np.round(sensor, 3), 0.0])


def basket(layout):
    """A laundry basket by the washer, clear of the walkways."""
    if "washing_machine" not in layout.placed:
        return
    at = layout.placed["washing_machine"].at
    room = layout.room_of(Point(at[:2]))
    halls = sorted((id for id, each in layout.plan.rooms.items() if each.kind == "hallway"), key=lambda id: layout.plan.rooms[id].shape.distance(Point(at[:2])))
    for place in [room, *halls]:
        spot = layout.against(place, "laundry_basket", lambda edge, s, width: Point(edge.point(s + width / 2)).distance(Point(at[:2])), front_m=0.3)
        if spot:
            layout.put("laundry_basket", "laundry_basket", *spot)
            return
