"""Furniture by room kind."""
from math import atan2, degrees

import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

from furnish.layout import GAP_M
from furnish.openings import front_entrance
from furnish.shapes import centred, direction
from furnish.walls import art_above, clear_wall, hangs, on_wall, plugged, span
from swiss_dwellings import PORCH_M

TV_NEAR_M = 1.8
TV_ABOVE_M = 0.25
TV_FAR_M = 5.0
TABLE_GAP_M = 0.45
# Room behind a pulled-out chair, and how far a chair tucks under its table
SEAT_M = 0.45
CHAIR_TUCK_M = 0.075
# How far along a desk its lamp stands, where the desk is wide enough for it
LAMP_ASIDE_M = 0.6
PLACE_M = 0.6
# Sofas tried against a television: a wall with no console opposite the first few has none opposite the rest
SOFA_TRIES = 3
# Tables tried smallest first where a room is only a fallback: if these do not fit, larger ones will not
SMALLEST_TRIES = 3
WARDROBE_M = (2.0, 1.5, 1.0)
# A living room or a kitchen this large seats a table of its own
SEATS_TABLE_M2 = 26
# The flat tops a home leaves something standing on
SURFACE_LOW_M = 0.3
SURFACE_HIGH_M = 1.4
DRESSED = {"cabinet", "console_table", "dresser", "nightstand", "side_table", "coffee_table", "table", "media_console"}


def longest(edge, s, width):
    return -edge.length, centred(edge, s, width)


def cornered(edge, s, width):
    return min(s, edge.length - s - width)


def widest(edge, s, width):
    return -edge.length


def smallest(layout, types):
    return sorted(types, key=lambda type: layout.footprint(type, (0, 0, 0), 0).area)[:SMALLEST_TRIES]


def furniture(layout):
    rules = {"living_room": living_room, "dining_room": dining_room, "bedroom": bedroom, "office": office, "storeroom": storeroom,
             "hallway": hallway, "balcony": outdoors, "loggia": outdoors, "terrace": outdoors, "garden": outdoors,
             "patio": outdoors, "winter_garden": outdoors, "porch": porch}
    for id, room in sorted(layout.plan.rooms.items(), key=lambda item: -item[1].shape.area):
        if room.kind in rules:
            rules[room.kind](layout, id, room)
    eating = sorted((id for id, room in layout.plan.rooms.items() if room.kind in ("kitchen", "living_room")),
                    key=lambda id: layout.plan.rooms[id].kind != "kitchen")
    for place in (lambda id: dining_room(layout, id, layout.plan.rooms[id], fallback=True), lambda id: wall_table(layout, id)):
        for id in eating:
            if "dining_table" not in layout.placed:
                place(id)
    for id in eating:
        room = layout.plan.rooms[id]
        if room.kind == "kitchen" and room.shape.area > SEATS_TABLE_M2 and not tabled(layout, id):
            dining_room(layout, id, room)


def tabled(layout, room):
    """Whether a table to eat at stands in the room."""
    return any(id.startswith("dining_table") and layout.room_of(placed.at[:2]) == room for id, placed in layout.placed.items())


def living_room(layout, id, room):
    sofa_type, sofa, console_type, console = sofa_and_tv(layout, id)
    if sofa:
        layout.put("sofa", sofa_type, *sofa)
        if console:
            layout.put("media_console", console_type, *console)
            z = layout.catalog.top(console_type) + TV_ABOVE_M
            screen = next((type for type in layout.shuffled("tv") if span(layout, type) <= span(layout, console_type)
                           and hangs(layout, id, type, z) and clear_wall(layout, type, (console_type, *console), z)), "wall_tv")
            if on_wall(layout, "tv", screen, (console_type, *console), z):
                plugged(layout, "tv", id)
        facing = direction(sofa[1])
        front = np.array(sofa[0][:2]) + facing * (layout.catalog.bounds(sofa_type)[1][0] + TABLE_GAP_M)
        table_type, table = layout.fit("coffee_table", lambda type: ahead(layout, id, type, front, sofa[1]))
        if table:
            layout.put("coffee_table", table_type, *table)
            rug = np.array(table[0][:2]) + facing * 0.2
            mat = next((type for type in layout.shuffled("rug")
                        if layout.footprint(type, (*rug, 0.0), sofa[1] + 90).within(room.shape)), None)
            if mat:
                layout.put("living_room_rug", mat, (*rug, 0.003), sofa[1] + 90, solid=False)
        lamp_type, lamp = layout.fit("floor_lamp", lambda type: layout.against(id, type, lambda edge, s, width: Point(edge.point(s + width / 2)).distance(Point(sofa[0][:2])), front_m=0.3))
        if lamp:
            layout.put("floor_lamp", lamp_type, *lamp)
            plugged(layout, "floor_lamp", id)
        art_above(layout, id, "living_room_painting", (sofa_type, *sofa))
        if console:
            art_above(layout, id, "living_room_clock", (console_type, *console), role="clock")
        sitting = [layout.footprint(layout.placed[name].type, layout.placed[name].at, layout.placed[name].yaw_deg) for name in ("sofa", "coffee_table") if name in layout.placed]
        layout.reserved.append(unary_union(sitting).convex_hull)
    if not any(each.kind == "bedroom" for each in layout.plan.rooms.values()):
        bedroom(layout, id, room)
    if room.shape.area > SEATS_TABLE_M2 and not any(each.kind == "dining_room" for each in layout.plan.rooms.values()):
        dining_room(layout, id, room)
    plant_type, plant = layout.fit("plant", lambda type: layout.against(id, type, cornered, front_m=0.3))
    if plant:
        layout.put("living_room_plant", plant_type, *plant)
    if room.shape.area > 22:
        chair_type, chair = layout.fit("armchair", lambda type: layout.against(id, type, centred, front_m=0.8))
        if chair:
            layout.put("armchair", chair_type, *chair)
    if room.shape.area > 20:
        perch_type, perch = layout.fit("perch", lambda type: layout.against(id, type, centred, front_m=0.6))
        if perch:
            layout.put("living_room_perch", perch_type, *perch)
    if room.shape.area > 18:
        press_type, press = layout.fit("cupboard", lambda type: layout.against(id, type, centred, front_m=0.7))
        if press:
            layout.put("living_room_cupboard", press_type, *press)


def ahead(layout, room, type, front, yaw_deg):
    at = (*(front - direction(yaw_deg) * layout.catalog.bounds(type)[0][0]), 0.0)
    return (at, yaw_deg) if layout.free(layout.footprint(type, at, yaw_deg), room) else None


def sofa_and_tv(layout, room):
    for sofa_type in layout.shuffled("sofa")[:SOFA_TRIES]:
        sofa = layout.against(room, sofa_type, longest, front_m=1.0)
        console_type, console = layout.fit("media_console", lambda type: tv_clear(layout, type, opposite(layout, room, type, sofa, 1.2, tv_top(layout, type)))) if sofa else (None, None)
        if console:
            return sofa_type, sofa, console_type, console
    console_type, console = layout.fit("media_console", lambda type: tv_clear(layout, type, layout.against(room, type, longest, front_m=1.2, top_m=tv_top(layout, type))))
    sofa_type, sofa = layout.fit("sofa", lambda type: opposite(layout, room, type, console, 1.0)) if console else (None, None)
    if sofa:
        return sofa_type, sofa, console_type, console
    if console:
        layout.solid.append(layout.footprint(console_type, *console))
        sofa_type, sofa = anywhere(layout, room)
        layout.solid.pop()
        return sofa_type, sofa, console_type, console
    return (*anywhere(layout, room), None, None)


def anywhere(layout, room):
    """A sofa against any wall: one of those drawn, else one of the smallest there are, under a window if need be."""
    sofa_type, sofa = layout.fit("sofa", lambda type: layout.against(room, type, longest, front_m=1.0))
    if sofa:
        return sofa_type, sofa
    return next(((type, found) for type in smallest(layout, layout.pool("sofa")) if (found := layout.against(room, type, longest, front_m=1.0, top_m=0.0))), (None, None))


def tv_clear(layout, console_type, spot):
    """A console spot where the television above it, wider than the console, covers no window and no doorway."""
    return spot if spot and clear_wall(layout, "wall_tv", (console_type, *spot), layout.catalog.top(console_type) + TV_ABOVE_M) else None


def tv_top(layout, console_type):
    return layout.catalog.top(console_type) + TV_ABOVE_M + layout.catalog.top("wall_tv")


def opposite(layout, room, type, anchor, front_m, top_m=None):
    facing = direction(anchor[1])
    lateral = np.array([-facing[1], facing[0]])
    found = layout.against(room, type, lambda edge, s, width: (np.dot(edge.inward, facing) > -0.99,
                           abs(np.dot(edge.point(s + width / 2) - np.array(anchor[0][:2]), lateral))), front_m=front_m, top_m=top_m)
    if not found or np.dot(direction(found[1]), facing) > -0.99:
        return None
    distance = abs(np.dot(np.array(found[0][:2]) - np.array(anchor[0][:2]), facing))
    return found if TV_NEAR_M < distance < TV_FAR_M else None


def dining_room(layout, id, room, fallback=False):
    chair = layout.shuffled("dining_chair")[0]
    (chair_x0, _), (chair_x1, _) = layout.catalog.bounds(chair)
    tables = layout.shuffled("dining_table")
    for type in smallest(layout, tables) if fallback else tables:
        for table in layout.middle(id, type, chair_x1 - chair_x0 - CHAIR_TUCK_M):
            chairs = chairs_around(layout, type, chair, *table)
            pieces = unary_union([layout.footprint(type, *table)] + [layout.footprint(chair, *spot) for spot in chairs])
            if not layout.in_doorway(pieces) and layout.passable(pieces):
                seat_table(layout, type, table, chair, chairs)
                return


def wall_table(layout, id):
    """A table against a wall with chairs along its open side, as a small kitchen has one."""
    chair = layout.shuffled("dining_chair")[0]
    (chair_x0, _), (chair_x1, _) = layout.catalog.bounds(chair)
    for type in smallest(layout, layout.shuffled("dining_table")):
        spot = layout.against(id, type, lambda edge, s, width: 0.0, front_m=chair_x1 - chair_x0 + SEAT_M)
        if not spot:
            continue
        (x0, y0), (x1, y1) = layout.catalog.bounds(type)
        facing, along = direction(spot[1]), direction(spot[1] + 90)
        count = max(1, int((y1 - y0) // PLACE_M))
        reach = x1 + chair_x1 - CHAIR_TUCK_M
        chairs = [((*(np.array(spot[0][:2]) + facing * reach + along * seat), 0.0), spot[1] + 180)
                  for seat in (np.arange(count) - (count - 1) / 2) * PLACE_M]
        pieces = unary_union([layout.footprint(type, *spot)] + [layout.footprint(chair, *each) for each in chairs])
        if layout.in_doorway(pieces) or not layout.passable(pieces):
            continue
        seat_table(layout, type, spot, chair, chairs)
        return


def seat_table(layout, type, table, chair, chairs):
    layout.put("dining_table", type, *table)
    layout.put("dining_centrepiece", layout.shuffled("centrepiece")[0], (*table[0][:2], layout.catalog.top(type)), 0.0, solid=False)
    for index, spot in enumerate(chairs):
        layout.put(f"dining_chair_{index + 1}", chair, *spot)


def chairs_around(layout, type, chair, at, yaw_deg):
    (x0, y0), (x1, y1) = layout.catalog.bounds(type)
    depth, length = sorted((x1 - x0, y1 - y0))
    if x1 - x0 > y1 - y0:
        yaw_deg += 90
    across, along = direction(yaw_deg), direction(yaw_deg + 90)
    count = max(1, int(length // PLACE_M))
    seats = (np.arange(count) - (count - 1) / 2) * PLACE_M
    reach = depth / 2 + layout.catalog.bounds(chair)[1][0] - CHAIR_TUCK_M
    return [((*(np.array(at[:2]) + across * side * reach + along * seat), 0.0), yaw_deg + (0 if side < 0 else 180))
            for side in (-1, 1) for seat in seats]


def beds(layout, id, room, attempt):
    """The first bed drawn that leaves a wall for a wardrobe, else the first that fits at all, else a single bed under a window."""
    fitting = None
    for role in ("double_bed", "single_bed") if room.shape.area >= 11 else ("single_bed",):
        for type in layout.shuffled(role):
            spot = attempt(type)
            if not spot:
                continue
            fitting = fitting or (type, spot)
            layout.solid.append(layout.footprint(type, *spot))
            room_left = layout.against(id, layout.catalog.wardrobe(WARDROBE_M[-1]), widest, front_m=0.8)
            layout.solid.pop()
            if room_left:
                return type, spot
    return fitting or next(((type, spot) for type in layout.shuffled("single_bed") if (spot := attempt(type, 0.0))), (None, None))


def bedroom(layout, id, room):
    attempt = lambda type, top_m=None: layout.against(id, type, lambda edge, s, width: (-min(edge.length, width + 1.2), centred(edge, s, width)), front_m=0.7, top_m=top_m)
    bed_type, bed = beds(layout, id, room, attempt)
    if not bed:
        return
    primary = id in ("primary_bedroom", "living_room")
    layout.put("primary_bed" if primary else f"{id}_bed", bed_type, *bed)
    facing, side = direction(bed[1]), direction(bed[1] + 90)
    (x0, y0), (_, y1) = layout.catalog.bounds(bed_type)
    stand, lamp_type = layout.shuffled("nightstand")[0], layout.shuffled("table_lamp")[0]
    (stand_x0, stand_y0), (_, stand_y1) = layout.catalog.bounds(stand)
    for label, sign, edge in (("left", 1, y1), ("right", -1, y0)):
        spot = np.array(bed[0][:2]) + side * (edge + sign * (0.05 + (stand_y1 - stand_y0) / 2)) + facing * (x0 - stand_x0)
        if not layout.free(layout.footprint(stand, (*spot, 0.0), bed[1]), id):
            continue
        layout.put(f"{id}_nightstand", stand, (*spot, 0.0), bed[1])
        lamp = layout.put(f"{id}_lamp", lamp_type, (*spot, layout.catalog.top(stand)), bed[1], solid=False)
        plugged(layout, lamp, id)
    art_above(layout, id, f"{id}_picture", (bed_type, *bed))
    if f"{id}_wardrobe" not in layout.placed:
        closet, spot = layout.fit("closet", lambda type: layout.against(id, type, widest, front_m=0.8))
        for width in [] if spot else WARDROBE_M:
            closet = layout.catalog.wardrobe(width)
            spot = layout.against(id, closet, widest, front_m=0.8)
            if spot:
                break
        if spot:
            layout.put(f"{id}_wardrobe", closet, *spot)
    if f"{id}_wardrobe" not in layout.placed:
        press_type, press = layout.fit("cupboard", lambda type: layout.against(id, type, widest, front_m=0.8))
        if press:
            layout.put(f"{id}_cupboard", press_type, *press)
    if primary or f"{id}_wardrobe" not in layout.placed:
        dresser_type, dresser = layout.fit("dresser", lambda type: layout.against(id, type, widest, front_m=0.7))
        if dresser:
            layout.put(f"{id}_dresser", dresser_type, *dresser)


def office(layout, id, room):
    chair_type = layout.shuffled("desk_chair")[0]
    desk_type, desk = layout.fit("desk", lambda type: desk_spot(layout, id, type, chair_type))
    if desk:
        layout.put("desk", desk_type, *desk)
        top = layout.catalog.top(desk_type)
        layout.put("desk_chair", chair_type, *pulled_up(layout, desk_type, chair_type, desk))
        layout.put("laptop", "laptop", (*desk[0][:2], top), desk[1], solid=False)
        (_, y0), (_, y1) = layout.catalog.bounds(desk_type)
        aside = max(min(LAMP_ASIDE_M, (y1 - y0) / 2 - 0.2), 0.0)
        lamp = layout.put("desk_lamp", layout.shuffled("table_lamp")[0], (*(np.array(desk[0][:2]) + direction(desk[1] + 90) * aside), top), desk[1] + 180, solid=False)
        plugged(layout, lamp, id)
    shelf_type, shelf = layout.fit("bookshelf", lambda type: layout.against(id, type, centred, front_m=0.7))
    if shelf:
        layout.put("bookshelf", shelf_type, *shelf)


def desk_spot(layout, room, type, chair_type):
    """A desk against a wall whose chair, pulled up to it, stands clear of the doors."""
    desk = layout.against(room, type, centred, front_m=0.9)
    return desk if desk and layout.free(layout.footprint(chair_type, *pulled_up(layout, type, chair_type, desk)), room) else None


def pulled_up(layout, desk_type, chair_type, desk):
    stands = layout.catalog.bounds(desk_type)[1][0] + layout.catalog.bounds(chair_type)[1][0]
    return (*(np.array(desk[0][:2]) + direction(desk[1]) * stands), 0.0), desk[1] + 180


def storeroom(layout, id, room):
    for index in range(2):
        shelf_type, shelf = layout.fit("shelving", lambda type: layout.against(id, type, longest, front_m=0.55))
        if not shelf:
            break
        layout.put(f"{id}_shelving" if not index else f"{id}_shelving_{index + 1}", shelf_type, *shelf)


def hallway(layout, id, room):
    console_type, console = layout.fit("console", lambda type: layout.against(id, type, longest, front_m=0.7))
    if console:
        layout.put(f"{id}_console", console_type, *console)
        art_above(layout, id, f"{id}_mirror", (console_type, *console), role="mirror")
    rack_type, rack = layout.fit("coat_rack", lambda type: layout.against(id, type, cornered, front_m=0.5))
    if rack:
        layout.put(f"{id}_coat_rack", rack_type, *rack)
    if not console and room.shape.area > 4:
        art_type, art = layout.fit("art", lambda type: hangs(layout, id, type, 1.2) and layout.against(id, type, longest, front_m=0.0, height_m=1.2))
        if art:
            layout.put(f"{id}_picture", art_type, *art, solid=False)


def porch(layout, id, room):
    entrance, outward = front_entrance(layout)
    middle, wall = entrance.offset_m + entrance.width_m / 2, entrance.wall.thickness / 2
    out = entrance.wall.across * outward
    layout.put("porch_mat", "doormat", (*entrance.point(middle, outward * (wall + 0.3)), 0.003), degrees(atan2(out[1], out[0])), solid=False)
    bench_type, bench = layout.fit("porch_bench", lambda type: beside_door(layout, room, entrance, outward, type))
    if bench:
        layout.put("porch_bench", bench_type, *bench)


def beside_door(layout, room, entrance, outward, type):
    """Where a bench stands to one side of the door, turned to face it."""
    middle, wall = entrance.offset_m + entrance.width_m / 2, entrance.wall.thickness / 2
    (_, _), (x1, y1) = layout.catalog.bounds(type)
    for side in (-1, 1):
        at = (*entrance.point(middle + side * (PORCH_M[0] / 2 - x1 - GAP_M), outward * (wall + y1 + GAP_M)), 0.0)
        facing = -side * entrance.wall.along
        yaw = degrees(atan2(facing[1], facing[0]))
        bench = layout.footprint(type, at, yaw)
        if bench.within(room.shape.buffer(0.03)) and not bench.intersects(unary_union(layout.solid)) and not layout.in_doorway(bench):
            return at, yaw


def outdoors(layout, id, room):
    if room.shape.area >= 4:
        table_type, table = layout.fit("outdoor_table", lambda type: next(layout.middle(id, type, SEAT_M), None))
        if table:
            layout.put(f"{id}_table", table_type, *table)
            facing(layout, id, layout.shuffled("outdoor_chair")[0], table_type, table, f"{id}_chair")
    if room.shape.area >= 3:
        plant_type, plant = layout.fit("plant", lambda type: layout.against(id, type, cornered, front_m=0.4))
        if plant:
            layout.put(f"{id}_plant", plant_type, *plant)


def facing(layout, room, seat_type, table_type, table, name):
    """A chair either side of a table, turned to face it."""
    at, yaw = table
    (_, y0), (_, y1) = layout.catalog.bounds(table_type)
    (seat_x0, _), _ = layout.catalog.bounds(seat_type)
    reach = (y1 - y0) / 2 - seat_x0 + CHAIR_TUCK_M
    for index, side in enumerate((1, -1)):
        along = direction(yaw + 90) * side
        spot = (*(np.array(at[:2]) + along * reach), 0.0)
        turned = degrees(atan2(-along[1], -along[0]))
        if layout.free(layout.footprint(seat_type, spot, turned), room):
            layout.put(name if not index else f"{name}_{index + 1}", seat_type, spot, turned)


def dressing(layout):
    """Something on the surfaces that are bare: a home keeps more on its sideboards than a lamp."""
    for id, placed in list(layout.placed.items()):
        top = layout.catalog.top(placed.type)
        if placed.at[2] > 0.05 or not SURFACE_LOW_M <= top <= SURFACE_HIGH_M:
            continue
        if layout.catalog.entries.get(placed.type, {}).get("label") not in DRESSED:
            continue
        shape = layout.footprint(placed.type, placed.at, placed.yaw_deg)
        if any(other.at[2] >= top - 0.02 and shape.contains(Point(other.at[:2])) for other in layout.placed.values()):
            continue
        piece = next((type for type in layout.shuffled("ornament")
                      if layout.footprint(type, placed.at, placed.yaw_deg).within(shape.buffer(-0.02))), None)
        if piece:
            layout.put(f"{id}_ornament", piece, (*placed.at[:2], top), placed.yaw_deg, solid=False)
