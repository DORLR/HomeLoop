"""What hangs on a wall above a piece of furniture, and the plug behind a lamp."""
import numpy as np
from shapely.geometry import Point

from furnish.layout import GAP_M
from furnish.shapes import direction, edges, turn

ART_GAP_M = 0.25
# No picture hangs lower than this, however low the piece it hangs over
ART_LOW_M = 1.0


def plugged(layout, item, room):
    placed = layout.placed[item]
    behind = Point(np.array(placed.at[:2]) - direction(placed.yaw_deg) * 0.1)
    edge = min(edges(layout.plan.rooms[room].shape), key=lambda edge: edge.distance(behind))
    s = float(np.clip(np.dot(np.array(behind.coords[0]) - edge.start, edge.along), 0.1, edge.length - 0.1))
    layout.add(f"{item}_plug", type="smart_plug", at=[*np.round(edge.point(s, 0.02), 3), 0.3], yaw_deg=turn(edge.yaw_deg), powers=[item])


def on_wall(layout, name, type, anchor, z):
    if not clear_wall(layout, type, anchor, z):
        return None
    return layout.put(name, type, hung_at(layout, type, anchor, z), anchor[2], solid=False)


def hung_at(layout, type, anchor, z):
    """Square behind the anchor, slid back from it until the wall stops it."""
    anchor_type, at, yaw = anchor
    (x0, _), _ = layout.catalog.bounds(anchor_type)
    (art_x0, _), _ = layout.catalog.bounds(type)
    return layout.snug(type, (*(np.array(at[:2]) + direction(yaw) * (x0 - art_x0)), z), yaw)


def stands_to(layout, anchor):
    """How high the anchor reaches, counting what stands on it: a clock hangs above the television, not behind it."""
    anchor_type, at, yaw = anchor
    top = at[2] + layout.catalog.top(anchor_type)
    shape = layout.footprint(anchor_type, at, yaw)
    return max([top] + [placed.at[2] + layout.catalog.top(placed.type) for placed in layout.placed.values()
                        if placed.at[2] >= top - ART_GAP_M
                        and layout.footprint(placed.type, placed.at, placed.yaw_deg).intersects(shape)])


def clear_wall(layout, type, anchor, z):
    """A wall item hangs on a wall, crosses no way through it, no window below its top, and nothing standing at its height."""
    shape = layout.footprint(type, hung_at(layout, type, anchor, z), anchor[2]).buffer(0.01)
    top = z + layout.catalog.top(type)
    if (shape.distance(layout.wall_shapes) > GAP_M or any(shape.intersects(way) for way in layout.thresholds)
            or any(shape.intersects(window) for window, sill in layout.windows if sill < top)):
        return False
    return not any(shape.intersects(layout.footprint(placed.type, placed.at, placed.yaw_deg))
                   for placed in layout.placed.values()
                   if placed.at[2] < top and placed.at[2] + layout.catalog.top(placed.type) > z)


def hangs(layout, room, type, z):
    return z + layout.catalog.top(type) <= layout.plan.rooms[room].ceiling_m - ART_GAP_M


def span(layout, type):
    (_, y0), (_, y1) = layout.catalog.bounds(type)
    return y1 - y0


def art_above(layout, room, name, anchor, role="art", z=None):
    anchor_type = anchor[0]
    z = z if z is not None else max(stands_to(layout, anchor) + ART_GAP_M, ART_LOW_M)
    type = next((type for type in layout.shuffled(role) if hangs(layout, room, type, z) and span(layout, type) <= span(layout, anchor_type)
                 and clear_wall(layout, type, anchor, z)), None)
    return on_wall(layout, name, type, anchor, z) if type else None
