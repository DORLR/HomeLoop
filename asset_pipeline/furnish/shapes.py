"""Geometry of room outlines: their edges, bands off an opening and turns."""
from dataclasses import dataclass
from math import atan2, degrees

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import polylabel


@dataclass
class Edge:
    start: np.ndarray
    along: np.ndarray
    inward: np.ndarray
    length: float

    @property
    def yaw_deg(self):
        return degrees(atan2(self.inward[1], self.inward[0]))

    def point(self, s, depth=0.0):
        return self.start + self.along * s + self.inward * depth

    def segment(self):
        return self.part(0.0, self.length)

    def part(self, s, width):
        return LineString([self.point(s), self.point(s + width)])

    def distance(self, shape):
        return self.segment().distance(shape)


def floor(room):
    """A home file's room as the floor it covers, its holes left out."""
    return Polygon(room["outline"], room.get("holes", []))


def edges(shape, shortest_m=0.3):
    coords = np.array(orient(shape, 1.0).exterior.coords)
    for a, b in zip(coords, coords[1:]):
        length = float(np.linalg.norm(b - a))
        if length > shortest_m:
            along = (b - a) / length
            yield Edge(a, along, np.array([-along[1], along[0]]), length)


def longest(shape):
    return max(edges(shape), key=lambda edge: edge.length)


def turn(yaw_deg):
    yaw = round((yaw_deg + 180) % 360 - 180, 1)
    return 180.0 if yaw == -180.0 else yaw


def direction(yaw_deg):
    return np.array([np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))])


def centred(edge, s, width):
    return abs(s + width / 2 - edge.length / 2)


def floor5(value):
    return int(value * 20 + 1e-6) / 20


def centre(shape):
    point = polylabel(shape, 0.05)
    return [round(point.x, 3), round(point.y, 3)]


def band(opening, offset, width, side, near_m, depth_m):
    return Polygon([opening.point(offset, side * near_m), opening.point(offset + width, side * near_m),
                    opening.point(offset + width, side * (near_m + depth_m)), opening.point(offset, side * (near_m + depth_m))])


def convex_corners(shape):
    coords = [np.array(corner) for corner in orient(shape, 1.0).exterior.coords[:-1]]
    turns = zip(coords[-1:] + coords[:-1], coords, coords[1:] + coords[:1])
    return [corner for before, corner, after in turns if cross(corner - before, after - corner) > 1e-6]


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def rays(start, ways, shape, longest_m):
    """How far each ray from start runs before it meets an edge of shape, up to longest_m."""
    coords, ring = shapely.get_coordinates(shapely.get_rings(shapely.get_parts(shape)), return_index=True)
    joined = ring[1:] == ring[:-1]
    origins, alongs = coords[:-1][joined], np.diff(coords, axis=0)[joined]
    offsets, ways = origins - np.asarray(start), ways[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t, u = cross(offsets, alongs) / cross(ways, alongs), cross(offsets, ways) / cross(ways, alongs)
    return np.where((t >= 0) & (t <= longest_m) & (u >= 0) & (u <= 1), t, longest_m).min(axis=1, initial=longest_m)


def parts(shape):
    return [part for part in getattr(shape, "geoms", [shape]) if not part.is_empty]


def rectangles(shape):
    if shape.area >= 0.9 * shape.minimum_rotated_rectangle.area:
        return [shape]
    x0, y0, x1, y1 = shape.bounds
    xs = sorted({round(x, 3) for x, _ in shape.exterior.coords})
    ys = sorted({round(y, 3) for _, y in shape.exterior.coords})
    by_x = [shape.intersection(box(a, y0, b, y1)) for a, b in zip(xs, xs[1:])]
    by_y = [shape.intersection(box(x0, a, x1, b)) for a, b in zip(ys, ys[1:])]
    return [piece for piece in min(by_x, by_y, key=len) if piece.area > 0.1]
