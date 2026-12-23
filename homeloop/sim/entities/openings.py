from math import atan2, degrees

import numpy as np
from pxr import Gf, UsdGeom

from homeloop.sim.entities.articulation import Articulated
from homeloop.sim.stage import add_asset, asset_size, inside

INSIDE_M = 0.3


class WallOpening(Articulated):
    swing = None

    def __init__(self, asset, label, wall, offset_m, sill_m=0.0, **fields):
        super().__init__(**fields)
        self.asset = asset
        self.label = label
        self.wall = wall
        self.offset_m = offset_m
        self.sill_m = sill_m
        self.size = asset_size(asset)
        self.top_m = sill_m + self.size[2]

    def opening(self):
        return self.offset_m, self.size[1], self.sill_m, self.top_m

    @property
    def outside(self):
        return self.centre - self.inward * (self.depth / 2 + INSIDE_M)

    def spawn(self, home):
        wall = home.walls[self.wall]
        start, self.along, across = wall_axes(wall)
        self.centre = start + self.along * (self.offset_m + self.size[1] / 2)
        self.depth = wall["thickness"]
        step = self.depth / 2 + INSIDE_M
        self.inward = across * indoor_side(home, self.centre, across, step)
        self.opens_into = self.inward if self.swing is None else toward_room(home, self.swing, self.centre, across, step)
        stands = self.centre + self.opens_into * step
        self.at = [float(stands[0]), float(stands[1]), self.sill_m]
        self.prim = add_asset(home.stage, self)
        front = self.front()
        xform = UsdGeom.Xformable(self.prim)
        xform.AddTranslateOp().Set(Gf.Vec3d(float(self.centre[0]), float(self.centre[1]), self.sill_m))
        xform.AddRotateZOp().Set(degrees(atan2(front[1], front[0])))
        self.articulate(float(np.sign(np.dot(front, self.opens_into))))

    def front(self):
        return self.inward


class Door(WallOpening):
    def __init__(self, swing, hinge="start", **fields):
        super().__init__(**fields)
        self.swing = swing
        self.latch = 1.0 if hinge == "start" else -1.0

    @property
    def hinge(self):
        return "start" if self.latch > 0 else "end"

    def front(self):
        return self.latch * np.array([self.along[1], -self.along[0]])

    @property
    def leaf(self):
        return self.joints[0].prims[0]

    def crosses(self, start, end, margin_m=0.0):
        a, b = np.asarray(start[:2]), np.asarray(end[:2])
        before, after = np.dot(a - self.centre, self.inward), np.dot(b - self.centre, self.inward)
        if before * after > 0 or before == after:
            return False
        through = a + (b - a) * before / (before - after)
        return abs(np.dot(through - self.centre, self.along)) <= self.size[1] / 2 + margin_m

    def mount(self, prim, latch_inset_m, z_m):
        facing = np.sign(np.dot(self.front(), self.opens_into))
        xform = UsdGeom.Xformable(prim)
        xform.AddTranslateOp().Set(Gf.Vec3d(facing * self.size[0] / 2, self.size[1] - latch_inset_m, z_m))
        xform.AddRotateZOp().Set(0.0 if facing > 0 else 180.0)


def wall_axes(wall):
    start, end = np.array(wall["from"], dtype=float), np.array(wall["to"], dtype=float)
    along = (end - start) / np.linalg.norm(end - start)
    return start, along, np.array([-along[1], along[0]])


def indoor_side(home, point, across, reach_m):
    return 1.0 if home.indoors(point + across * reach_m) else -1.0


def toward_room(home, room, centre, across, reach_m):
    """Which side of the wall a room lies on, by the side a step off the face lands in it."""
    for side in (1.0, -1.0):
        if inside(centre + across * side * reach_m, home.rooms[room]):
            return across * side
    raise ValueError(f"the {room} is on neither side of a wall it has an opening in")


def frame_point(opening, inward_m, z_m):
    point = opening.centre + opening.inward * (opening.depth / 2 + inward_m)
    return [float(point[0]), float(point[1]), z_m], degrees(atan2(opening.inward[1], opening.inward[0]))


def flush(wall, point, depth_m):
    start, along, across = wall_axes(wall)
    offset = np.array(point[:2], dtype=float) - start
    facing = across * np.sign(np.dot(offset, across))
    spot = start + along * np.dot(offset, along) + facing * (wall["thickness"] + depth_m) / 2
    return [float(spot[0]), float(spot[1]), point[2]], degrees(atan2(facing[1], facing[0]))
