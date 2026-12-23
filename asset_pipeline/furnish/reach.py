"""Where a robot of a given radius can drive in a layout, and the walkways furniture keeps clear."""
from copy import copy

import numpy as np
from scipy import ndimage
from shapely import contains_xy
from shapely.geometry import LineString
from shapely.ops import unary_union

from furnish.shapes import centre

GRID_M = 0.05
WALKWAY_M = 0.8
ROBOT_RADIUS_M = 0.3
# The gap beside an open door's leaf a person walks through
LEAF_GAP_M = 0.5


class Grid:
    """A layout's floor in GRID_M cells, fixed once its openings are cut, and where among obstacles a robot of its radius fits."""

    def __init__(self, layout):
        x0, y0, x1, y1 = layout.floor.bounds
        self.origin = np.array([x0, y0])
        self.xs, self.ys = np.meshgrid(np.arange(x0, x1, GRID_M), np.arange(y0, y1, GRID_M))
        self.radius_m = layout.robot_radius_m
        self.walls = layout.wall_shapes.difference(unary_union(layout.passages))
        self.floor = self.free = self.cells(unary_union([layout.standing] + layout.thresholds))
        self.rooms = {id: self.cells(room.shape) for id, room in layout.plan.rooms.items()}

    def among(self, obstacles, leaves=()):
        blocked = unary_union([self.walls] + obstacles).buffer(self.radius_m)
        blocked = blocked.union(unary_union(list(leaves)).buffer(LEAF_GAP_M - self.radius_m))
        grid = copy(self)
        grid.free = self.floor & ~self.cells(blocked)
        return grid

    def cells(self, shape):
        inside = np.zeros(self.xs.shape, bool)
        if shape.is_empty:
            return inside
        x0, y0, x1, y1 = shape.bounds
        (row0, column0), (row1, column1) = self.cell((x0, y0)), self.cell((x1, y1))
        window = np.s_[max(row0 - 1, 0):max(row1 + 2, 0), max(column0 - 1, 0):max(column1 + 2, 0)]
        inside[window] = contains_xy(shape, self.xs[window], self.ys[window])
        return inside

    def adding(self, obstacle):
        grid = copy(self)
        grid.free = self.free & ~self.cells(obstacle.buffer(self.radius_m))
        return grid

    def cell(self, point):
        column, row = np.rint((np.asarray(point) - self.origin) / GRID_M).astype(int)
        return int(row), int(column)

    def point(self, cell):
        return self.origin + np.array([cell[1], cell[0]]) * GRID_M

    def nearest_free(self, point, within):
        rows, columns = np.nonzero(self.free & within)
        if not len(rows):
            return None
        target = self.cell(point)
        index = np.argmin((rows - target[0]) ** 2 + (columns - target[1]) ** 2)
        return int(rows[index]), int(columns[index])

    def paths(self, start, goals):
        parent = {start: None}
        frontier = [start]
        while frontier:
            following = []
            for row, column in frontier:
                for d_row, d_column in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    cell = (row + d_row, column + d_column)
                    if cell not in parent and 0 <= cell[0] < self.free.shape[0] and 0 <= cell[1] < self.free.shape[1] and self.free[cell]:
                        parent[cell] = (row, column)
                        following.append(cell)
            frontier = following
        for goal in goals:
            if goal in parent:
                path = [goal]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                yield [self.point(cell) for cell in path]


def walkways(layout):
    """Bands furniture keeps clear: between a room's doorways, or from its one doorway to its middle."""
    grid = layout.grid.among(layout.solid)
    for id, room in layout.plan.rooms.items():
        inside = grid.rooms[id]
        doorways = [threshold.centroid for threshold in layout.thresholds if threshold.intersects(room.shape)]
        doorways += [way.centroid for way in layout.ways_in(id)]
        cells = [cell for cell in (grid.nearest_free((doorway.x, doorway.y), inside) for doorway in doorways) if cell]
        if len(cells) == 1:
            cells += [cell for cell in [grid.nearest_free(centre(room.shape), inside)] if cell]
        for index, start in enumerate(cells[:-1]):
            for path in grid.paths(start, cells[index + 1:]):
                if len(path) > 1:
                    layout.walkways.append(LineString(path).buffer(WALKWAY_M / 2).intersection(room.shape))


def unreachable(layout, grid=None):
    """The rooms with no cell joined to the room the robot starts in."""
    grid = grid or layout.grid.among(layout.solid)
    regions, _ = ndimage.label(grid.free)
    start = regions[grid.rooms[layout.entities["robot"]["at"]]]
    main = max(np.unique(start[start > 0]), key=np.bincount(regions.ravel()).__getitem__, default=-1)
    return [id for id in layout.plan.rooms if not (regions[grid.rooms[id]] == main).any()]


def cut_off(layout, grid, room):
    """Whether more of a room's floor is cut off from its doors and open sides than they lead to, counting an indoor room's doors from indoors when it has any."""
    shape = layout.plan.rooms[room].shape
    free = grid.free & grid.rooms[room]
    open_sides = [way.buffer(layout.robot_radius_m + GRID_M) for way in layout.ways_in(room)]
    doors = [band for band in layout.thresholds if band.intersects(shape)]
    outdoors = [other.shape for id, other in layout.plan.rooms.items() if not layout.indoors(id)]
    inner = [band for band in doors if not any(band.intersects(outside) for outside in outdoors)] if layout.indoors(room) else doors
    ways_in = grid.cells(unary_union((inner or doors) + open_sides))
    regions, _ = ndimage.label(free)
    entered = np.unique(regions[free & ways_in])
    reached = np.isin(regions, entered[entered > 0]) & free
    return (free & ~reached).sum() > reached.sum()
