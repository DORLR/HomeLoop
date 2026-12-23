import heapq
from collections import deque
from copy import copy
from math import atan2, ceil, cos, hypot, inf, pi, radians, sin
from typing import NamedTuple

import numpy as np

CELL_M = 0.1
EDGE_M = 1e-9
MARGIN_M = 1.0
NEAR_M = 2.0
STAGING_M = 1.5
REPLAN_S = 0.5
SWING_STEP_RAD = radians(5.0)
SHUFFLE_M = sorted((step * 0.05 for step in range(-6, 7) if step), key=abs)
STEPS = [(d_row, d_column) for d_row in (-1, 0, 1) for d_column in (-1, 0, 1) if d_row or d_column]


class Band(NamedTuple):
    low: float
    high: float
    across: float
    around: float
    ahead: float
    behind: float


class Box(NamedTuple):
    centre: tuple[float, float]
    along: tuple[float, float]
    half: tuple[float, float]
    low: float
    high: float

    def face(self, direction):
        across = (-self.along[1], self.along[0])
        depth = self.half[0] * abs(np.dot(direction, self.along)) + self.half[1] * abs(np.dot(direction, across))
        return (self.centre[0] + direction[0] * depth, self.centre[1] + direction[1] * depth)

    def holds(self, point):
        return self.crossed(point, point)

    def within(self, point, margin_m):
        local = (np.array(point[:2]) - self.centre) @ np.array([self.along, (-self.along[1], self.along[0])]).T
        beyond = np.maximum(np.abs(local) - self.half, 0.0)
        return hypot(*beyond, max(self.low - point[2], point[2] - self.high, 0.0)) <= margin_m

    def crossed(self, start, end):
        """Whether the line between two points passes through the box: seen from above, or in 3-D when both carry a height."""
        frame = np.array([self.along, (-self.along[1], self.along[0])])
        here = (np.array(start[:2]) - self.centre) @ frame.T
        along = (np.array(end[:2]) - self.centre) @ frame.T - here
        near, far = 0.0, 1.0
        for axis, half in enumerate(self.half):
            if abs(along[axis]) < EDGE_M:
                if abs(here[axis]) > half:
                    return False
                continue
            ends = sorted(((-half - here[axis]) / along[axis], (half - here[axis]) / along[axis]))
            near, far = max(near, ends[0]), min(far, ends[1])
        if near > far or len(start) < 3 or len(end) < 3:
            return near <= far
        low, high = sorted(start[2] + t * (end[2] - start[2]) for t in (near, far))
        return low <= self.high and high >= self.low


def box(points, along):
    points = np.asarray(points, float)
    frame = np.array([along, (-along[1], along[0])], float) / hypot(*along)
    local = points[:, :2] @ frame.T
    near, far = local.min(axis=0), local.max(axis=0)
    return Box(tuple((near + far) / 2 @ frame), tuple(frame[0]), tuple((far - near) / 2), float(points[:, 2].min()), float(points[:, 2].max()))


class Navigation:
    def __init__(self, corners, obstacles, footprint, outdoors):
        self.origin = np.min(corners, axis=0) - MARGIN_M
        columns, rows = np.ceil((np.max(corners, axis=0) + MARGIN_M - self.origin) / CELL_M).astype(int)
        self.shape = (rows, columns)
        self.outdoor = self.covered(outdoors)
        self.solids = [(solid, 0.0) for solid in obstacles]
        self.fit(footprint)

    def fit(self, footprint):
        self.footprint = footprint
        self.height_m = max(band.high for band in footprint)
        self.radius_m = max(band.around for band in footprint)
        self.sides = []
        self.turning = np.zeros(self.shape, bool)
        for band in footprint:
            side = border(self.shape, round(band.across / CELL_M))
            self.turning |= border(self.shape, round(band.around / CELL_M))
            for solid, margin_m in self.solids:
                if solid.low < band.high and solid.high > band.low:
                    side[self.cells_under(solid, margin_m + band.across)] = True
                    self.turning[self.cells_under(solid, margin_m + band.around)] = True
            self.sides.append(side)
        self.blocked = self.fixed = np.logical_or.reduce(self.sides)

    def sized(self, radius_m, height_m=None):
        view = copy(self)
        view.fit([Band(0.0, self.height_m if height_m is None else height_m, radius_m, radius_m, radius_m, radius_m)])
        return view

    def covered(self, areas):
        """The cells inside any of these areas, each an outline and the holes in it."""
        rows, columns = self.shape
        xs, ys = np.meshgrid(self.origin[0] + np.arange(columns) * CELL_M, self.origin[1] + np.arange(rows) * CELL_M)
        covered = np.zeros((rows, columns), bool)
        for rings in areas:
            crossings = np.zeros((rows, columns), bool)
            for corners in (np.asarray(ring, dtype=float) for ring in rings):
                for (x1, y1), (x2, y2) in zip(corners, np.roll(corners, -1, axis=0)):
                    if y1 != y2:
                        crossings ^= ((y1 > ys) != (y2 > ys)) & (xs < x1 + (ys - y1) * (x2 - x1) / (y2 - y1))
            covered |= crossings
        return covered

    def around(self, obstacles, margin_m):
        view = copy(self)
        view.solids = self.solids + [(solid, margin_m) for solid in obstacles]
        view.sides, view.turning = [side.copy() for side in self.sides], self.turning.copy()
        for solid in obstacles:
            for band, side in zip(self.footprint, view.sides):
                if solid.low < band.high and solid.high > band.low:
                    side[self.cells_under(solid, margin_m + band.across)] = True
            if solid.low < self.height_m:
                view.turning[self.cells_under(solid, margin_m + self.radius_m)] = True
        view.blocked = np.logical_or.reduce(view.sides)
        return view

    def cells_under(self, solid, margin_m):
        along = np.array(solid.along)
        across = np.array([-along[1], along[0]])
        half = np.array(solid.half) + margin_m + EDGE_M
        reach = np.abs(along) * half[0] + np.abs(across) * half[1]
        c0, r0 = np.maximum(np.ceil((np.array(solid.centre) - reach - self.origin) / CELL_M).astype(int), 0)
        c1, r1 = np.minimum(np.floor((np.array(solid.centre) + reach - self.origin) / CELL_M).astype(int), np.array(self.shape[::-1]) - 1)
        rows, columns = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing="ij")
        offset = self.origin + np.stack([columns, rows], axis=-1) * CELL_M - solid.centre
        beyond = np.maximum(np.abs(np.stack([offset @ along, offset @ across], axis=-1)) - solid.half, 0.0)
        inside = np.hypot(beyond[..., 0], beyond[..., 1]) <= margin_m + EDGE_M
        return rows[inside], columns[inside]

    def cell(self, point):
        column, row = np.rint((np.array(point[:2]) - self.origin) / CELL_M).astype(int)
        return int(row), int(column)

    def point(self, cell):
        row, column = cell
        return tuple(self.origin + np.array([column, row]) * CELL_M)

    def free(self, cell):
        row, column = cell
        rows, columns = self.blocked.shape
        return 0 <= row < rows and 0 <= column < columns and not self.blocked[row, column]

    def can_step(self, cell, step):
        row, column = cell
        d_row, d_column = step
        crossed = {(row + d_row, column + d_column), (row + d_row, column), (row, column + d_column)} - {cell}
        return all(self.free(other) for other in crossed)

    def region(self, cell):
        cell = self.way_out(cell)
        reached, frontier = {cell}, [cell]
        while frontier:
            current = frontier.pop()
            for step in STEPS:
                following = (current[0] + step[0], current[1] + step[1])
                if following not in reached and self.can_step(current, step):
                    reached.add(following)
                    frontier.append(following)
        return reached

    def largest_region(self, cells):
        unvisited = {cell for cell in cells if self.free(cell)}
        largest = set()
        while unvisited:
            region = self.region(next(iter(unvisited)))
            unvisited -= region
            largest = max(largest, region, key=len)
        return largest & cells

    def nearest(self, point, cells):
        points = [self.point(cell) for cell in cells if not self.turning[tuple(cell)]]
        return min(points, key=lambda xy: hypot(xy[0] - point[0], xy[1] - point[1]), default=None)

    def standing(self, target, within_m, cells, start, front=None):
        x, y = start[0] - target[0], start[1] - target[1]
        scale = within_m / hypot(x, y)
        goal = (target[0] + x * scale, target[1] + y * scale)

        def reach(cell):
            x, y = self.point(cell)
            return max(hypot(x - target[0], y - target[1]), within_m)

        def rank(cell):
            x, y = self.point(cell)
            aside = abs((x - target[0]) * front[1] - (y - target[1]) * front[0]) if front else 0.0
            return reach(cell), self.outdoor[cell], aside, hypot(x - goal[0], y - goal[1])

        near = [cell for cell in cells if reach(cell) <= within_m + NEAR_M]
        for cell in sorted(near, key=rank):
            spot = self.point(cell)
            heading = atan2(target[1] - spot[1], target[0] - spot[0])
            if self.faces(spot, heading):
                staging = self.staging(spot, heading, start)
                if staging is not None:
                    yield staging, spot

    def faces(self, point, heading):
        direction = np.array([cos(heading), sin(heading)])
        for band, side in zip(self.footprint, self.sides):
            for along in np.arange(-max(band.behind - band.across, 0.0), max(band.ahead - band.across, 0.0) + CELL_M / 4, CELL_M / 2):
                if self.taken(side, np.array(point) + along * direction):
                    return False
        return True

    def shuffles(self, point, heading):
        spots = [(point[0] + offset * cos(heading), point[1] + offset * sin(heading)) for offset in SHUFFLE_M]
        return [spot for spot in spots if self.faces(spot, heading)]

    def staging(self, spot, heading, start):
        direction = np.array([cos(heading), sin(heading)])
        for back in np.arange(0.0, STAGING_M, CELL_M / 2):
            behind = np.array(spot) - back * direction
            if not self.faces(behind, heading):
                return None
            if start is not None and hypot(behind[0] - start[0], behind[1] - start[1]) <= CELL_M:
                return tuple(start)
            if not self.taken(self.turning, behind) or (start is not None and self.swings(behind, heading, start)):
                return self.point(self.cell(behind))
        return None

    def swings(self, point, heading, start):
        """Whether the body, arriving on its route from start, can turn in place to the heading: a turn short of a spin
        sweeps only the arc between the two."""
        route = self.path(start, point)
        if not route:
            return False
        came = route[-2] if len(route) > 1 else start
        arrival = atan2(point[1] - came[1], point[0] - came[0])
        turn = (heading - arrival + pi) % (2 * pi) - pi
        return all(self.faces(point, arrival + angle) for angle in np.linspace(0.0, turn, ceil(abs(turn) / SWING_STEP_RAD) + 1))

    def taken(self, grid, point):
        row, column = self.cell(point)
        rows, columns = grid.shape
        return not (0 <= row < rows and 0 <= column < columns) or grid[row, column]

    def way_out(self, cell):
        reach = 2 * self.radius_m / CELL_M
        reached, frontier = {cell}, deque([cell])
        while frontier:
            current = frontier.popleft()
            if self.free(current):
                return current
            for step in STEPS:
                following = (current[0] + step[0], current[1] + step[1])
                near = hypot(following[0] - cell[0], following[1] - cell[1]) <= reach
                if near and following not in reached and not self.taken(self.fixed, self.point(following)):
                    reached.add(following)
                    frontier.append(following)
        return cell

    def path(self, start, goal):
        here = self.cell(start)
        start, goal = self.way_out(here), self.cell(goal)
        came_from = self.search(start, goal, indoors=True) or self.search(start, goal, indoors=False)
        if came_from is None:
            return None
        leaving = [self.point(start)] if start not in (here, goal) else []
        return leaving + self.waypoints(came_from, goal)

    def search(self, start, goal, indoors):
        if indoors and any(self.taken(self.outdoor, self.point(cell)) for cell in (start, goal)):
            return None
        came_from = {start: None}
        cost = {start: 0.0}
        frontier = [(0.0, start)]
        while frontier:
            _, current = heapq.heappop(frontier)
            if current == goal:
                return came_from
            for step in STEPS:
                following = (current[0] + step[0], current[1] + step[1])
                if not self.can_step(current, step) or (indoors and self.outdoor[following]):
                    continue
                following_cost = cost[current] + hypot(*step)
                if following_cost < cost.get(following, inf):
                    cost[following] = following_cost
                    came_from[following] = current
                    heapq.heappush(frontier, (following_cost + hypot(goal[0] - following[0], goal[1] - following[1]), following))
        return None

    def waypoints(self, came_from, goal):
        cells = [goal]
        while came_from[cells[-1]] is not None:
            cells.append(came_from[cells[-1]])
        cells.reverse()
        kept = [cells[0]]
        for cell, following in zip(cells[1:], cells[2:]):
            if not self.clear(kept[-1], following):
                kept.append(cell)
        kept.append(cells[-1])
        return [self.point(cell) for cell in kept[1:]]

    def clear(self, start, end):
        """Whether every cell the straight line between two cells crosses is free."""
        start, end = np.array(start, float), np.array(end, float)
        cuts = np.sort([0.0, 1.0] + [(edge - start[axis]) / (end[axis] - start[axis]) for axis in (0, 1) if start[axis] != end[axis]
                                     for edge in np.arange(min(start[axis], end[axis]) + 0.5, max(start[axis], end[axis]))])
        crossed = np.rint(start + np.outer((cuts[:-1] + cuts[1:]) / 2, end - start)).astype(int)
        return all(self.free(cell) for cell in map(tuple, crossed))


def border(shape, cells):
    """The cells within a radius of the map's edge, where a body would hang off the map."""
    rows, columns = np.indices(shape)
    return np.minimum.reduce([rows + 1, shape[0] - rows, columns + 1, shape[1] - columns]) <= cells
