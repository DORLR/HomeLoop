import zlib
from math import cos, degrees, inf, pi, sin
from typing import NamedTuple

import numpy as np
from pxr import Gf, Sdf, UsdGeom

from homeloop.sim.entities.base import Entity
from homeloop.sim.entities.fire import FLAME_SIZE_M
from homeloop.sim.looks import Sprite
from homeloop.sim.stage import ASSETS, distance_to_edge, dwelling, edge_distance, rings

RISE_PER_S = 0.3
DECAY_PER_S = 0.06
PLUME_PUFFS = 24
LAYER_PUFFS = 24
PUFF_LIFE_S = 4.5
PUFF_SEGMENTS = 8
PUFF_CURL_M = (0.30, 0.24)
PLUME_RADIUS_M = (0.055, 0.36)
PLUME_WOBBLE_M = 0.20
LAYER_REACH = 0.82
LAYER_SPREAD_M_S = 0.08
LAYER_RADIUS_M = (0.32, 0.65)
LAYER_FLATNESS = 0.32
SMOKE_TEXTURES = [ASSETS / "textures" / f"smoke_{i}.png" for i in range(4)]


class Air(NamedTuple):
    grid: object
    distance: np.ndarray
    exits: np.ndarray
    drifts: dict


class Look(NamedTuple):
    color: tuple[float, float, float]
    opacity: float
    base_m: float = 0.0


CLEAR = Look((0.0, 0.0, 0.0), 0.0)
LOOKS = {
    "cooking": Look((0.75, 0.75, 0.73), 0.16),
    "bluish": Look((0.42, 0.46, 0.55), 0.18),
    "sooty": Look((0.02, 0.02, 0.02), 0.18, base_m=FLAME_SIZE_M[1]),
}


def smoothstep(low, high, value):
    t = min(1.0, max(0.0, (value - low) / (high - low)))
    return t * t * (3 - 2 * t)


def layer(elapsed, density, travel, reach):
    """The ceiling layer's thickness a distance out from the plume, spreading to the walls and thinning towards them."""
    arrival_s = PUFF_LIFE_S + travel / LAYER_SPREAD_M_S
    return smoothstep(arrival_s, arrival_s + PUFF_LIFE_S, elapsed) * smoothstep(0, 0.5, 1.5 * density - 0.7 * travel / reach)


class Smoke(Entity):
    def __init__(self, source, **fields):
        super().__init__(**fields)
        self.source = source
        self.look = CLEAR
        self.density = 0.0
        self.elapsed = 0.0
        self.openings, self.airways = None, None

    def spawn(self, home):
        self.at = list(home.place(self.source))
        self.started_s = home.time
        room = home.rooms[home.room_of(self)]
        self.room = room
        self.body = Plume(home.stage, self.id, self.at, room, home.rooms)
        self.step(home, 0.0)

    def step(self, home, dt):
        smoke = home.entities[self.source].smoke
        emitting = smoke is not None
        if emitting:
            self.look = LOOKS[smoke]
        if self.density == 0.0 and emitting and dt > 0:
            self.started_s = home.time
        rate = RISE_PER_S if emitting else -DECAY_PER_S
        self.density = min(1.0, max(0.0, self.density + rate * dt))
        self.elapsed = home.time - self.started_s
        self.body.draw(self.elapsed, self.density, self.look, self.air(home).drifts if self.density > 0 else {})

    def density_at(self, home, point):
        """The layer's thickness at a point under the ceiling: across the plume's room to its walls, then thinning on through what stands open."""
        if home.room_at(point) == home.room_of(self):
            return layer(self.elapsed, self.density, *self.spread(point, 0.0))
        grid, distance, exits, _ = self.air(home)
        cell = np.ravel_multi_index(grid.cell(point), grid.shape)
        if distance[cell] == inf:
            return 0.0
        return layer(self.elapsed, self.density, *self.spread(grid.point(np.unravel_index(exits[cell], grid.shape)), distance[cell]))

    def spread(self, leaving, beyond):
        """How far the layer travels, leaving the plume's room at a point and going on beyond it, and how far it reaches across that room."""
        offset = np.asarray(leaving[:2], dtype=float) - self.at[:2]
        travel = float(np.linalg.norm(offset))
        along = offset / travel if travel else np.array([1.0, 0.0])
        reach = distance_to_edge(self.room, self.at, along) * LAYER_REACH
        return float(min(travel, reach) + beyond), float(reach)

    def air(self, home):
        """The air as the openings stand: each cell's distance past the plume's room, the cell it leaves from, and where the layer drifts."""
        passing = [opening for opening in home.openings() if opening.ajar or not opening.joints]
        key = frozenset(opening.id for opening in passing)
        if self.openings != key:
            grid, distance, exits = home.airways(home.room_of(self), passing)
            self.openings, self.airways = key, Air(grid, distance, exits, self.drifts(home, grid, distance, exits))
        return self.airways

    def drifts(self, home, grid, distance, exits):
        """Spots spread over what of each other room the layer ever reaches, where the smallest layer puff fits, with how far it travels to each and reaches."""
        drifts = {}
        reached = np.isfinite(distance).reshape(grid.shape)
        for id, room in home.rooms.items():
            if id == home.room_of(self) or not dwelling(room):
                continue
            spots = [(grid.point(np.unravel_index(cell, grid.shape)), *self.spread(grid.point(np.unravel_index(exits[cell], grid.shape)), distance[cell]))
                     for cell in np.flatnonzero(reached & grid.covered([rings(room)]))]
            spots = sorted((spot for spot in spots if layer(inf, 1.0, *spot[1:]) > 0 and edge_distance(spot[0], room) >= LAYER_RADIUS_M[0]),
                           key=lambda spot: spot[1])
            if spots:
                drifts[id] = [spots[index] for index in np.linspace(0, len(spots) - 1, min(len(spots), LAYER_PUFFS)).astype(int)]
        return drifts


class Plume:
    def __init__(self, stage, id, at, room, rooms):
        self.stage, self.id, self.at, self.rooms = stage, id, at, rooms
        self.shown = CLEAR
        self.ceiling_m = room["ceiling_m"]
        self.room = room
        self.root = UsdGeom.Imageable(UsdGeom.Xform.Define(stage, f"/World/{id}"))
        self.root.CreateVisibilityAttr()
        self.rng = rng = np.random.default_rng(zlib.crc32(id.encode()))
        self.plume = [(self.puff("plume", i, crossed=True, segments=PUFF_SEGMENTS), i / PLUME_PUFFS, rng.uniform(0, 2 * pi),
                       rng.uniform(0.75, 1.2), rng.uniform(0.85, 1.15) * PUFF_LIFE_S) for i in range(PLUME_PUFFS)]
        self.layer = [(self.puff("layer", i), rng.uniform(0, 2 * pi), (i / LAYER_PUFFS) ** 0.5, rng.uniform(0.8, 1.2)) for i in range(LAYER_PUFFS)]
        self.drifted = {}

    def puff(self, name, index, crossed=False, segments=1):
        return Sprite(self.stage, f"/World/{self.id}/{name}_{index}", SMOKE_TEXTURES[index % len(SMOKE_TEXTURES)], self.shown.color, 0.0,
                      segments=segments, crossed=crossed)

    def draw(self, elapsed, density, look, drifts):
        for room in drifts.keys() - self.drifted.keys():
            self.drifted[room] = [(self.puff(f"drift_{room}", i), self.rng.uniform(0, 2 * pi), self.rng.uniform(0.8, 1.2)) for i in range(LAYER_PUFFS)]
        # every attribute exists by now, so a frame's writes go out as one change notice rather than one per write
        with Sdf.ChangeBlock():
            self.pose(elapsed, density, look, drifts)

    def pose(self, elapsed, density, look, drifts):
        if look is not CLEAR and look != self.shown:
            self.tint(look)
        self.root.GetVisibilityAttr().Set("inherited" if density > 0 else "invisible")
        x, y, z = self.at
        z += look.base_m
        low, high = PLUME_RADIUS_M
        for puff, phase, turn, size, life in self.plume:
            age = (elapsed / life + phase) % 1.0
            born = elapsed - age * life
            fade = smoothstep(0.0, 0.03, age) * (1 - smoothstep(0.65, 1.0, age))
            puff.opacity.Set(self.shown.opacity * 3.0 * fade * smoothstep(0, 0.25, density) if born >= 0.0 else 0.0)
            radius = size * (low + (high - low) * age ** 0.7)
            drift = PLUME_WOBBLE_M * age
            along = np.array([sin(7 * age + turn), cos(5 * age + turn)])
            drift = min(drift, distance_to_edge(self.room, self.at, along) * 0.8)
            centre = np.array([x, y]) + drift * along
            radius = min(radius, edge_distance(centre, self.room) / 1.6, (self.ceiling_m - z) / 3.2)
            rise = (self.ceiling_m - z) * (1 - (1 - age) ** 1.25)
            height = max(z + 1.6 * radius, min(z + rise, self.ceiling_m - 1.6 * radius))
            puff.translate.Set(Gf.Vec3d(*centre, height))
            puff.rotation.Set(Gf.Vec3f(35 + 25 * sin(turn + age), 30 * cos(turn - age), degrees(turn) + 35 * age))
            puff.scale.Set(Gf.Vec3f(2 * radius, 2 * radius, 2.4 * radius))
            puff.bend(self.curl(elapsed, turn))
        for puff, direction, distance, size in self.layer:
            drift = 0.08 * sin(0.35 * elapsed + direction)
            along = np.array([cos(direction + drift), sin(direction + drift)])
            reach = distance_to_edge(self.room, self.at, along) * LAYER_REACH
            travel = distance * reach
            centre = np.array([x, y]) + travel * along
            radius = size * (LAYER_RADIUS_M[0] + (LAYER_RADIUS_M[1] - LAYER_RADIUS_M[0]) * distance)
            radius = min(radius, edge_distance(centre, self.room) / 1.5)
            self.lay(puff, centre, radius, self.ceiling_m, direction, elapsed, layer(elapsed, density, travel, reach))
        for room, puffs in self.drifted.items():
            spots = drifts.get(room, [])
            for (puff, turn, size), spot in zip(puffs, spots):
                centre, travel, reach = spot
                radius = min(size * LAYER_RADIUS_M[1], edge_distance(centre, self.rooms[room]) / 1.5)
                self.lay(puff, centre, radius, self.rooms[room]["ceiling_m"], turn, elapsed, layer(elapsed, density, travel, reach))
            for puff, *_ in puffs[len(spots):]:
                puff.opacity.Set(0.0)

    def lay(self, puff, centre, radius, ceiling_m, turn, elapsed, thickness):
        depth = radius * LAYER_FLATNESS
        puff.opacity.Set(self.shown.opacity * 1.8 * thickness)
        puff.translate.Set(Gf.Vec3d(*centre, ceiling_m - depth * 1.5 - 0.02))
        puff.rotation.Set(Gf.Vec3f(-90, 0, degrees(turn) + 6 * sin(0.22 * elapsed + turn)))
        puff.scale.Set(Gf.Vec3f(2 * radius, 2 * radius, 2 * radius))

    def curl(self, elapsed, turn):
        across, along = PUFF_CURL_M
        rows = (row / PUFF_SEGMENTS for row in range(PUFF_SEGMENTS + 1))
        return [(across * v ** 1.3 * sin(0.9 * elapsed + 3 * v + turn),
                 along * v ** 1.3 * cos(0.7 * elapsed - 2 * v + turn), 0.0) for v in rows]

    def tint(self, look):
        self.shown = look
        for puff, *_ in self.plume + self.layer + [each for puffs in self.drifted.values() for each in puffs]:
            puff.color.Set(Gf.Vec3f(*look.color))

