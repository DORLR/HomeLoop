import zlib
from math import cos, pi, radians, sin

import numpy as np

from pxr import Gf, Sdf, UsdGeom

from homeloop.sim.entities.base import Entity
from homeloop.sim.entities.devices.valves import Valve
from homeloop.sim.looks import bind, liquid
from homeloop.sim.stage import distance_to_edge, enclosed

FILM_M = 0.0025
FLOOR_LIFT_M = 0.006
SEGMENTS = 96
BISECTIONS = 30
TINT = (0.85, 0.92, 0.95)
IOR = 1.33
ROUGHNESS = 0.0
EDGE_WAVES = ((3, 0.18), (5, 0.1), (11, 0.05))


class Water(Entity):
    def __init__(self, source, flow_l_min=0.0, litres=0.0, **fields):
        super().__init__(**fields)
        self.source = source
        self.flow_l_min = flow_l_min
        self.litres = litres

    def spawn(self, home):
        source = home.entities[self.source]
        box = home.bounds(source)
        front = np.array([cos(radians(source.yaw_deg)), sin(radians(source.yaw_deg))])
        middle = np.array(box.GetMidpoint())[:2]
        x, y = middle + front * np.dot(np.abs(front), np.array(box.GetSize())[:2]) / 2
        self.at = [x, y, 0.0] if home.room_at((x, y)) else [*middle, 0.0]
        room = home.rooms[home.room_of(self)]
        angles = 2 * pi * np.arange(SEGMENTS) / SEGMENTS
        phases = np.random.default_rng(zlib.crc32(self.id.encode())).random(len(EDGE_WAVES)) * 2 * pi
        self.directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        self.waves = 1 + sum(size * np.sin(count * angles + phase) for (count, size), phase in zip(EDGE_WAVES, phases))
        self.walls = np.array([distance_to_edge(room, self.at, direction) for direction in self.directions])
        self.floor_m2 = star_area(self.walls)
        pool = UsdGeom.Mesh.Define(home.stage, f"/World/{self.id}")
        self.points = pool.CreatePointsAttr()
        self.extent = pool.CreateExtentAttr()
        pool.CreateFaceVertexCountsAttr([3] * SEGMENTS)
        pool.CreateFaceVertexIndicesAttr([index for i in range(SEGMENTS) for index in (0, i + 1, (i + 1) % SEGMENTS + 1)])
        self.translate = pool.AddTranslateOp()
        pool.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        # a film this thin passes the light; shadowing the floor would leave nothing lit to refract
        pool.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
        bind(pool, liquid(home.stage, f"/World/looks/{self.id}", TINT, IOR, ROUGHNESS))
        self.prim = pool.GetPrim()
        self.step(home, 0.0)

    def step(self, home, dt):
        if self.running(home):
            self.litres += self.flow_l_min * dt / 60
        offsets = self.radii(self.litres / 1000 / FILM_M)[:, None] * self.directions
        self.ring = [(self.at[0] + dx, self.at[1] + dy) for dx, dy in offsets]
        points = [Gf.Vec3f(0.0, 0.0, 0.0), *(Gf.Vec3f(dx, dy, 0.0) for dx, dy in offsets)]
        self.points.Set(points)
        self.extent.Set(UsdGeom.Mesh.ComputeExtent(points))
        rise_m = max(self.litres / 1000 / self.floor_m2 - FILM_M, 0.0)
        self.translate.Set(Gf.Vec3d(self.at[0], self.at[1], FLOOR_LIFT_M + rise_m))
        UsdGeom.Imageable(self.prim).GetVisibilityAttr().Set("inherited" if self.litres > 0 else "invisible")

    def radii(self, area_m2):
        low, high = 0.0, float(np.max(self.walls / self.waves))
        for _ in range(BISECTIONS):
            middle = (low + high) / 2
            if star_area(np.minimum(middle * self.waves, self.walls)) < area_m2:
                low = middle
            else:
                high = middle
        return np.minimum(high * self.waves, self.walls)

    def running(self, home):
        return all(
            entity.open for entity in home.entities.values() if isinstance(entity, Valve) and self.source in entity.supplies
        )

    def covers(self, point):
        return enclosed(point, [self.ring])


def star_area(radii):
    return 0.5 * sin(2 * pi / len(radii)) * float(np.sum(radii * np.roll(radii, -1)))
