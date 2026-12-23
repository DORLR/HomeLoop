import zlib
from math import cos, degrees, pi, sin

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux

from homeloop.sim.entities.base import Entity
from homeloop.sim.looks import Sprite
from homeloop.sim.stage import ASSETS

FLAME_TEXTURES = [ASSETS / "textures" / name for name in ("flame.png", "flame_1.png", "flame_2.png", "flame_3.png")]
FLAMES = 9
FLAME_SEGMENTS = 8
FLAME_SIZE_M = (0.26, 0.38)
FLAME_SPREAD_M = 0.065
FLICKER_RAD_S = 7.0
GLOW = 14000.0
LIGHT_INTENSITY = 20000.0
LIGHT_COLOR = (1.0, 0.55, 0.2)
LIGHT_RADIUS_M = 0.15
LIGHT_HEIGHT_M = 0.15


class Fire(Entity):
    def __init__(self, fuel, **fields):
        super().__init__(**fields)
        self.fuel = fuel

    def spawn(self, home):
        self.at = list(home.place(self.fuel))
        rng = np.random.default_rng(zlib.crc32(self.id.encode()))
        self.root = UsdGeom.Imageable(UsdGeom.Xform.Define(home.stage, f"/World/{self.id}"))
        self.flames = [
            (Sprite(home.stage, f"/World/{self.id}/flame_{i}", FLAME_TEXTURES[i % len(FLAME_TEXTURES)], (0.0, 0.0, 0.0), 0.8, glow=GLOW, segments=FLAME_SEGMENTS, crossed=True),
             rng.random() * 2 * pi, rng.uniform(-FLAME_SPREAD_M, FLAME_SPREAD_M, 2), rng.uniform(0.65, 1.1))
            for i in range(FLAMES)
        ]
        self.light = UsdLux.SphereLight.Define(home.stage, f"/World/{self.id}/light")
        self.light.CreateRadiusAttr(LIGHT_RADIUS_M)
        self.light.CreateNormalizeAttr(True)
        self.light.CreateColorAttr(Gf.Vec3f(*LIGHT_COLOR))
        self.light.CreateSpecularAttr(0.0)  # glass reflects the flames themselves, not a disc the size of the light
        self.light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        self.light_at = self.light.AddTranslateOp()
        self.step(home, 0.0)

    def step(self, home, dt):
        x, y, z = self.at
        width_m, height_m = FLAME_SIZE_M
        burning = home.entities[self.fuel].burning
        self.root.GetVisibilityAttr().Set("inherited" if burning else "invisible")
        if not burning:
            self.light.GetIntensityAttr().Set(0.0)
            return
        brightness = 0.0
        for flame, phase, offset, reach in self.flames:
            t = FLICKER_RAD_S * home.time + phase
            flicker = 0.82 + 0.12 * sin(t) + 0.06 * sin(2.37 * t + phase)
            height = height_m * reach * flicker
            flame.translate.Set(Gf.Vec3d(x + offset[0], y + offset[1], z + height / 2))
            flame.rotation.Set(Gf.Vec3f(0, 0, degrees(phase)))
            width = width_m * (1.1 - 0.25 * flicker) * reach
            flame.scale.Set(Gf.Vec3f(width, width, height))
            flame.emission.Set(GLOW * (0.8 + 0.2 * flicker))
            offsets = []
            for row in range(FLAME_SEGMENTS + 1):
                v = row / FLAME_SEGMENTS
                offsets.append((0.22 * v ** 1.5 * sin(1.3 * t - 5 * v), 0.16 * v ** 1.5 * cos(0.9 * t - 4 * v), 0.0))
            flame.bend(offsets)
            brightness += flicker
        brightness /= len(self.flames)
        self.light_at.Set(Gf.Vec3d(x, y, z + LIGHT_HEIGHT_M * brightness))
        self.light.GetIntensityAttr().Set(LIGHT_INTENSITY * brightness)
        self.light.GetColorAttr().Set(Gf.Vec3f(1.0, 0.45 + 0.12 * brightness, 0.12 + 0.08 * brightness))
