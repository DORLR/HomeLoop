from math import pi, sin

from pxr import Gf, UsdLux

from homeloop.sim.entities.base import Entity
from homeloop.sim.stage import dwelling

SUNRISE_H = 6.0
SUNSET_H = 18.0
SUN_INTENSITY = 6000.0
SUN_ANGLE_DEG = 0.53
SKY_DAY_INTENSITY = 1500.0
SKY_NIGHT_INTENSITY = 0.3
SUN_LOW_COLOR = Gf.Vec3f(1.0, 0.45, 0.22)
SUN_HIGH_COLOR = Gf.Vec3f(1.0, 0.98, 0.92)
SKY_NIGHT_COLOR = Gf.Vec3f(0.015, 0.02, 0.06)
SKY_DAY_COLOR = Gf.Vec3f(0.70, 0.83, 1.0)
MAX_TILT_DEG = 75.0
AZIMUTH_SPAN_DEG = 80.0
INDOOR_C = 21.0
SEALED_S = 72000.0
AIRED_S = 3600.0
DESIGN_OUTDOOR_C = -11.0


class Daylight(Entity):
    def spawn(self, home):
        self.sun = UsdLux.DistantLight.Define(home.stage, f"/World/{self.id}_sun")
        self.sun.CreateAngleAttr(SUN_ANGLE_DEG)
        self.azimuth = self.sun.AddRotateZOp()
        self.tilt = self.sun.AddRotateXOp()
        self.sky = UsdLux.DomeLight.Define(home.stage, f"/World/{self.id}_sky")
        self.step(home, 0.0)

    def step(self, home, dt):
        hour = home.hour()
        day = sin(pi * (hour - SUNRISE_H) / (SUNSET_H - SUNRISE_H)) if SUNRISE_H < hour < SUNSET_H else 0.0
        self.sun.GetIntensityAttr().Set(SUN_INTENSITY * day)
        self.sun.GetColorAttr().Set(SUN_LOW_COLOR + (SUN_HIGH_COLOR - SUN_LOW_COLOR) * day)
        progress = min(1.0, max(0.0, (hour - SUNRISE_H) / (SUNSET_H - SUNRISE_H)))
        self.azimuth.Set(AZIMUTH_SPAN_DEG * (2 * progress - 1))
        self.tilt.Set(MAX_TILT_DEG * (1 - day))
        self.sky.GetIntensityAttr().Set(SKY_NIGHT_INTENSITY + (SKY_DAY_INTENSITY - SKY_NIGHT_INTENSITY) * day)
        self.sky.GetColorAttr().Set(SKY_NIGHT_COLOR + (SKY_DAY_COLOR - SKY_NIGHT_COLOR) * day)


class Climate(Entity):
    def spawn(self, home):
        self.temperature_c = {id: INDOOR_C for id, room in home.rooms.items() if dwelling(room)}

    def step(self, home, dt):
        aired, thermostats = home.aired(), home.thermostats()
        for room, temperature in self.temperature_c.items():
            rate = (home.outdoor_c - temperature) / (AIRED_S if room in aired else SEALED_S)
            rate += sum((thermostat.setpoint_c - DESIGN_OUTDOOR_C) / SEALED_S for thermostat in thermostats if thermostat.heats(room, temperature))
            self.temperature_c[room] = temperature + dt * rate
