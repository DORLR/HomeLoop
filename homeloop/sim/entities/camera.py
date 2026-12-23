from dataclasses import replace

from math import atan, degrees, hypot

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux

from homeloop.contracts import Image
from homeloop.sim.entities.base import Entity
from homeloop.sim.entities.people.person import Person
from homeloop.sim.feed import Feed
from homeloop.sim.render import Lens, luminance, png

FOCAL_LENGTH_MM = 12.0
CLIPPING_RANGE_M = (0.01, 1000.0)
PRIVACY = ("none", "mask_people", "block")
FEEDS = ("agent", "debug")
NIGHT_LUMA = 20.0
INFRARED_INTENSITY = 150000.0
INFRARED_SOFTNESS = 0.8


class Camera(Entity):
    def __init__(self, look_at, resolution, privacy, feeds=FEEDS, night_vision=False, **fields):
        super().__init__(**fields)
        if privacy not in PRIVACY:
            raise ValueError(f"{self.id}: privacy must be one of {PRIVACY}, not {privacy!r}")
        if set(feeds) - set(FEEDS):
            raise ValueError(f"{self.id}: feeds must be drawn from {FEEDS}, not {sorted(feeds)}")
        self.look_at = look_at
        self.resolution = resolution
        self.privacy = privacy
        self.feeds = tuple(feeds)
        self.night_vision = night_vision
        self.lens = None

    def spawn(self, home):
        self.camera = UsdGeom.Camera.Define(home.stage, f"/World/{self.id}")
        self.camera.CreateFocalLengthAttr(FOCAL_LENGTH_MM)
        self.camera.CreateClippingRangeAttr(Gf.Vec2f(*CLIPPING_RANGE_M))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*self.at), Gf.Vec3d(*self.look_at), Gf.Vec3d(0, 0, 1))
        self.camera.AddTransformOp().Set(view.GetInverse())
        self.infrared = infrared_lamp(home.stage, self.camera, self.resolution) if self.night_vision else None

    def close(self):
        if self.lens:
            self.lens.close()

    def capture(self, image_id, people, override_privacy):
        self.lens = self.lens or Lens(self.camera.GetPrim(), self.resolution)
        frame = self.lens.grab(image_id, people)
        if self.night_vision and luminance(frame.rgb.astype(np.float32)).mean() < NIGHT_LUMA:
            frame = self.infrared_frame(image_id, people)
        frame = replace(frame, depth=None, pose=None)
        if override_privacy or self.privacy == "none":
            return frame
        if self.privacy == "block":
            rgb = np.zeros_like(frame.rgb)
            return replace(frame, image=Image(image_id, png(rgb)), rgb=rgb, annotations=[], keypoints={})
        rgb = without_people(frame)
        things = [annotation for annotation in frame.annotations if annotation.label != Person.label]
        return replace(frame, image=Image(image_id, png(rgb)), rgb=rgb, annotations=things, keypoints={})

    def infrared_frame(self, image_id, people):
        self.infrared.Set(INFRARED_INTENSITY)
        frame = self.lens.grab(image_id, people)
        self.infrared.Set(0.0)
        gray = np.repeat(np.rint(luminance(frame.rgb.astype(np.float32))).astype(np.uint8)[..., None], 3, axis=2)
        return replace(frame, image=Image(image_id, png(gray)), rgb=gray)

    def open_feed(self, kind, resolution=None):
        return Feed(kind, self.id, self.camera.GetPrim(), resolution or self.resolution,
                    agent="agent" in self.feeds, privacy=self.privacy)


def infrared_lamp(stage, camera, resolution):
    """The camera's own illuminator: a lamp at the lens lighting what the lens sees, dark until night vision needs it."""
    lamp = UsdLux.SphereLight.Define(stage, camera.GetPath().AppendChild("infrared"))
    lamp.CreateRadiusAttr(0.02)
    lamp.CreateIntensityAttr(0.0)
    lamp.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    width, height = resolution
    aperture = camera.GetHorizontalApertureAttr().Get()
    corner = hypot(aperture, aperture * height / width) / 2
    shaping = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
    shaping.CreateShapingConeAngleAttr(degrees(atan(corner / camera.GetFocalLengthAttr().Get())))
    shaping.CreateShapingConeSoftnessAttr(INFRARED_SOFTNESS)
    return lamp.GetIntensityAttr()


def without_people(frame):
    rgb = frame.rgb.copy()
    for annotation in frame.annotations:
        if annotation.label == Person.label:
            rgb[annotation.mask] = 0
    return rgb
