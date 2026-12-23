"""A home cut open and framed from above at an angle: ceilings and roofs gone, walls sectioned at waist height or dropped where they face the camera."""
from math import cos, dist, sin

import numpy as np
from pxr import Gf, UsdGeom

from homeloop.sim.entities.fire import Fire
from homeloop.sim.entities.smoke import Smoke
from homeloop.sim.looks import bind, surface
from homeloop.sim.stage import bbox_cache, dwelling, inside, wall_frame

SECTION_M = 1.2
HANGING_M = 2.0
STOREY_M = 2.7
FOCAL_MM = 70.0
APERTURE_MM = 20.955
FILL = 0.94
GROUND = (0.92, 0.92, 0.9)
PROBE_M = 0.3
WHITE_SCALE = 2.5
CAMERA = "/World/cutaway"
# A thing this close to the floor or to a top below it rests there; this close to a wall it hangs on it
REST_M = 0.03
TOUCH_M = 0.03


def hide(stage, path):
    UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()


def squash(prim, low, high, top):
    """Scale a wall piece in height about its foot so it ends at the section plane."""
    k = (top - low) / (high - low)
    UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(1).SetScale(Gf.Vec3d(1, 1, k)).SetTranslateOnly(Gf.Vec3d(0, 0, low * (1 - k))))


def sides(home, wall):
    """Each side of a wall as its outward normal and the dwelling room there, or None outdoors."""
    start, along, across = wall_frame(wall)
    middle = start + along * dist(wall["from"], wall["to"]) / 2
    for normal in (across, -across):
        probe = middle + normal * (wall["thickness"] / 2 + PROBE_M)
        yield normal, next((id for id, room in home.rooms.items() if dwelling(room) and inside(probe, room)), None)


def walls(home, toward, without):
    """Each wall's id and class: near or far for an outside wall as the camera sees it, inner, or gone with its rooms."""
    for id, wall in home.walls.items():
        outside = [normal for normal, room in sides(home, wall) if room is None or room in without]
        if len(outside) == 2:
            yield id, "gone"
        elif not outside:
            yield id, "inner"
        else:
            yield id, "near" if outside[0][0] * toward[0] + outside[0][1] * toward[1] > 0 else "far"


def drop(home, id):
    for piece in home.stage.GetPrimAtPath(f"/World/walls/{id}").GetAllChildren():
        hide(home.stage, piece.GetPath())


def cut(home, id):
    cache = bbox_cache()
    for piece in home.stage.GetPrimAtPath(f"/World/walls/{id}").GetAllChildren():
        span = cache.ComputeWorldBound(piece).ComputeAlignedRange()
        if span.GetMin()[2] >= SECTION_M:
            hide(home.stage, piece.GetPath())
        elif span.GetMax()[2] > SECTION_M:
            squash(piece, span.GetMin()[2], span.GetMax()[2], SECTION_M)


# what each style does to each class of wall, and the height above which fittings go
STYLES = {
    "section": ({"near": cut, "far": cut, "inner": cut, "gone": drop}, SECTION_M),
    "dollhouse": ({"near": drop, "gone": drop}, HANGING_M),
    "open": ({"near": drop, "inner": cut, "gone": drop}, HANGING_M),
}
# how much of a wall each treatment leaves standing
LEFT_M = {drop: 0.0, cut: SECTION_M}


def unhung(home, bounds, left):
    """What hangs on a wall the cutaway lowers: its openings, what they carry, and what nothing holds up against it above what is left."""
    openings = {entity.id for entity in home.openings() if entity.wall in left}
    for id, entity in home.entities.items():
        if id in openings or getattr(entity, "window", None) in openings or getattr(entity, "opening", None) in openings:
            yield id
        elif id in bounds and not isinstance(entity, (Fire, Smoke)) and not held(id, bounds):
            span = bounds[id]
            if any(span.GetMin()[2] >= height and against(span, home.walls[wall]) for wall, height in left.items()):
                yield id


def held(id, bounds):
    """Whether a thing stands on the floor or on another thing's top."""
    span = bounds[id]
    base = span.GetMin()[2]
    return base <= REST_M or any(abs(other.GetMax()[2] - base) <= REST_M and overlapping(span, other)
                                 for key, other in bounds.items() if key != id)


def overlapping(a, b):
    return all(a.GetMin()[axis] < b.GetMax()[axis] and b.GetMin()[axis] < a.GetMax()[axis] for axis in (0, 1))


def against(span, wall):
    """Whether a bound's footprint comes within TOUCH_M of a wall's slab, by separating axes."""
    start, along, across = (np.array(each) for each in wall_frame(wall))
    length = dist(wall["from"], wall["to"])
    slab = np.array([start + along * s + across * t * wall["thickness"] / 2 for s in (0, length) for t in (-1, 1)])
    low, high = span.GetMin(), span.GetMax()
    box = np.array([(x, y) for x in (low[0], high[0]) for y in (low[1], high[1])])
    for axis in (along, across, np.array((1.0, 0.0)), np.array((0.0, 1.0))):
        a, b = slab @ axis, box @ axis
        if a.max() + TOUCH_M < b.min() or b.max() + TOUCH_M < a.min():
            return False
    return True


def open_up(home, bounds, toward, style, without):
    treatment, ceiling = STYLES[style]
    left = {}
    for id, kind in walls(home, toward, without):
        if kind in treatment:
            treatment[kind](home, id)
            left[id] = LEFT_M[treatment[kind]]
    for id in unhung(home, bounds, left):
        hide(home.stage, f"/World/{id}")
    for id in without:
        hide(home.stage, f"/World/floors/{id}")
    for id, span in bounds.items():
        middle = span.GetMidpoint()
        if (span.GetMin()[2] > ceiling and not isinstance(home.entities[id], (Fire, Smoke))) or any(inside(middle, home.rooms[room]) for room in without):
            hide(home.stage, f"/World/{id}")


class View:
    def __init__(self, eye, target, resolution):
        self.eye, forward = np.array(eye), np.array(target) - np.array(eye)
        self.forward = forward / np.linalg.norm(forward)
        right = np.cross(self.forward, (0, 0, 1))
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)
        self.target = np.array(target)
        self.resolution = resolution
        self.focal_px = FOCAL_MM / APERTURE_MM * resolution[0]

    def project(self, points):
        offset = np.asarray(points) - self.eye
        depth = offset @ self.forward
        return np.stack([offset @ self.right / depth, offset @ self.up / depth], axis=1) * self.focal_px


def framed(points, azimuth, elevation, resolution):
    """A view from this bearing that fits these points in the frame, centred."""
    toward = np.array([cos(elevation) * cos(azimuth), cos(elevation) * sin(azimuth), sin(elevation)])
    target, distance = points.mean(axis=0), 100.0
    for _ in range(4):
        view = View(target + toward * distance, target, resolution)
        pixels = view.project(points)
        low, high = pixels.min(axis=0), pixels.max(axis=0)
        depth = (target - view.eye) @ view.forward
        target = target + (view.right * (low[0] + high[0]) / 2 + view.up * (low[1] + high[1]) / 2) * depth / view.focal_px
        distance *= max((high - low) / (np.array(resolution) * FILL))
    return View(target + toward * distance, target, resolution), toward


def cut_open(home, style, azimuth, elevation, without, resolution):
    """Open the home up for a camera at this bearing and aim one at it; the view and each entity's bounds."""
    hide(home.stage, "/World/ceilings")
    hide(home.stage, "/World/roofs")
    bind(UsdGeom.Mesh(home.stage.GetPrimAtPath("/World/ground")), surface(home.stage, "/World/materials/cutaway_ground", GROUND, 0.9))
    cache = bbox_cache()
    prims = {id: home.stage.GetPrimAtPath(f"/World/{id}") for id in home.entities}
    bounds = {id: cache.ComputeWorldBound(prim).ComputeAlignedRange() for id, prim in prims.items() if prim}
    bounds = {id: span for id, span in bounds.items() if not span.IsEmpty()}
    top = SECTION_M if style == "section" else STOREY_M
    corners = [(*corner, z) for id, room in home.rooms.items() if id not in without for corner in room["outline"] for z in (0.0, top)]
    view, toward = framed(np.array(corners), azimuth, elevation, resolution)
    open_up(home, bounds, toward, style, without)
    camera = UsdGeom.Camera.Define(home.stage, CAMERA)
    camera.CreateFocalLengthAttr(FOCAL_MM)
    camera.CreateHorizontalApertureAttr(APERTURE_MM)
    camera.CreateClippingRangeAttr(Gf.Vec2f(1.0, 1000.0))
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*view.eye), Gf.Vec3d(*view.target), Gf.Vec3d(0, 0, 1)).GetInverse())
    return view, bounds
