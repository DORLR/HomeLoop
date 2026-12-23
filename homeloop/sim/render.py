import io
from dataclasses import dataclass
from hashlib import sha256
from math import asin, atan2, cos, pi, sin

import numpy as np
from PIL import Image as Picture
from pxr import Gf, Usd, UsdGeom

from homeloop.contracts import DETECTOR_JOINTS, Image
from homeloop.sim.stage import label

ANNOTATORS = ["rgb", "bounding_box_2d_tight", "instance_segmentation", "DiffuseAlbedo"]
SPHERICAL = "fisheyeSpherical"
SUBFRAMES = 32
JOINT_M = 0.1


@dataclass(frozen=True)
class Keypoint:
    u: float
    v: float
    occluded: bool
    position: Gf.Vec3d


@dataclass(frozen=True)
class Annotation:
    entity: str
    part: str | None
    label: str
    box: tuple[int, int, int, int]
    visible: float
    mask: np.ndarray


@dataclass(frozen=True)
class Pinhole:
    focal_px: float
    width: int
    height: int
    depth = "distance_to_image_plane"

    def project(self, x, y, z):
        return self.width / 2 - self.focal_px * x / z, self.height / 2 + self.focal_px * y / z, -z

    def unproject(self, u, v, depth):
        return Gf.Vec3d((u - self.width / 2) / self.focal_px * depth, (self.height / 2 - v) / self.focal_px * depth, -depth)

    def pixels(self, metres, reach):
        return metres * self.focal_px / reach

    def centre(self, rows, columns):
        return (columns.min() + columns.max()) / 2, (rows.min() + rows.max()) / 2


@dataclass(frozen=True)
class Spherical:
    width: int
    height: int
    near: float
    depth = "distance_to_camera"

    # On a spherical camera, distance_to_camera counts from the near clip.
    def project(self, x, y, z):
        reach = Gf.Vec3d(x, y, z).GetLength()
        return (0.5 + atan2(x, -z) / (2 * pi)) * self.width, (0.5 - asin(y / reach) / pi) * self.height, reach - self.near

    def unproject(self, u, v, depth):
        azimuth, elevation = (u / self.width - 0.5) * 2 * pi, (0.5 - v / self.height) * pi
        return Gf.Vec3d(sin(azimuth) * cos(elevation), sin(elevation), -cos(azimuth) * cos(elevation)) * (depth + self.near)

    def pixels(self, metres, reach):
        return metres / (reach + self.near) * self.width / (2 * pi)

    # a thing behind the camera wraps across the panorama's seam, so its box spans the whole width
    def centre(self, rows, columns):
        azimuths = columns / self.width * 2 * pi
        mean = atan2(np.sin(azimuths).mean(), np.cos(azimuths).mean()) % (2 * pi)
        return mean / (2 * pi) * self.width, (rows.min() + rows.max()) / 2


@dataclass(frozen=True)
class Frame:
    image: Image
    rgb: np.ndarray
    light: np.ndarray
    annotations: list[Annotation]
    keypoints: dict[str, dict[str, Keypoint]]
    depth: np.ndarray | None
    pose: Gf.Matrix4d | None
    projection: Pinhole | Spherical

    def point(self, entity, part, box):
        x_min, y_min, x_max, y_max = box
        region = np.s_[y_min : y_max + 1, x_min : x_max + 1]
        mask = next(a.mask for a in self.annotations if a.entity == entity and a.part == part)
        rows, columns = np.nonzero(mask[region])
        depth = float(np.median(self.depth[region][mask[region]]))
        u, v = self.projection.centre(rows + y_min, columns + x_min)
        return self.world_point(u, v, depth)

    def world_point(self, u, v, depth):
        return tuple(self.pose.Transform(self.projection.unproject(u, v, depth)))


class Lens:
    """A camera's render product and annotators, kept for as long as the camera itself and rendered only inside grab."""

    def __init__(self, camera, resolution):
        import omni.replicator.core as rep

        self.camera = camera
        self.resolution = resolution
        self.product = render_product("lens", camera, resolution)
        width, height = resolution
        lens = UsdGeom.Camera(camera)
        if camera.GetAttribute("cameraProjectionType").Get() == SPHERICAL:
            self.projection = Spherical(width, height, lens.GetClippingRangeAttr().Get()[0])
        else:
            self.projection = Pinhole(lens.GetFocalLengthAttr().Get() / lens.GetHorizontalApertureAttr().Get() * width, width, height)
        self.annotators = {name: rep.AnnotatorRegistry.get_annotator(name) for name in ANNOTATORS + [self.projection.depth]}
        for annotator in self.annotators.values():
            annotator.attach(self.product)
        self.product.hydra_texture.set_updates_enabled(False)

    def close(self):
        for annotator in self.annotators.values():
            annotator.detach()
        self.product.destroy()

    def grab(self, image_id, people):
        import omni.replicator.core as rep

        self.product.hydra_texture.set_updates_enabled(True)
        rep.orchestrator.step(rt_subframes=SUBFRAMES, delta_time=0.0, pause_timeline=False)
        data = {name: annotator.get_data() for name, annotator in self.annotators.items()}
        self.product.hydra_texture.set_updates_enabled(False)
        rgb = np.asarray(data["rgb"])[..., :3]
        depth = np.asarray(data[self.projection.depth])
        width, height = self.resolution
        if depth.shape != (height, width):
            raise RuntimeError(f"{self.camera.GetPath()} rendered {depth.shape} depth, expected {(height, width)}")
        pose = UsdGeom.Xformable(self.camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        joints = {person.id: project(person.joints(), pose.GetInverse(), self.projection, depth) for person in people}
        return Frame(
            image=Image(image_id, png(rgb)),
            rgb=rgb,
            light=light(rgb, np.asarray(data["DiffuseAlbedo"])),
            annotations=annotations(self.camera.GetStage(), data["bounding_box_2d_tight"], data["instance_segmentation"], joints),
            keypoints=joints,
            depth=depth,
            pose=pose,
            projection=self.projection,
        )


def render_product(kind, camera, resolution):
    """Isaac keeps a product's buffers under its name until exit, so a camera's name comes from its path and is reused on
    every stage; fixed width, since destroying a product resets every graph its name prefixes."""
    import omni.replicator.core as rep

    digest = sha256(str(camera.GetPath()).encode()).hexdigest()[:16]
    return rep.create.render_product(str(camera.GetPath()), tuple(resolution), force_new=True, name=f"{kind}_{digest}")


def annotations(stage, boxes, segmentation, joints):
    instances = np.asarray(segmentation["data"])
    labelled = [(int(instance), path) for instance, path in segmentation["info"]["idToLabels"].items()]
    found = []
    for row, path in zip(boxes["data"], boxes["info"]["primPaths"]):
        _, _, entity, *below = path.split("/")
        occlusion = float(row["occlusionRatio"])
        found.append(
            Annotation(
                entity=entity,
                part=below[-1] if below else None,
                label=label(stage.GetPrimAtPath(path)),
                box=(int(row["x_min"]), int(row["y_min"]), int(row["x_max"]), int(row["y_max"])),
                visible=visible_joints(joints[entity], instances.shape) if entity in joints else 1.0 - max(occlusion, 0.0),
                mask=np.isin(instances, [instance for instance, part in labelled if part == path or part.startswith(path + "/")]),
            )
        )
    return found


def light(rgb, albedo):
    height, width = rgb.shape[:2]
    albedo = np.repeat(np.repeat(albedo, height // albedo.shape[0], axis=0), width // albedo.shape[1], axis=1)
    reflects = luminance(albedo[..., :3].astype(np.float32) / 255)
    white = np.clip(luminance(linear(rgb)) / np.where(reflects > 0, reflects, 1), 0.0, 1.0)
    return np.where(reflects > 0, 255 * encoded(white), np.nan)


def linear(rgb):
    value = rgb.astype(np.float32) / 255
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def encoded(value):
    return np.where(value <= 0.0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - 0.055)


def luminance(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def project(joints, world_to_camera, projection, depth):
    height, width = depth.shape
    projected = {}
    for name, position in joints.items():
        x, y, z = world_to_camera.Transform(position)
        in_front = z < 0 or isinstance(projection, Spherical)
        u, v, reach = projection.project(x, y, z) if in_front else (-1.0, -1.0, 0.0)
        in_view = in_front and 0 <= u < width and 0 <= v < height
        projected[name] = Keypoint(u, v, in_view and hidden(depth, projection, u, v, reach), position)
    return projected


def hidden(depth, projection, u, v, reach):
    """A joint is hidden when no surface within a body part's width of it lies at its own depth."""
    radius = max(1, round(projection.pixels(JOINT_M, reach)))
    height, width = depth.shape
    around = depth[max(int(v) - radius, 0) : min(int(v) + radius + 1, height), max(int(u) - radius, 0) : min(int(u) + radius + 1, width)]
    return not bool((abs(around - reach) <= JOINT_M).any())


def visible_joints(joints, shape):
    height, width = shape
    in_view = [joints[name].occluded for name in DETECTOR_JOINTS if 0 <= joints[name].u < width and 0 <= joints[name].v < height]
    return 1.0 - float(np.mean(in_view)) if in_view else 0.0


def png(rgb):
    buffer = io.BytesIO()
    Picture.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()
