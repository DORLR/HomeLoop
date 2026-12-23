import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy import ndimage

from homeloop.sim.looks import bind, surface
from homeloop.sim.stage import bbox_cache, surfaces

CELL_M = 0.04
SAMPLES_PER_CELL = 4
LOFT_M = 0.04
OVERHANG_M = 0.03
# The duvet spans hollows narrower than this share of the sleeper's width, between her limbs and beside her
BRIDGED = 4
# How far a duvet hangs past each side of its mattress
HANG_M = 0.25
COLOR = (0.80, 0.78, 0.74)
ROUGHNESS = 0.95


class Cover:
    """A duvet over a bed with its sleeper inside: the mattress from her shoulders to its foot, raised where she lies."""

    def __init__(self, stage, path, bed, body, hip, shoulder):
        self.stage, self.path = stage, path
        to_world = np.array(UsdGeom.Xformable(bed).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        to_bed = np.linalg.inv(to_world)
        on_bed = [points @ to_bed[:3, :3] + to_bed[3, :3] for points in (body, np.array([hip, shoulder]))]
        sheet = spread(bed, to_bed, *on_bed)
        lay(stage, path, sheet @ to_world[:3, :3] + to_world[3, :3])

    def remove(self):
        self.stage.RemovePrim(self.path)
        self.stage.RemovePrim(f"{self.path}_look")


def spread(bed, to_bed, body, joints):
    """The duvet as a grid of points in the bed's frame: over the mattress from the shoulders to its foot, its sides and
    foot hanging down to whatever stands beside the mattress and its top edge turned under onto her. The mattress is
    where the bed's top stands within her hips' height of the level under them."""
    (hip, shoulder), box = joints, bbox_cache().ComputeUntransformedBound(bed).ComputeAlignedRange()
    low, high = np.array(box.GetMin()), np.array(box.GetMax())
    along = int(abs(hip[1] - shoulder[1]) > abs(hip[0] - shoulder[0]))
    across = 1 - along
    toward_feet = np.sign(hip[along] - shoulder[along])
    start, end = shoulder[along], high[along] if toward_feet > 0 else low[along]
    u = np.linspace(start, end, max(2, int(np.ceil(abs(end - start) / CELL_M))) + 1)
    v = np.linspace(low[across], high[across], max(2, int(np.ceil((high[across] - low[across]) / CELL_M))) + 1)
    bed_top = top_surface(bed, to_bed, along, across, u, v, hip[2])
    mattress = bed_top[np.abs(u - hip[along]).argmin(), np.abs(v - hip[across]).argmin()]
    on = np.abs(np.nan_to_num(top_surface(bed, to_bed, along, across, u, v, np.inf), nan=np.inf) - mattress) < hip[2] - mattress
    columns = np.flatnonzero(on.mean(axis=0) > 0.5)
    rows = np.flatnonzero(on[:, columns].mean(axis=1) > 0.5)
    beside = np.fmax(mattress - HANG_M, np.pad(bed_top, 1, constant_values=np.nan))
    left, right, foot = beside[1:rows[-1] + 2, columns[0]], beside[1:rows[-1] + 2, columns[-1] + 2], beside[rows[-1] + 2, columns[0] + 1:columns[-1] + 2]
    u, v, bed_top = u[:rows[-1] + 1], v[columns[0]:columns[-1] + 1], bed_top[:rows[-1] + 1, columns[0]:columns[-1] + 1]
    lain = settled(body, along, across, u, v, np.where(np.isnan(bed_top), mattress, bed_top))
    grid = np.zeros((len(u) + 2, len(v) + 2, 3))
    grid[1:-1, 1:-1, along], grid[1:-1, 1:-1, across] = u[:, None], v[None, :]
    grid[1:-1, 1:-1, 2] = draped(lain, int(np.ptp(body[:, across]) / CELL_M) // BRIDGED)
    grid[1:-1, 0] = grid[1:-1, 1] - np.eye(3)[across] * OVERHANG_M
    grid[1:-1, -1] = grid[1:-1, -2] + np.eye(3)[across] * OVERHANG_M
    grid[0], grid[-1] = (grid[row] + np.eye(3)[along] * toward_feet * OVERHANG_M for row in (1, -2))
    grid[0, 1:-1, 2] = lain[0]
    grid[1:-1, 0, 2], grid[1:-1, -1, 2] = np.minimum(left, grid[1:-1, 1, 2]), np.minimum(right, grid[1:-1, -2, 2])
    grid[-1, 1:-1, 2] = np.minimum(foot, grid[-2, 1:-1, 2])
    grid[[0, -1], 0, 2], grid[[0, -1], -1, 2] = grid[[1, -2], 0, 2], grid[[1, -2], -1, 2]
    return grid


def lay(stage, path, grid):
    rows, width = grid.shape[:2]
    normals = np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1))
    normals *= np.sign(normals[:-1, 1:-1, 2].sum()) / np.linalg.norm(normals, axis=2, keepdims=True)
    faces = [corner for row in range(rows - 1) for column in range(width - 1)
             for corner in (row * width + column, row * width + column + 1, (row + 1) * width + column + 1, (row + 1) * width + column)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in grid.reshape(-1, 3)])
    mesh.CreateFaceVertexCountsAttr([4] * (len(faces) // 4))
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(mesh.GetPointsAttr().Get()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr([Gf.Vec3f(*normal) for normal in normals.reshape(-1, 3)])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateDoubleSidedAttr(True)
    bind(mesh, surface(stage, f"{path}_look", COLOR, ROUGHNESS))


def settled(body, along, across, u, v, bed_top):
    """The bed's top over a grid with the body lying on it."""
    rows = np.rint((body[:, along] - u[0]) / (u[1] - u[0])).astype(int)
    columns = np.rint((body[:, across] - v[0]) / (v[1] - v[0])).astype(int)
    inside = (rows >= 0) & (rows < len(u)) & (columns >= 0) & (columns < len(v))
    lain = bed_top.copy()
    np.maximum.at(lain, (rows[inside], columns[inside]), body[inside, 2])
    return lain


def draped(lain, reach):
    """Cloth heights over what it lies on: bridging hollows narrower than `reach` cells and sloping away over as far."""
    return np.maximum(ndimage.gaussian_filter(ndimage.maximum_filter(lain, reach, mode="nearest"), reach / 2, mode="nearest"), lain) + LOFT_M


def neighbourhood(grid, reduce):
    padded = np.pad(grid, 1, mode="edge")
    return reduce([padded[i:i + grid.shape[0], j:j + grid.shape[1]] for i in range(3) for j in range(3)], axis=0)


def top_surface(prim, to_local, along, across, u, v, ceiling):
    """The highest surface of a prim over each grid node, below a ceiling; nan where it has none."""
    corners = surfaces(prim, to_local)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    which = np.repeat(np.arange(len(corners)), np.ceil(area / CELL_M**2 * SAMPLES_PER_CELL).astype(int))
    rng = np.random.default_rng(0)
    a, b = rng.random(len(which)), rng.random(len(which))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    chosen = corners[which]
    points = chosen[:, 0] + a[:, None] * (chosen[:, 1] - chosen[:, 0]) + b[:, None] * (chosen[:, 2] - chosen[:, 0])
    points = points[points[:, 2] < ceiling]
    rows = np.rint((points[:, along] - u[0]) / (u[1] - u[0])).astype(int)
    columns = np.rint((points[:, across] - v[0]) / (v[1] - v[0])).astype(int)
    inside = (rows >= 0) & (rows < len(u)) & (columns >= 0) & (columns < len(v))
    top = np.full((len(u), len(v)), -np.inf)
    np.maximum.at(top, (rows[inside], columns[inside]), points[inside, 2])
    top = neighbourhood(top, np.max)
    return np.where(np.isinf(top), np.nan, top)
