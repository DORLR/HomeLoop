import math
from functools import cache
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSemantics, UsdShade, UsdSkel

from homeloop.sim import navigation
from homeloop.sim.looks import bind, surface

ASSETS = Path(__file__).resolve().parents[2] / "assets"
MATERIALS = ASSETS / "materials"
CEILING_PAINT = Gf.Vec3f(0.93, 0.93, 0.92)
PAINT_ROUGHNESS = 0.9
TRIM_PAINT = Gf.Vec3f(0.95, 0.94, 0.91)
TRIM_ROUGHNESS = 0.6
CASING_WIDTH_M = 0.07
CASING_PROUD_M = 0.025
SIDING_PROUD_M = 0.012
OUTDOOR_PROBE_M = 0.3
ROOF_OVERHANG_M = 0.3
FLOOR_LIFT_M = 0.003
GROUND_MARGIN_M = 30.0
BOX_TRIANGLES = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
BOX_FACES = [3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
# Exposure settles within one capture's subframes, so a frame's brightness depends on what it sees, not on what rendered before
AUTO_EXPOSURE = {"/rtx/post/histogram/enabled": True, "/rtx/post/histogram/useExposureClamping": True, "/rtx/post/histogram/minEV": 0.5,
                 "/rtx/post/histogram/tau": 100.0}


def new_stage():
    import carb
    import omni.usd

    context = omni.usd.get_context()
    context.new_stage()
    for key, value in AUTO_EXPOSURE.items():
        carb.settings.get_settings().set(key, value)
    return context.get_stage()


def build_stage(stage, ground, walls, rooms, openings, roofs, wall_colour):
    UsdGeom.Xform.Define(stage, "/World/walls")
    UsdGeom.Xform.Define(stage, "/World/ceilings")
    UsdGeom.Xform.Define(stage, "/World/roofs")
    corners = [corner for room in rooms.values() for corner in room["outline"]]
    low = [min(axis) - GROUND_MARGIN_M for axis in zip(*corners)]
    high = [max(axis) + GROUND_MARGIN_M for axis in zip(*corners)]
    lawn = flat(stage, "/World/ground", [[low, (high[0], low[1]), high, (low[0], high[1])]], -FLOOR_LIFT_M)
    bind(lawn, mdl_material(stage, ground))
    wall_paint = surface(stage, "/World/materials/wall_paint", wall_colour, PAINT_ROUGHNESS)
    ceiling_paint = surface(stage, "/World/materials/ceiling_paint", CEILING_PAINT, PAINT_ROUGHNESS)
    trim_paint = surface(stage, "/World/materials/trim_paint", TRIM_PAINT, TRIM_ROUGHNESS)
    for id, room in rooms.items():
        bind(flat(stage, f"/World/floors/{id}", rings(room), FLOOR_LIFT_M), mdl_material(stage, room["floor"]))
        if "ceiling_m" in room:
            bind(flat(stage, f"/World/ceilings/{id}", rings(room), room["ceiling_m"], down=True), ceiling_paint)
    ends = grown(walls)
    for id, wall in walls.items():
        for index, piece in enumerate(wall_pieces(wall, openings[id], ends[id])):
            bind(box(stage, f"/World/walls/{id}/piece_{index}", piece_corners(wall, piece, wall["thickness"], 0.0), piece[2], piece[3]), wall_paint)
            for side, (sign, room) in enumerate(faces(rooms, wall, piece)):
                finish = wall.get("siding") if room is None else room.get("tiles")
                if finish:
                    bind(siding(stage, f"/World/walls/{id}/finish_{index}_{side}", wall, piece, sign), mdl_material(stage, finish))
        for index, piece in enumerate(casing_pieces(wall, openings[id])):
            corners = piece_corners(wall, piece, wall["thickness"] + 2 * CASING_PROUD_M, 0.0)
            bind(box(stage, f"/World/walls/{id}/casing_{index}", corners, piece[2], piece[3]), trim_paint)
    for index, roof in enumerate(roofs):
        gable_roof(stage, f"/World/roofs/roof_{index}", roof, mdl_material(stage, roof["material"]), mdl_material(stage, roof["siding"]))
    return stage


def wall_solids(walls, openings):
    solids, ends = [], grown(walls)
    for id, wall in walls.items():
        along = tuple(wall_frame(wall)[1])
        for pieces, thickness in ((wall_pieces(wall, openings[id], ends[id]), wall["thickness"]),
                                  (casing_pieces(wall, openings[id]), wall["thickness"] + 2 * CASING_PROUD_M)):
            solids += [navigation.box([(x, y, z) for x, y in piece_corners(wall, piece, thickness, 0.0) for z in piece[2:]], along) for piece in pieces]
    return solids


def oriented(corners, matrix):
    axis = matrix.TransformDir(Gf.Vec3d(1, 0, 0))
    if math.hypot(axis[0], axis[1]) < 1e-6:
        axis = matrix.TransformDir(Gf.Vec3d(0, 1, 0))
    return navigation.box([tuple(corner) for corner in corners], (axis[0], axis[1]))


def world_corners(bound):
    return [bound.GetMatrix().Transform(bound.GetRange().GetCorner(index)) for index in range(8)]


def grown(walls):
    """How far each end of a wall reaches past its point: half its thickness where it meets another wall, closing the corner."""
    return {id: tuple(wall["thickness"] / 2 if any(meets(point, wall, other) for key, other in walls.items() if key != id) else 0.0
                      for point in (wall["from"], wall["to"])) for id, wall in walls.items()}


def meets(point, wall, other):
    return ring_distance(point, [other["from"], other["to"]]) < (wall["thickness"] + other["thickness"]) / 2


def wall_pieces(wall, openings, ends):
    edges = [-ends[0], *sorted(edge for offset, width, _, _ in openings for edge in (offset, offset + width))]
    edges.append(math.dist(wall["from"], wall["to"]) + ends[1])
    pieces = [(start, end, 0.0, wall["height"]) for start, end in zip(edges[::2], edges[1::2])]
    for offset, width, bottom, top in openings:
        pieces += [(offset, offset + width, 0.0, bottom), (offset, offset + width, top, wall["height"])]
    return [piece for piece in pieces if piece[0] < piece[1] and piece[2] < piece[3]]


def casing_pieces(wall, openings):
    pieces = []
    for offset, width, bottom, top in openings:
        left = max([offset - CASING_WIDTH_M] + [start + span for start, span, _, _ in openings if start < offset])
        right = min([offset + width + CASING_WIDTH_M] + [start for start, _, _, _ in openings if start > offset])
        pieces += [(left, offset, bottom, top), (offset + width, right, bottom, top), (left, right, top, top + CASING_WIDTH_M)]
        if bottom > 0:
            pieces.append((left, right, bottom - CASING_WIDTH_M, bottom))
    return [piece for piece in pieces if piece[0] < piece[1]]


def wall_frame(wall):
    start, end = Gf.Vec2d(*wall["from"]), Gf.Vec2d(*wall["to"])
    along = (end - start).GetNormalized()
    return start, along, Gf.Vec2d(-along[1], along[0])


def piece_corners(wall, piece, thickness, shift):
    start, along, across = wall_frame(wall)
    near, far = start + along * piece[0] + across * shift, start + along * piece[1] + across * shift
    half = across * thickness / 2
    return [near - half, far - half, far + half, near + half]


def faces(rooms, wall, piece):
    """Each side of a wall piece and the indoor room it faces, or None where it faces outdoors."""
    start, along, across = wall_frame(wall)
    middle = start + along * (piece[0] + piece[1]) / 2
    probe = wall["thickness"] / 2 + OUTDOOR_PROBE_M
    for sign in (1.0, -1.0):
        point = middle + across * sign * probe
        yield sign, next((room for room in rooms.values() if "ceiling_m" in room and inside(point, room)), None)


def siding(stage, path, wall, piece, sign):
    start, along, across = wall_frame(wall)
    face = across * sign * (wall["thickness"] / 2 + SIDING_PROUD_M)
    near, far = start + along * (piece[0] - SIDING_PROUD_M) + face, start + along * (piece[1] + SIDING_PROUD_M) + face
    points = [Gf.Vec3f(near[0], near[1], piece[2]), Gf.Vec3f(far[0], far[1], piece[2]), Gf.Vec3f(far[0], far[1], piece[3]), Gf.Vec3f(near[0], near[1], piece[3])]
    return polygon(stage, path, points, [(piece[0], piece[2]), (piece[1], piece[2]), (piece[1], piece[3]), (piece[0], piece[3])])


def gable_roof(stage, path, roof, shingles, gables):
    axis = 0 if roof["ridge"] == "x" else 1
    along = [corner[axis] for corner in roof["outline"]]
    across = [corner[1 - axis] for corner in roof["outline"]]
    a0, a1, c0, c1 = min(along), max(along), min(across), max(across)
    slope = math.tan(math.radians(roof["pitch_deg"]))
    middle = (c0 + c1) / 2
    ridge = roof["eave_m"] + (middle - c0) * slope
    eave = roof["eave_m"] - ROOF_OVERHANG_M * slope
    rafter = math.hypot(middle - c0 + ROOF_OVERHANG_M, ridge - eave)

    def point(a, c, z):
        return Gf.Vec3f(a, c, z) if axis == 0 else Gf.Vec3f(c, a, z)

    start, end = a0 - ROOF_OVERHANG_M, a1 + ROOF_OVERHANG_M
    for name, edge in (("slope_low", c0 - ROOF_OVERHANG_M), ("slope_high", c1 + ROOF_OVERHANG_M)):
        points = [point(start, edge, eave), point(end, edge, eave), point(end, middle, ridge), point(start, middle, ridge)]
        bind(polygon(stage, f"{path}/{name}", points, [(start, 0), (end, 0), (end, rafter), (start, rafter)]), shingles)
    for name, a in (("gable_start", a0), ("gable_end", a1)):
        points = [point(a, c0, roof["eave_m"]), point(a, c1, roof["eave_m"]), point(a, middle, ridge)]
        bind(polygon(stage, f"{path}/{name}", points, [(c0, roof["eave_m"]), (c1, roof["eave_m"]), (middle, ridge)]), gables)


def flat(stage, path, rings, z, down=False):
    faces = [face[::-1] if down else face for face in slabs(rings)]
    corners = [corner for face in faces for corner in face]
    return polygon(stage, path, [Gf.Vec3f(x, y, z) for x, y in corners], corners, [len(face) for face in faces])


def slabs(rings):
    """The area inside these rings as trapezoids: in each strip between two corners' y, one between each pair of edges crossing it."""
    edges = [(a, b) for ring in rings for a, b in zip(ring, [*ring[1:], ring[0]]) if a[1] != b[1]]
    at = lambda edge, y: edge[0][0] + (y - edge[0][1]) * (edge[1][0] - edge[0][0]) / (edge[1][1] - edge[0][1])
    ys = sorted({corner[1] for ring in rings for corner in ring})
    for low, high in zip(ys, ys[1:]):
        middle = (low + high) / 2
        crossing = sorted((edge for edge in edges if (edge[0][1] > middle) != (edge[1][1] > middle)), key=lambda edge: at(edge, middle))
        for left, right in zip(crossing[::2], crossing[1::2]):
            yield [(at(left, low), low), (at(right, low), low), (at(right, high), high), (at(left, high), high)]


def polygon(stage, path, points, uvs, counts=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(points))
    mesh.CreateFaceVertexCountsAttr(counts or [len(points)])
    mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    texture = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    texture.Set([Gf.Vec2f(u, v) for u, v in uvs])
    return mesh


def box(stage, path, corners, z_min, z_max):
    mesh = UsdGeom.Mesh.Define(stage, path)
    points = [Gf.Vec3f(x, y, z) for z in (z_min, z_max) for x, y in corners]
    mesh.CreatePointsAttr(points)
    mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(points))
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(BOX_FACES)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def mdl_material(stage, name):
    path = f"/World/materials/{name.replace('/', '_')}"
    if not stage.GetPrimAtPath(path):
        UsdShade.Material.Define(stage, path).GetPrim().GetReferences().AddReference(str(MATERIALS / f"{name}.usda"))
    return UsdShade.Material(stage.GetPrimAtPath(path))


def dwelling(room):
    """Inside the home: under its ceiling, and not a space the building shares, such as the landing at its door."""
    return "ceiling_m" in room and not room.get("shared", False)


def rings(room):
    """A room's floor as its outline and the outline of each hole in it, such as a stairwell a hallway wraps."""
    return [room["outline"], *room.get("holes", [])]


def inside(point, room):
    return enclosed(point, rings(room))


def enclosed(point, rings):
    """Whether a point lies inside these rings, a ring inside another being a hole in it."""
    x, y = point[0], point[1]
    crossings = 0
    for corners in rings:
        for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1]):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                crossings += 1
    return crossings % 2 == 1


def edge_distance(point, room):
    """How far a point lies from the nearest edge of a room's floor."""
    return min(ring_distance(point, ring) for ring in rings(room))


def ring_distance(point, ring):
    starts = np.asarray(ring, float)
    spans = np.roll(starts, -1, axis=0) - starts
    lengths = np.einsum("ij,ij->i", spans, spans)
    here = np.asarray(point[:2], float)
    along = np.einsum("ij,ij->i", here - starts, spans)
    reach = np.clip(np.divide(along, lengths, out=np.zeros_like(along), where=lengths > 0), 0.0, 1.0)
    return float(np.min(np.linalg.norm(starts + spans * reach[:, None] - here, axis=1)))


def distance_to_edge(room, origin, direction):
    x, y = origin[0], origin[1]
    dx, dy = direction[0], direction[1]
    distances = []
    for (x1, y1), (x2, y2) in ((start, end) for corners in rings(room) for start, end in zip(corners, [*corners[1:], corners[0]])):
        ex, ey = x2 - x1, y2 - y1
        cross = dx * ey - dy * ex
        if abs(cross) < 1e-8:
            continue
        along = ((x1 - x) * ey - (y1 - y) * ex) / cross
        across = ((x1 - x) * dy - (y1 - y) * dx) / cross
        if along >= 0 and 0 <= across <= 1:
            distances.append(along)
    return min(distances, default=0.0)


def bbox_cache(purposes=("default", "render")):
    return UsdGeom.BBoxCache(Usd.TimeCode.Default(), list(purposes))


def box_of(prim, purposes=("default", "render")):
    return bbox_cache(purposes).ComputeWorldBound(prim).ComputeAlignedRange()


def asset_size(asset):
    stage = Usd.Stage.Open(str(ASSETS / asset))
    return box_of(stage.GetPseudoRoot()).GetSize()


@cache
def asset_clips(asset):
    stage = Usd.Stage.Open(str(ASSETS / asset))
    return {prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdSkel.Animation)}


def add_asset(stage, entity, parent="/World"):
    prim = UsdGeom.Xform.Define(stage, Sdf.Path(str(parent)).AppendChild(entity.id)).GetPrim()
    prim.GetReferences().AddReference(str(ASSETS / entity.asset))
    UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr([entity.label])
    return prim


def label(prim):
    """A prim's class as perception sees it: only from the applied labels schema, not a bare attribute a source left behind."""
    return UsdSemantics.LabelsAPI(prim, "class").GetLabelsAttr().Get()[0] if prim.HasAPI(UsdSemantics.LabelsAPI, "class") else None


def set_pose(prim, at, yaw_deg, tilt_deg=0.0):
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*at))
    xform.AddRotateZOp().Set(yaw_deg)
    if tilt_deg:
        xform.AddRotateXOp().Set(tilt_deg)


def drawn(part):
    imageable = UsdGeom.Imageable(part)
    return (part.IsA(UsdGeom.Gprim) and imageable.ComputeVisibility() != UsdGeom.Tokens.invisible
            and imageable.ComputePurpose() != UsdGeom.Tokens.guide)


def triangles(part, to_local):
    """A shape's triangles in the given frame: a mesh's own faces, any other shape its box."""
    time = Usd.TimeCode.Default()
    if part.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(part)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        fans = np.array([(start, start + k, start + k + 1) for start, count in zip(starts, counts) for k in range(1, count - 1)])
        corners = points[indices[fans]]
    else:
        box = bbox_cache().ComputeUntransformedBound(part).ComputeAlignedRange()
        corners = np.array([[box.GetCorner(index) for index in face] for face in BOX_TRIANGLES], dtype=float)
    to_frame = np.array(UsdGeom.Xformable(part).ComputeLocalToWorldTransform(time)) @ to_local
    return corners @ to_frame[:3, :3] + to_frame[3, :3]


def surfaces(prim, to_local=np.eye(4)):
    """Every drawn triangle under a prim, in the given frame."""
    return np.vstack([triangles(part, to_local) for part in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if drawn(part)])


def surface_m(corners, point):
    """How far a point lies from the nearest of these triangles."""
    point = np.asarray(point, float)
    edges = [(corners[:, i], corners[:, (i + 1) % 3]) for i in range(3)]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(normal, axis=1)
    normal = normal / np.maximum(area, 1e-12)[:, None]
    height = np.einsum("ij,ij->i", point - corners[:, 0], normal)
    foot = point - height[:, None] * normal
    over = (area > 0) & np.all([np.einsum("ij,ij->i", np.cross(end - start, foot - start), normal) >= 0 for start, end in edges], axis=0)
    return np.min(np.where(over, np.abs(height), np.min([segment_m(point, start, end) for start, end in edges], axis=0)))


def segment_m(point, start, end):
    run = end - start
    along = np.clip(np.einsum("ij,ij->i", point - start, run) / np.maximum(np.einsum("ij,ij->i", run, run), 1e-12), 0.0, 1.0)
    return np.linalg.norm(point - start - along[:, None] * run, axis=1)
