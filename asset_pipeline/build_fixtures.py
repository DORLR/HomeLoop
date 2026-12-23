from math import ceil, sqrt
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdSemantics, UsdShade

ASSETS = Path(__file__).resolve().parents[1] / "assets"
FINISHES = {
    # name: (linear color, roughness, metallic, opacity)
    "paint": ((0.85, 0.83, 0.77), 0.5, 0.0, 1.0),
    "cabinet": ((0.85, 0.85, 0.85), 0.5, 0.0, 1.0),
    "oak": ((0.34, 0.17, 0.064), 0.55, 0.0, 1.0),
    "walnut": ((0.073, 0.033, 0.016), 0.5, 0.0, 1.0),
    "steel": ((0.48, 0.49, 0.5), 0.3, 1.0, 1.0),
    "brass": ((0.57, 0.34, 0.1), 0.35, 1.0, 1.0),
    "plastic": ((0.89, 0.89, 0.87), 0.45, 0.0, 1.0),
    "dark": ((0.01, 0.01, 0.012), 0.4, 0.0, 1.0),
    "porcelain": ((0.91, 0.91, 0.89), 0.12, 0.0, 1.0),
    "stone": ((0.64, 0.62, 0.57), 0.35, 0.0, 1.0),
    "glass": ((0.69, 0.83, 0.89), 0.02, 0.0, 0.12),
    "mirror": ((0.9, 0.9, 0.9), 0.02, 1.0, 1.0),
    "linen": ((0.85, 0.83, 0.75), 0.9, 0.0, 1.0),
    "duvet": ((0.26, 0.34, 0.45), 0.9, 0.0, 1.0),
    "sage": ((0.26, 0.34, 0.23), 0.9, 0.0, 1.0),
    "clay": ((0.3, 0.14, 0.1), 0.9, 0.0, 1.0),
    "fabric": ((0.17, 0.17, 0.19), 0.9, 0.0, 1.0),
    "blind": ((0.86, 0.83, 0.76), 0.9, 0.0, 1.0),
    "curtain": ((0.32, 0.36, 0.33), 0.95, 0.0, 1.0),
    "basket": ((0.12, 0.3, 0.62), 0.45, 0.0, 1.0),
    "diffuser": ((0.8, 0.8, 0.78), 0.6, 0.0, 1.0),
    "glow": ((0.8, 0.8, 0.78), 0.6, 0.0, 1.0),
    "led": ((0.02, 0.02, 0.02), 0.3, 0.0, 1.0),
    "lit_led": ((0.02, 0.02, 0.02), 0.3, 0.0, 1.0),
}
GLOWS = {
    # name: linear emissive color
    "glow": (40.0, 38.0, 34.0),
    "lit_led": (20.0, 20.0, 19.0),
}
BAG_M = (0.28, 0.23, 0.30)
GUSSET_M = 0.015
RIM_M = 0.03
RIM_OUT_M = 0.002
HANDLE_SPAN_M = 0.07
HANDLE_RISE_M = 0.11
HANDLE_GAP_M = 0.012
CORD_M = 0.004
TILE_M = 0.3
SEGMENTS = 48
DRUM_CENTRE = (0.0, 0.42)
DRUM_MOUTH_M = 0.19
DRUM_RADIUS_M = 0.24
DRUM_FRONT_M = 0.3
# How far up the drum's curve a load of laundry comes to rest, which sets how wide the drum is where it lies
LAUNDRY_REST_M = 0.08
DRUM_BACK_M = -0.28
DOOR_RADIUS_M = 0.24
DOOR_WINDOW_M = 0.165
PEDESTAL_M = 0.345
LAMP_RADIUS_M = 0.02
DRUM_LAMP = 100000.0
# A casement leaf is at most this wide, so a wider unit is divided by mullions
LEAF_M = 0.9
MULLION_M = 0.06
FRAME_M = 0.05
STILE_M = 0.045
CASEMENT_DEG = 45.0
RADIATOR_DEEP_M = 0.1
RADIATOR_LIFT_M = 0.12
HOOD_DEEP_M = 0.5
HOOD_RISE_M = 0.85
CURTAIN_OVERHANG_M = 0.2
CURTAIN_HEM_M = 0.02
PLEAT_M = 0.12
PLEAT_DEPTH_M = 0.035
CLOTH_TILE_M = 0.25
# How far a cushion's ends are drawn in from its middle
PLUMP = 0.16
WARDROBE_M = 2.2
COUNTER_M = 0.9
COUNTER_PLINTH_M = 0.1
BASKET_M = (0.29, 0.2, 0.27)
BASKET_WALL_M = 0.012
PLATE_M = (0.0056, 0.0698, 0.1143)
PADDLE_M = (0.006, 0.0333, 0.0668)
ROCKER_DEG = 5.0
LED_M = (0.001, 0.004, 0.03)
PILL_BOX_M = (0.188, 0.038, 0.020)
PILL_LID_M = 0.003
PILL_GROOVE_M = 0.0015
PILL_TAB_M = 0.003
PILL_HINGE_M = 0.002
BULB_INTENSITY = 90000.0


class Asset:
    def __init__(self, path):
        target = ASSETS / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
        self.stage = Usd.Stage.CreateNew(str(target))
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.root = UsdGeom.Xform.Define(self.stage, f"/{target.stem}").GetPath()
        self.stage.SetDefaultPrim(self.stage.GetPrimAtPath(self.root))

    def group(self, name):
        return UsdGeom.Xform.Define(self.stage, self.root.AppendPath(name))

    def cuboid(self, name, low, high, finish):
        cube = UsdGeom.Cube.Define(self.stage, self.root.AppendPath(name))
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set((Gf.Vec3d(*low) + Gf.Vec3d(*high)) / 2)
        cube.AddScaleOp().Set(Gf.Vec3d(*high) - Gf.Vec3d(*low))
        self.finish(cube, finish)

    def carcass(self, name, low, high, finish):
        """A box with its +x face left out, so an opened door shows a space and not a panel."""
        (x0, y0, z0), (x1, y1, z1) = low, high
        corners = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        faces = [(0, 1, 3, 2), (0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6)]
        mesh = UsdGeom.Mesh.Define(self.stage, self.root.AppendPath(name))
        mesh.CreatePointsAttr([Gf.Vec3f(*corner) for corner in corners])
        mesh.CreateFaceVertexCountsAttr([4] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        self.finish(mesh, finish)

    def plump(self, name, low, high, finish, waist=PLUMP):
        """A cushion, widest through its middle, so it reads as filled rather than sawn from a plank."""
        (x0, y0, z0), (x1, y1, z1) = low, high
        drawn = ((x1 - x0) * waist, (y1 - y0) * waist)
        rings = [(x0 + drawn[0], y0 + drawn[1], x1 - drawn[0], y1 - drawn[1], z0),
                 (x0, y0, x1, y1, (z0 + z1) / 2),
                 (x0 + drawn[0], y0 + drawn[1], x1 - drawn[0], y1 - drawn[1], z1)]
        points = [corner for ax0, ay0, ax1, ay1, z in rings
                  for corner in ((ax0, ay0, z), (ax1, ay0, z), (ax1, ay1, z), (ax0, ay1, z))]
        faces = [(0, 3, 2, 1), (8, 9, 10, 11)]
        for ring in (0, 4):
            faces += [(ring + i, ring + (i + 1) % 4, ring + 4 + (i + 1) % 4, ring + 4 + i) for i in range(4)]
        mesh = UsdGeom.Mesh.Define(self.stage, self.root.AppendPath(name))
        mesh.CreatePointsAttr([Gf.Vec3f(*corner) for corner in points])
        mesh.CreateFaceVertexCountsAttr([4] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.catmullClark)
        self.finish(mesh, finish)

    def cylinder(self, name, centre, radius, height, axis, finish):
        cylinder = UsdGeom.Cylinder.Define(self.stage, self.root.AppendPath(name))
        cylinder.CreateRadiusAttr(radius)
        cylinder.CreateHeightAttr(height)
        cylinder.CreateAxisAttr(axis)
        cylinder.AddTranslateOp().Set(Gf.Vec3d(*centre))
        self.finish(cylinder, finish)

    def finish(self, gprim, name):
        UsdShade.MaterialBindingAPI.Apply(gprim.GetPrim()).Bind(self.material(name))

    def material(self, name):
        path = self.root.AppendChild("finishes").AppendChild(name)
        if not self.stage.GetPrimAtPath(path):
            color, roughness, metallic, opacity = FINISHES[name]
            material = UsdShade.Material.Define(self.stage, path)
            shader = UsdShade.Shader.Define(self.stage, path.AppendChild("shader"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
            if name in GLOWS:
                shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*GLOWS[name]))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return UsdShade.Material(self.stage.GetPrimAtPath(path))

    def hinged(self, part, kind, pivot, axis, limits_deg):
        self.joint(UsdPhysics.RevoluteJoint, f"{part}_hinge", part, kind, pivot, axis, limits_deg)

    def slid(self, part, kind, origin, axis, limits_m):
        self.joint(UsdPhysics.PrismaticJoint, f"{part}_slide", part, kind, origin, axis, limits_m)

    def joint(self, schema, name, part, kind, origin, axis, limits):
        moving = self.group(part)
        moving.AddTranslateOp().Set(Gf.Vec3d(*origin))
        UsdSemantics.LabelsAPI.Apply(moving.GetPrim(), "class").CreateLabelsAttr([kind])
        joint = schema.Define(self.stage, self.root.AppendChild(name))
        joint.CreateBody0Rel().SetTargets([self.root])
        joint.CreateBody1Rel().SetTargets([self.root.AppendPath(part)])
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(limits[0])
        joint.CreateUpperLimitAttr(limits[1])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*origin))

    def inside(self, low, high, part=None):
        area = UsdGeom.Cube.Define(self.stage, self.root.AppendPath(f"{part}/inside" if part else "inside"))
        area.CreateSizeAttr(1.0)
        area.CreatePurposeAttr(UsdGeom.Tokens.guide)
        area.AddTranslateOp().Set((Gf.Vec3d(*low) + Gf.Vec3d(*high)) / 2)
        area.AddScaleOp().Set(Gf.Vec3d(*high) - Gf.Vec3d(*low))

    def lamp(self, at, intensity):
        UsdGeom.Xform.Define(self.stage, self.root.AppendChild("lamp"))
        light = UsdLux.SphereLight.Define(self.stage, self.root.AppendPath("lamp/light"))
        light.CreateRadiusAttr(LAMP_RADIUS_M)
        light.CreateNormalizeAttr(True)
        light.CreateIntensityAttr(intensity)
        light.AddTranslateOp().Set(Gf.Vec3d(*at))

    def grasp(self, kind, at):
        UsdGeom.Scope.Define(self.stage, self.root.AppendChild("grasps"))
        UsdGeom.Xform.Define(self.stage, self.root.AppendPath(f"grasps/{kind}")).AddTransformOp().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*at)))

    def mesh(self, name, points, faces, uvs, material, normals=None):
        mesh = UsdGeom.Mesh.Define(self.stage, self.root.AppendPath(name))
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set([Gf.Vec2f(*uv) for uv in uvs])
        if normals is None:
            normals = [face_normal(points, face) for face in faces for _ in face]
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        else:
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateNormalsAttr([Gf.Vec3f(*normal) for normal in normals])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    def textured(self, name, image, roughness):
        path = self.root.AppendChild("finishes").AppendChild(name)
        material = UsdShade.Material.Define(self.stage, path)
        surface = UsdShade.Shader.Define(self.stage, path.AppendChild("surface"))
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        reader = UsdShade.Shader.Define(self.stage, path.AppendChild("st"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        sampler = UsdShade.Shader.Define(self.stage, path.AppendChild("image"))
        sampler.CreateIdAttr("UsdUVTexture")
        sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(image)
        sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        sampler.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        sampler.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(sampler.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        return material

    def save(self):
        self.stage.Save()


def face_normal(points, face):
    a, b, c = (np.array(points[index], float) for index in face[:3])
    normal = np.cross(b - a, c - b)
    return normal / np.linalg.norm(normal)


def hinged_door(path, width):
    door = Asset(path)
    door.hinged("leaf", "door", (0.0, -width / 2, 0.0), "Z", (-90.0, 0.0))
    door.cuboid("leaf/panel", (-0.02, 0.0, 0.0), (0.02, width, 2.05), "paint")
    for index, x in enumerate((0.02, -0.02)):
        door.cylinder(f"leaf/knob_{index}", (x * 2.5, width - 0.1, 1.0), 0.028, 0.06, "X", "brass")
    door.save()


def glazed_door(path, width):
    door = Asset(path)
    door.hinged("leaf", "door", (0.0, -width / 2, 0.0), "Z", (-90.0, 0.0))
    for index, (low, high) in enumerate(((0.0, 0.1), (width - 0.1, width))):
        door.cuboid(f"leaf/stile_{index}", (-0.025, low, 0.0), (0.025, high, 2.05), "paint")
    door.cuboid("leaf/bottom_rail", (-0.025, 0.1, 0.0), (0.025, width - 0.1, 0.2), "paint")
    door.cuboid("leaf/top_rail", (-0.025, 0.1, 1.95), (0.025, width - 0.1, 2.05), "paint")
    door.cuboid("leaf/pane", (-0.006, 0.1, 0.2), (0.006, width - 0.1, 1.95), "glass")
    for index, x in enumerate((0.025, -0.025)):
        door.cylinder(f"leaf/knob_{index}", (x * 2.2, width - 0.06, 1.0), 0.025, 0.05, "X", "brass")
    door.save()


def doorway(path, width, height):
    """A wide opening between two rooms, trimmed with a casing and hung with no leaf."""
    passage = Asset(path)
    y = width / 2
    passage.cuboid("head", (-FRAME_M, -y, height - FRAME_M), (FRAME_M, y, height), "paint")
    passage.cuboid("jamb_left", (-FRAME_M, -y, 0.0), (FRAME_M, -y + FRAME_M, height - FRAME_M), "paint")
    passage.cuboid("jamb_right", (-FRAME_M, y - FRAME_M, 0.0), (FRAME_M, y, height - FRAME_M), "paint")
    passage.save()


def garage_door():
    door = Asset("doors/garage_door.usda")
    door.hinged("panel", "garage_door", (0.0, 0.0, 2.1), "Y", (-90.0, 0.0))
    door.cuboid("panel/leaf", (-0.03, -2.5, -2.1), (0.03, 2.5, 0.0), "paint")
    for index, z in enumerate((0.52, 1.05, 1.58)):
        door.cuboid(f"panel/groove_{index}", (0.03, -2.45, z - 2.11), (0.035, 2.45, z - 2.09), "plastic")
    door.save()


def window_frame(window, width, height):
    """Sill, head, jambs and a mullion between bays, and where the bays divide a unit that wide."""
    y = width / 2
    window.cuboid("sill", (-0.08, -y, 0.0), (0.08, y, FRAME_M), "paint")
    window.cuboid("head", (-FRAME_M, -y, height - FRAME_M), (FRAME_M, y, height), "paint")
    window.cuboid("jamb_left", (-FRAME_M, -y, FRAME_M), (FRAME_M, -y + FRAME_M, height - FRAME_M), "paint")
    window.cuboid("jamb_right", (-FRAME_M, y - FRAME_M, FRAME_M), (FRAME_M, y, height - FRAME_M), "paint")
    inner = width - 2 * FRAME_M
    bays = max(1, ceil(inner / LEAF_M))
    edges = [-y + FRAME_M + inner * index / bays for index in range(bays + 1)]
    for index, edge in enumerate(edges[1:-1]):
        window.cuboid(f"mullion_{index}", (-FRAME_M, edge - MULLION_M / 2, FRAME_M), (FRAME_M, edge + MULLION_M / 2, height - FRAME_M), "paint")
    return edges


def pane(window, name, low, high, height):
    window.cuboid(name, (-0.005, low + MULLION_M / 2, FRAME_M + MULLION_M / 2), (0.005, high - MULLION_M / 2, height - FRAME_M - MULLION_M / 2), "glass")


def fixed_window(path, width, height):
    """Glazing with nothing that opens, as stands beside a balcony door."""
    window = Asset(path)
    edges = window_frame(window, width, height)
    for index, (low, high) in enumerate(zip(edges, edges[1:])):
        pane(window, f"pane_{index}", low, high, height)
    window.save()


def casement_window(path, width, height):
    """The same unit with its first leaf hinged at the jamb to turn inward, as a window here does."""
    window = Asset(path)
    edges = window_frame(window, width, height)
    for index, (low, high) in enumerate(zip(edges, edges[1:])):
        if index:
            pane(window, f"pane_{index}", low, high, height)
    leaf = edges[1] - edges[0] - MULLION_M / 2
    window.hinged("leaf", "window", (0.0, edges[0], 0.0), "Z", (-CASEMENT_DEG, 0.0))
    for name, low, high in (("stile_left", 0.0, STILE_M), ("stile_right", leaf - STILE_M, leaf)):
        window.cuboid(f"leaf/{name}", (-0.03, low, FRAME_M), (0.03, high, height - FRAME_M), "paint")
    for name, low, high in (("bottom_rail", FRAME_M, FRAME_M + STILE_M), ("top_rail", height - FRAME_M - STILE_M, height - FRAME_M)):
        window.cuboid(f"leaf/{name}", (-0.03, STILE_M, low), (0.03, leaf - STILE_M, high), "paint")
    window.cuboid("leaf/pane", (-0.006, STILE_M, FRAME_M + STILE_M), (0.006, leaf - STILE_M, height - FRAME_M - STILE_M), "glass")
    window.cylinder("leaf/handle_base", (0.035, leaf - 0.05, height / 2), 0.016, 0.05, "X", "steel")
    window.cuboid("leaf/handle", (0.045, leaf - 0.065, height / 2 - 0.12), (0.075, leaf - 0.035, height / 2), "steel")
    window.save()


def panel_radiator(path, width, height):
    """A panel radiator on its brackets, as stands under a window here."""
    radiator = Asset(path)
    y, lift = width / 2, RADIATOR_LIFT_M
    radiator.cuboid("panel", (0.0, -y, lift), (RADIATOR_DEEP_M, y, height), "paint")
    fins = max(2, int(width / 0.075))
    for index in range(fins):
        at = -y + 0.03 + index * (width - 0.06) / (fins - 1)
        radiator.cuboid(f"fin_{index}", (RADIATOR_DEEP_M, at - 0.007, lift + 0.025), (RADIATOR_DEEP_M + 0.004, at + 0.007, height - 0.025), "paint")
    for index, at in enumerate((-y + 0.06, y - 0.06)):
        radiator.cylinder(f"valve_{index}", (RADIATOR_DEEP_M / 2, at, lift / 2), 0.011, lift, "Z", "steel")
    radiator.save()


def range_hood(path, width):
    """A chimney hood over a cooker."""
    hood = Asset(path)
    y = width / 2
    hood.cuboid("canopy", (0.0, -y, 0.0), (HOOD_DEEP_M, y, 0.12), "steel")
    hood.cuboid("filter", (0.04, -y + 0.04, -0.012), (HOOD_DEEP_M - 0.04, y - 0.04, 0.0), "dark")
    hood.cuboid("chimney", (0.02, -0.15, 0.12), (0.28, 0.15, HOOD_RISE_M), "steel")
    hood.save()


def roller_blind(path, width, drop):
    blind = Asset(path)
    blind.cuboid("roller", (-0.04, -width / 2 - 0.02, drop), (0.04, width / 2 + 0.02, drop + 0.07), "plastic")
    blind.group("panel").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, drop))
    blind.cuboid("panel/fabric", (-0.005, -width / 2, -drop), (0.005, width / 2, 0.0), "blind")
    blind.save()


def curtain(path, width, drop):
    curtain = Asset(path)
    half = width / 2 + CURTAIN_OVERHANG_M
    curtain.cylinder("rod", (0.0, 0.0, drop), 0.012, 2 * half + 0.2, "Y", "steel")
    for index, y in enumerate((-half - 0.1, half + 0.1)):
        curtain.cylinder(f"finial_{index}", (0.0, y, drop), 0.022, 0.05, "Y", "steel")
    for side, sign in (("left", -1.0), ("right", 1.0)):
        curtain.group(side).AddTranslateOp().Set(Gf.Vec3d(0.0, sign * half, 0.0))
        curtain.mesh(f"{side}/fabric", *pleats(-sign, half, drop), curtain.material("curtain"), normals=pleat_normals(-sign, half))
    curtain.save()


def pleat_columns(half):
    return np.linspace(0.0, half + 0.03, round(half * 120) + 1)


def pleats(direction, half, drop):
    along = pleat_columns(half)
    across = PLEAT_DEPTH_M * np.sin(2 * np.pi * along / PLEAT_M)
    points = [(x, direction * y, z) for z in (CURTAIN_HEM_M, drop - 0.03) for x, y in zip(across, along)]
    count = len(along)
    faces = [[i, i + 1, count + i + 1, count + i] for i in range(count - 1)]
    return points, faces, [(points[index][1], points[index][2]) for face in faces for index in face]


def pleat_normals(direction, half):
    along = pleat_columns(half)
    slope = PLEAT_DEPTH_M * 2 * np.pi / PLEAT_M * np.cos(2 * np.pi * along / PLEAT_M)
    normals = [np.array((1.0, -direction * rise, 0.0)) / np.hypot(1.0, rise) for rise in slope]
    return normals + normals


def cloth(path, fabric, size, height, seed):
    item = Asset(path)
    rng = np.random.default_rng(seed)
    material = item.textured(fabric, f"../textures/{fabric}.png", 0.95)
    top, base = pile(size, height, rng)
    item.mesh("top", *top, material, normals=smooth_normals(top[0], top[1]))
    item.mesh("base", *base, material)
    item.grasp("precision", (0.0, 0.0, 0.6 * height))
    item.save()


def pile(size, height, rng, rings=10, segments=64):
    angles = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    wobble = 1 + sum(rng.uniform(0.03, 0.08) * np.sin(k * angles + rng.uniform(0, 2 * np.pi)) for k in (2, 3, 5))
    lumps = [(*rng.uniform(-0.5, 0.5, 2), rng.uniform(0.2, 0.45), rng.uniform(0.5, 1.0)) for _ in range(5)]
    folds = [(rng.uniform(0, np.pi), rng.uniform(20, 45), rng.uniform(0, 2 * np.pi)) for _ in range(4)]

    def surface(u, v):
        mound = max(1 - u * u - v * v, 0.0) ** 0.6
        bumps = sum(weight * np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2 * spread ** 2)) for cu, cv, spread, weight in lumps)
        ridges = np.mean([abs(np.sin(frequency * (u * np.cos(angle) + v * np.sin(angle)) + phase)) for angle, frequency, phase in folds])
        return height * mound * (0.55 + 0.25 * bumps + 0.2 * ridges) + 0.004

    points = [(0.0, 0.0, surface(0.0, 0.0))]
    for ring in range(1, rings + 1):
        r = ring / rings
        for angle, scale in zip(angles, wobble):
            u, v = r * scale * np.cos(angle), r * scale * np.sin(angle)
            points.append((size[0] / 2 * u, size[1] / 2 * v, surface(r * np.cos(angle), r * np.sin(angle))))
    faces = [[0, 1 + j, 1 + (j + 1) % segments] for j in range(segments)]
    for ring in range(rings - 1):
        inner, outer = 1 + ring * segments, 1 + (ring + 1) * segments
        faces += [[inner + j, outer + j, outer + (j + 1) % segments, inner + (j + 1) % segments] for j in range(segments)]
    top = (points, faces, [(x / CLOTH_TILE_M, y / CLOTH_TILE_M) for face in faces for x, y, _ in (points[index] for index in face)])
    edge = points[-segments:]
    rim = edge + [(x, y, 0.003) for x, y, _ in edge]
    rim_faces = [[j, segments + j, segments + (j + 1) % segments, (j + 1) % segments] for j in range(segments)]
    rim_faces.append(list(range(2 * segments - 1, segments - 1, -1)))
    base = (rim, rim_faces, [(x / CLOTH_TILE_M, z / CLOTH_TILE_M) for face in rim_faces for x, _, z in (rim[index] for index in face)])
    return top, base


def smooth_normals(points, faces):
    points = np.array(points)
    normals = np.zeros_like(points)
    for face in faces:
        a, b, c = points[face[0]], points[face[1]], points[face[2]]
        normals[face] += np.cross(b - a, c - a)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def laundry_basket():
    basket = Asset("objects/laundry_basket.usda")
    x, y, height = BASKET_M
    wall = BASKET_WALL_M / 2
    basket.cuboid("bottom", (-x, -y, 0.0), (x, y, BASKET_WALL_M), "basket")
    for index, side in enumerate((-y, y)):
        basket.cuboid(f"long_{index}_band", (-x, side - wall, 0.0), (x, side + wall, 0.08), "basket")
        basket.cuboid(f"long_{index}_rim", (-x, side - wall, 0.22), (x, side + wall, height), "basket")
        for bar, bx in enumerate(np.linspace(-x + 0.03, x - 0.03, 12)):
            basket.cuboid(f"long_{index}_bar_{bar}", (bx - 0.012, side - wall, 0.08), (bx + 0.012, side + wall, 0.22), "basket")
    for index, end in enumerate((-x, x)):
        basket.cuboid(f"short_{index}_wall", (end - wall, -y, 0.0), (end + wall, y, 0.19), "basket")
        basket.cuboid(f"short_{index}_rim", (end - wall, -y, 0.23), (end + wall, y, height), "basket")
        for piece, (low, high) in enumerate(((-y, -0.07), (0.07, y))):
            basket.cuboid(f"short_{index}_post_{piece}", (end - wall, low, 0.19), (end + wall, high, 0.23), "basket")
    basket.inside((-x + 0.02, -y + 0.02, BASKET_WALL_M), (x - 0.02, y - 0.02, BASKET_WALL_M + 0.001))
    basket.save()


def pill_box():
    box = Asset("objects/pill_box.usda")
    length, width, height = PILL_BOX_M
    front, back, lid = -width / 2 + PILL_TAB_M, width / 2 - PILL_HINGE_M, height - PILL_LID_M
    pitch = length / 7
    box.cuboid("tray", (-length / 2, front, 0.0), (length / 2, back, lid - 0.0005), "plastic")
    for day in range(7):
        x0, x1 = -length / 2 + day * pitch + PILL_GROOVE_M / 2, -length / 2 + (day + 1) * pitch - PILL_GROOVE_M / 2
        box.cuboid(f"lid_{day}", (x0, front, lid), (x1, back, height), "plastic")
        box.cuboid(f"tab_{day}", (x0 + pitch / 4, -width / 2, height - PILL_LID_M / 2), (x1 - pitch / 4, front, height), "plastic")
    box.cylinder("hinge", (0.0, back, lid), PILL_HINGE_M, length, "X", "plastic")
    box.grasp("precision", (0.0, 0.0, height))
    box.save()


def small_device(path, size, body, face):
    device = Asset(path)
    depth, width, height = size
    device.cuboid("body", (-depth / 2, -width / 2, 0.0), (depth / 2, width / 2, height), body)
    device.cuboid("face", (depth / 2, -width / 4, height * 0.4), (depth / 2 + 0.002, width / 4, height * 0.8), face)
    device.save()


def switch_plate(path, protrusion):
    switch = Asset(path)
    depth, width, height = PLATE_M
    back = -(depth + protrusion) / 2
    switch.cuboid("plate", (back, -width / 2, -height / 2), (back + depth, width / 2, height / 2), "plastic")
    return switch, back + depth


def light_switch():
    depth, width, height = PADDLE_M
    tilt = np.radians(ROCKER_DEG)
    switch, front = switch_plate("devices/light_switch.usda", depth * np.cos(tilt) + height / 2 * np.sin(tilt))
    for name, sign in (("on", -1.0), ("off", 1.0)):
        rocker = switch.group(name)
        rocker.AddTranslateOp().Set(Gf.Vec3d(front, 0.0, 0.0))
        rocker.AddRotateYOp().Set(sign * ROCKER_DEG)
        switch.cuboid(f"{name}/rocker", (0.0, -width / 2, -height / 2), (depth, width / 2, height / 2), "plastic")
    switch.save()


def smart_light_switch():
    depth, width, height = PADDLE_M
    switch, front = switch_plate("devices/smart_light_switch.usda", depth)
    switch.cuboid("paddle", (front, -width / 2, -height / 2), (front + depth, width / 2, height / 2), "plastic")
    led_depth, led_width, led_height = LED_M
    side = width / 2 + 0.006
    for name, finish in (("on", "led"), ("off", "lit_led")):
        switch.group(name)
        switch.cuboid(f"{name}/led", (front, side, -led_height / 2), (front + led_depth, side + led_width, led_height / 2), finish)
    switch.save()


def powered(fixture, at, glow_radius, bulb_radius):
    x, y, z = at
    fixture.group("powered")
    fixture.cylinder("powered/glow", (x, y, z - 0.001), glow_radius, 0.002, "Z", "glow")
    bulb = UsdLux.DiskLight.Define(fixture.stage, fixture.root.AppendPath("powered/bulb"))
    bulb.CreateRadiusAttr(bulb_radius)
    bulb.CreateNormalizeAttr(True)
    bulb.CreateIntensityAttr(BULB_INTENSITY)
    bulb.AddTranslateOp().Set(Gf.Vec3d(x, y, z - 0.003))


def ceiling_light():
    fixture = Asset("fixtures/ceiling_light.usda")
    fixture.cylinder("canopy", (0.0, 0.0, -0.01), 0.16, 0.02, "Z", "plastic")
    fixture.cylinder("shade", (0.0, 0.0, -0.045), 0.15, 0.05, "Z", "diffuser")
    powered(fixture, (0.0, 0.0, -0.07), 0.14, 0.1)
    fixture.save()


def wall_light():
    fixture = Asset("fixtures/wall_light.usda")
    fixture.cuboid("backplate", (0.0, -0.05, -0.09), (0.02, 0.05, 0.09), "dark")
    fixture.cuboid("arm", (0.02, -0.012, 0.03), (0.12, 0.012, 0.05), "dark")
    fixture.cylinder("canopy", (0.17, 0.0, 0.04), 0.1, 0.02, "Z", "dark")
    fixture.cylinder("shade", (0.17, 0.0, 0.005), 0.09, 0.05, "Z", "diffuser")
    powered(fixture, (0.17, 0.0, -0.02), 0.08, 0.07)
    fixture.save()


def bed(path, half, frame="walnut", headboard="fabric", duvet="duvet"):
    bed = Asset(path)
    bed.cuboid("base", (-1.02, -half, 0.12), (1.05, half, 0.35), frame)
    for index, (x, y) in enumerate(((-1.0, -half + 0.02), (-1.0, half - 0.08), (1.0, -half + 0.02), (1.0, half - 0.08))):
        bed.cuboid(f"leg_{index}", (x, y, 0.0), (x + 0.06, y + 0.06, 0.12), frame)
    bed.cuboid("headboard", (-1.1, -half - 0.02, 0.12), (-1.02, half + 0.02, 1.25), headboard)
    bed.cuboid("mattress", (-1.0, -half + 0.04, 0.35), (1.03, half - 0.04, 0.6), "linen")
    bed.cuboid("duvet", (-0.45, -half, 0.6), (1.06, half, 0.65), duvet)
    bed.cuboid("duvet_left", (-0.45, -half - 0.02, 0.3), (1.06, -half, 0.65), duvet)
    bed.cuboid("duvet_right", (-0.45, half, 0.3), (1.06, half + 0.02, 0.65), duvet)
    bed.cuboid("duvet_foot", (1.06, -half - 0.02, 0.3), (1.08, half + 0.02, 0.65), duvet)
    for index, y in enumerate((-0.38, 0.38) if half > 0.6 else (0.0,)):
        bed.plump(f"pillow_{index}", (-0.98, y - 0.33, 0.6), (-0.62, y + 0.33, 0.74), "linen")
    bed.save()


def dresser():
    dresser = Asset("furniture/dresser.usda")
    dresser.cuboid("plinth", (-0.22, -0.72, 0.0), (0.22, 0.72, 0.08), "walnut")
    dresser.cuboid("body", (-0.24, -0.75, 0.08), (0.24, 0.75, 0.86), "oak")
    for row, z in enumerate((0.12, 0.37, 0.62)):
        for column, y in enumerate((-0.73, 0.02)):
            dresser.cuboid(f"drawer_{row}_{column}", (0.24, y, z), (0.26, y + 0.71, z + 0.22), "oak")
            dresser.cylinder(f"knob_{row}_{column}", (0.275, y + 0.355, z + 0.11), 0.015, 0.03, "X", "brass")
    dresser.save()


def vanity(path, width):
    vanity = Asset(path)
    y = width / 2
    basin = 0.24 if width > 0.9 else y - 0.08
    vanity.cuboid("cabinet", (-0.28, -y + 0.02, 0.1), (0.26, y - 0.02, 0.84), "paint")
    vanity.cuboid("toe_kick", (-0.28, -y + 0.04, 0.0), (0.22, y - 0.04, 0.1), "dark")
    vanity.cuboid("top", (-0.3, -y, 0.84), (0.28, y, 0.87), "stone")
    bowl, rim = (-0.1, 0.18), 0.025
    for name, (low, high) in (("rim_front", (bowl[1], 0.28)), ("rim_back", (-0.3, bowl[0]))):
        vanity.cuboid(f"basin_{name}", (low, -basin, 0.87), (high, basin, 0.895), "porcelain")
    for name, side in (("left", -1), ("right", 1)):
        vanity.cuboid(f"basin_rim_{name}", (bowl[0], side * basin, 0.87), (bowl[1], side * (basin - rim), 0.895), "porcelain")
    vanity.cuboid("basin_floor", (bowl[0], -basin + rim, 0.74), (bowl[1], basin - rim, 0.755), "porcelain")
    for name, low, high in (("front", bowl[1] - 0.012, bowl[1]), ("back", bowl[0], bowl[0] + 0.012)):
        vanity.cuboid(f"basin_wall_{name}", (low, -basin + rim, 0.74), (high, basin - rim, 0.895), "porcelain")
    for name, side in (("left", -1), ("right", 1)):
        vanity.cuboid(f"basin_side_{name}", (bowl[0], side * (basin - rim) - side * 0.012, 0.74), (bowl[1], side * (basin - rim), 0.895), "porcelain")
    vanity.cylinder("drain", (0.04, 0.0, 0.748), 0.018, 0.006, "Z", "steel")
    vanity.cylinder("faucet_post", (-0.22, 0.0, 0.965), 0.018, 0.19, "Z", "steel")
    vanity.cuboid("faucet_spout", (-0.24, -0.016, 1.03), (-0.06, 0.016, 1.06), "steel")
    vanity.cuboid("faucet_lever", (-0.28, -0.012, 1.06), (-0.16, 0.012, 1.075), "steel")
    inner = y - 0.04
    edges = (-inner, -0.02, 0.02, inner) if width > 0.9 else (-inner, inner)
    for index, (low, high) in enumerate(zip(edges[::2], edges[1::2])):
        pull = high - 0.06 if index or width <= 0.9 else low + 0.06
        vanity.cuboid(f"door_{index}", (0.26, low, 0.14), (0.275, high, 0.8), "paint")
        vanity.cuboid(f"pull_{index}", (0.275, pull - 0.01, 0.5), (0.29, pull + 0.01, 0.66), "steel")
    vanity.cuboid("mirror", (-0.3, -y + 0.12, 1.05), (-0.28, y - 0.12, 1.9), "mirror")
    vanity.save()


def shower(path, width, depth):
    shower = Asset(path)
    x, y = depth / 2, width / 2
    shower.cuboid("tray", (-x, -y, 0.0), (x, y, 0.05), "porcelain")
    shower.cuboid("glass", (x - 0.01, -y, 0.05), (x, y - 0.45, 2.0), "glass")
    shower.cuboid("glass_frame", (x - 0.01, y - 0.45, 0.05), (x + 0.01, y - 0.43, 2.0), "steel")
    shower.cuboid("riser", (-x, -0.02, 0.9), (-x + 0.03, 0.02, 2.05), "steel")
    shower.cylinder("head", (-x + 0.15, 0.0, 2.02), 0.11, 0.02, "Z", "steel")
    shower.cuboid("head_arm", (-x + 0.01, -0.015, 2.03), (-x + 0.15, 0.015, 2.05), "steel")
    shower.cylinder("valve", (-x + 0.02, 0.0, 1.1), 0.05, 0.03, "X", "steel")
    shower.save()


def bathtub(path, length, width):
    tub = Asset(path)
    x, y, height, wall = width / 2, length / 2, 0.55, 0.07
    tub.cuboid("floor", (-x, -y, 0.0), (x, y, 0.12), "porcelain")
    tub.cuboid("back", (-x, -y, 0.12), (-x + wall, y, height), "porcelain")
    tub.cuboid("front", (x - wall, -y, 0.12), (x, y, height), "porcelain")
    tub.cuboid("head", (-x + wall, -y, 0.12), (x - wall, -y + wall, height), "porcelain")
    tub.cuboid("foot", (-x + wall, y - wall, 0.12), (x - wall, y, height), "porcelain")
    tub.cylinder("drain", (0.0, y - 0.22, 0.125), 0.022, 0.008, "Z", "steel")
    tub.cuboid("rim", (-x, -y, height - 0.03), (x, y, height), "porcelain")
    tub.cuboid("spout", (0.0, y - wall - 0.14, height - 0.09), (0.05, y - wall, height - 0.05), "steel")
    tub.cylinder("tap", (0.02, y - wall - 0.04, height + 0.02), 0.016, 0.06, "Z", "steel")
    tub.cylinder("shower_riser", (-x + wall / 2, y - wall - 0.02, height + 0.55), 0.014, 1.1, "Z", "steel")
    tub.cylinder("shower_head", (-x + wall / 2 + 0.06, y - wall - 0.02, height + 1.08), 0.05, 0.02, "Z", "steel")
    tub.save()


def wardrobe(path, width):
    closet = Asset(path)
    y, doors = width / 2, max(1, round(width / 0.5))
    closet.carcass("body", (-0.3, -y, 0.0), (0.28, y, WARDROBE_M), "paint")
    edges = np.linspace(-y + 0.01, y - 0.01, doors + 1)
    for index, (low, high) in enumerate(zip(edges, edges[1:])):
        near = index % 2 == 0
        closet.hinged(f"door_{index}", "door", (0.28, low if near else high, 0.0), "Z", (-110.0, 0.0) if near else (0.0, 110.0))
        span = (0.003, high - low - 0.003) if near else (low - high + 0.003, -0.003)
        pull = span[1] - 0.05 if near else span[0] + 0.05
        closet.cuboid(f"door_{index}/leaf", (0.0, span[0], 0.0), (0.02, span[1], WARDROBE_M), "paint")
        closet.cuboid(f"door_{index}/pull", (0.02, pull - 0.008, 0.95), (0.035, pull + 0.008, 1.15), "steel")
    closet.inside((-0.26, -y + 0.04, 0.06), (0.24, y - 0.04, 0.061))
    closet.save()


def laundry_machine(path, drum_lamp=False):
    machine = Asset(path)
    front, (y, z) = 0.33, DRUM_CENTRE
    machine.cuboid("base", (-0.33, -0.3, 0.0), (0.33, 0.3, 0.02), "plastic")
    machine.cuboid("top", (-0.33, -0.3, 0.93), (0.33, 0.3, 0.95), "plastic")
    machine.cuboid("back", (-0.33, -0.3, 0.02), (-0.31, 0.3, 0.93), "plastic")
    for index, side in enumerate((-0.3, 0.28)):
        machine.cuboid(f"side_{index}", (-0.31, side, 0.02), (front, side + 0.02, 0.93), "plastic")
    machine.cuboid("panel", (0.31, -0.28, 0.8), (0.34, 0.28, 0.93), "stone")
    machine.cylinder("knob", (0.35, 0.16, 0.865), 0.03, 0.02, "X", "steel")
    machine.mesh("front", *porthole(front, (-0.28, 0.02), (0.28, 0.8), DRUM_CENTRE, DRUM_MOUTH_M), machine.material("plastic"))
    machine.mesh("gasket", *tube((front, DRUM_MOUTH_M), (DRUM_FRONT_M, DRUM_RADIUS_M), DRUM_CENTRE), machine.material("dark"))
    machine.mesh("drum", *tube((DRUM_FRONT_M, DRUM_RADIUS_M), (DRUM_BACK_M, DRUM_RADIUS_M), DRUM_CENTRE), machine.material("steel"))
    machine.cylinder("drum_back", (DRUM_BACK_M, y, z), DRUM_RADIUS_M, 0.01, "X", "steel")
    hinge_y = -DOOR_RADIUS_M - 0.025
    machine.hinged("door", "door", (front, hinge_y, z), "Z", (-170.0, 0.0))
    ring = (-hinge_y, 0.0)
    for name, (x0, r0), (x1, r1) in (("rim_back", (0.0, DOOR_WINDOW_M), (0.0, DOOR_RADIUS_M)), ("rim_front", (0.03, DOOR_WINDOW_M), (0.03, DOOR_RADIUS_M)),
                                     ("rim_outer", (0.0, DOOR_RADIUS_M), (0.03, DOOR_RADIUS_M)), ("rim_inner", (0.0, DOOR_WINDOW_M), (0.03, DOOR_WINDOW_M))):
        machine.mesh(f"door/{name}", *tube((x0, r0), (x1, r1), ring), machine.material("steel"))
    machine.cylinder("door/window", (0.02, -hinge_y, 0.0), DOOR_WINDOW_M, 0.01, "X", "glass")
    machine.cuboid("door/hinge_block", (-0.005, -0.015, -0.06), (0.03, 0.03, 0.06), "steel")
    machine.cuboid("door/handle", (0.03, -2 * hinge_y - 0.06, -0.05), (0.05, -2 * hinge_y - 0.03, 0.05), "dark")
    lies = sqrt(2 * DRUM_RADIUS_M * LAUNDRY_REST_M - LAUNDRY_REST_M ** 2)
    rests = z - DRUM_RADIUS_M + LAUNDRY_REST_M
    machine.inside((-0.22, -lies, rests), (0.24, lies, rests + 0.001))
    if drum_lamp:
        machine.lamp((DRUM_FRONT_M - 0.06, y, z + DRUM_RADIUS_M - 0.05), DRUM_LAMP)
    machine.save()


def laundry_pedestal():
    pedestal = Asset("fixtures/laundry_pedestal.usda")
    pedestal.cuboid("body", (-0.33, -0.3, 0.0), (0.31, 0.3, PEDESTAL_M), "plastic")
    pedestal.slid("drawer", "drawer", (0.31, 0.0, 0.03), "X", (0.0, 0.42))
    pedestal.cuboid("drawer/front", (0.0, -0.28, 0.0), (0.02, 0.28, PEDESTAL_M - 0.05), "plastic")
    pedestal.cuboid("drawer/pull", (0.02, -0.12, PEDESTAL_M - 0.12), (0.035, 0.12, PEDESTAL_M - 0.1), "steel")
    pedestal.inside((-0.61, -0.26, 0.03), (-0.03, 0.26, 0.031), "drawer")
    pedestal.save()


def porthole(x, low, high, centre, radius):
    centre = np.array(centre)
    corners = [np.arctan2(corner_z - centre[1], corner_y - centre[0]) for corner_y in (low[0], high[0]) for corner_z in (low[1], high[1])]
    angles = sorted({*np.linspace(-np.pi, np.pi, SEGMENTS, endpoint=False), *corners})
    points = []
    for angle in angles:
        direction = np.array([np.cos(angle), np.sin(angle)])
        reach = min((edge[axis] - centre[axis]) / direction[axis] for axis in (0, 1) for edge in (low, high)
                    if direction[axis] and (edge[axis] - centre[axis]) / direction[axis] > 0)
        for point in (centre + radius * direction, centre + reach * direction):
            points.append((x, *point))
    count = len(angles)
    faces = [[2 * i, 2 * ((i + 1) % count), 2 * ((i + 1) % count) + 1, 2 * i + 1] for i in range(count)]
    return points, faces, [(points[index][1], points[index][2]) for face in faces for index in face]


def tube(start, end, centre):
    (x0, r0), (x1, r1) = start, end
    angles = np.linspace(0.0, 2 * np.pi, SEGMENTS, endpoint=False)
    points = [(x, centre[0] + r * np.cos(angle), centre[1] + r * np.sin(angle)) for x, r in ((x0, r0), (x1, r1)) for angle in angles]
    faces = [[i, (i + 1) % SEGMENTS, SEGMENTS + (i + 1) % SEGMENTS, SEGMENTS + i] for i in range(SEGMENTS)]
    return points, faces, [(index % SEGMENTS / SEGMENTS, index // SEGMENTS) for face in faces for index in face]


def dishwasher(path, height):
    dishwasher = Asset(path)
    dishwasher.carcass("body", (-0.3, -0.3, 0.1), (0.28, 0.3, height - 0.036), "dark")
    dishwasher.cuboid("toe_kick", (-0.3, -0.29, 0.0), (0.24, 0.29, 0.1), "dark")
    dishwasher.cuboid("top", (-0.3, -0.3, height - 0.036), (0.3, 0.3, height), "cabinet")
    dishwasher.hinged("door", "door", (0.28, 0.0, 0.1), "Y", (0.0, 90.0))
    leaf = height - 0.136
    dishwasher.cuboid("door/leaf", (0.0, -0.3, 0.0), (0.02, 0.3, leaf), "steel")
    dishwasher.cuboid("door/handle", (0.04, -0.24, leaf - 0.1), (0.06, 0.24, leaf - 0.08), "steel")
    for index, y in enumerate((-0.24, 0.24)):
        dishwasher.cuboid(f"door/handle_post_{index}", (0.02, y - 0.01, leaf - 0.1), (0.04, y + 0.01, leaf - 0.08), "steel")
    dishwasher.inside((-0.26, -0.26, 0.26), (0.24, 0.26, 0.261))
    dishwasher.save()


def base_cabinet(path, width):
    cabinet = Asset(path)
    y = width / 2
    cabinet.cuboid("plinth", (-0.3, -y, 0.0), (0.24, y, COUNTER_PLINTH_M), "dark")
    cabinet.carcass("carcass", (-0.3, -y, COUNTER_PLINTH_M), (0.28, y, COUNTER_M - 0.04), "cabinet")
    cabinet.cuboid("top", (-0.3, -y, COUNTER_M - 0.04), (0.32, y, COUNTER_M), "stone")
    leaves = [(-y, 0.0, "left"), (0.0, y, "right")] if width > 0.6 else [(-y, y, "left")]
    for low, high, side in leaves:
        hinge, limits = (low, (-110.0, 0.0)) if side == "left" else (high, (0.0, 110.0))
        cabinet.hinged(f"door_{side}", "door", (0.28, hinge, COUNTER_PLINTH_M), "Z", limits)
        span = (0.003, high - low - 0.003) if side == "left" else (low - high + 0.003, -0.003)
        pull = span[1] - 0.04 if side == "left" else span[0] + 0.04
        cabinet.cuboid(f"door_{side}/leaf", (0.0, span[0], 0.0), (0.02, span[1], COUNTER_M - 0.04 - COUNTER_PLINTH_M), "cabinet")
        cabinet.cuboid(f"door_{side}/pull", (0.02, pull - 0.006, 0.46), (0.035, pull + 0.006, 0.63), "steel")
    cabinet.inside((-0.26, -y + 0.03, COUNTER_PLINTH_M + 0.02), (0.24, y - 0.03, COUNTER_PLINTH_M + 0.021))
    cabinet.save()


def cooker():
    cooker = Asset("fixtures/cooker.usda")
    near, far, sill, lintel = -0.27, 0.27, 0.12, 0.68
    cooker.cuboid("body/back", (-0.3, -0.3, 0.0), (-0.28, 0.3, COUNTER_M - 0.02), "steel")
    cooker.cuboid("body/left", (-0.3, -0.3, 0.0), (0.28, near, COUNTER_M - 0.02), "steel")
    cooker.cuboid("body/right", (-0.3, far, 0.0), (0.28, 0.3, COUNTER_M - 0.02), "steel")
    cooker.cuboid("body/below", (-0.3, near, 0.0), (0.28, far, sill), "steel")
    cooker.cuboid("body/above", (-0.3, near, lintel), (0.28, far, COUNTER_M - 0.02), "steel")
    cooker.cuboid("top", (-0.3, -0.3, COUNTER_M - 0.02), (0.3, 0.3, COUNTER_M), "dark")
    for index, (x, y, radius) in enumerate(((0.12, -0.15, 0.09), (0.12, 0.15, 0.07), (-0.14, -0.15, 0.07), (-0.14, 0.15, 0.09))):
        cooker.cylinder(f"burner_{index}", (x, y, COUNTER_M + 0.001), radius, 0.002, "Z", "stone")
    cooker.carcass("oven", (-0.28, near, sill), (0.28, far, lintel), "dark")
    cooker.hinged("oven_door", "door", (0.28, 0.0, 0.12), "Y", (0.0, 90.0))
    cooker.cuboid("oven_door/leaf", (0.0, -0.27, 0.0), (0.02, 0.27, 0.56), "dark")
    cooker.cuboid("oven_door/handle", (0.03, -0.22, 0.5), (0.05, 0.22, 0.52), "steel")
    cooker.inside((-0.26, -0.26, 0.22), (0.24, 0.26, 0.221))
    for index, y in enumerate(np.linspace(-0.22, 0.22, 5)):
        cooker.cylinder(f"knob_{index}", (0.29, y, 0.79), 0.018, 0.02, "X", "dark")
    cooker.save()


def corner_counter():
    counter = Asset("fixtures/corner_counter.usda")
    counter.cuboid("body", (-0.334, -0.334, 0.0), (0.334, 0.334, 0.786), "cabinet")
    counter.save()


def fridge(path, width):
    fridge = Asset(path)
    y = width / 2
    fridge.cuboid("base", (-0.38, -y, 0.0), (0.32, y, 0.72), "steel")
    fridge.carcass("body", (-0.38, -y, 0.72), (0.32, y, 1.78), "steel")
    fridge.cuboid("seams", (0.32, -y + 0.005, 0.02), (0.33, y - 0.005, 0.71), "dark")
    fridge.cuboid("freezer", (0.33, -y, 0.0), (0.36, y, 0.71), "steel")
    fridge.cuboid("freezer_handle", (0.38, -y + 0.155, 0.6), (0.4, y - 0.155, 0.62), "steel")
    if width > 0.8:
        fridge.hinged("door_left", "door", (0.33, -y, 0.72), "Z", (-110.0, 0.0))
        fridge.cuboid("door_left/leaf", (0.0, 0.0, 0.0), (0.03, y - 0.004, 1.06), "steel")
        fridge.cuboid("door_left/handle", (0.05, y - 0.06, 0.18), (0.07, y - 0.04, 0.88), "steel")
        fridge.hinged("door_right", "door", (0.33, y, 0.72), "Z", (0.0, 110.0))
        fridge.cuboid("door_right/leaf", (0.0, -y + 0.004, 0.0), (0.03, 0.0, 1.06), "steel")
        fridge.cuboid("door_right/handle", (0.05, -y + 0.04, 0.18), (0.07, -y + 0.06, 0.88), "steel")
    else:
        fridge.hinged("door", "door", (0.33, -y, 0.72), "Z", (-110.0, 0.0))
        fridge.cuboid("door/leaf", (0.0, 0.0, 0.0), (0.03, width, 1.06), "steel")
        fridge.cuboid("door/handle", (0.05, width - 0.06, 0.18), (0.07, width - 0.04, 0.88), "steel")
    fridge.inside((-0.34, -y + 0.04, 1.02), (0.28, y - 0.04, 1.021))
    fridge.save()


def water_heater():
    heater = Asset("fixtures/water_heater.usda")
    heater.cylinder("tank", (0.0, 0.0, 0.75), 0.28, 1.5, "Z", "paint")
    heater.cylinder("cap", (0.0, 0.0, 1.52), 0.24, 0.04, "Z", "stone")
    for index, y in enumerate((-0.1, 0.1)):
        heater.cylinder(f"pipe_{index}", (0.0, y, 1.75), 0.015, 0.4, "Z", "brass")
    heater.cuboid("control", (0.26, -0.06, 0.2), (0.3, 0.06, 0.34), "dark")
    heater.save()


def kitchen_sink():
    sink = Asset("fixtures/kitchen_sink.usda")
    sink.cuboid("rim", (-0.24, -0.4, 0.0), (0.26, 0.4, 0.01), "steel")
    sink.cuboid("basin", (-0.18, -0.34, 0.01), (0.22, 0.34, 0.012), "dark")
    sink.cuboid("faucet_post", (-0.24, -0.025, 0.0), (-0.19, 0.025, 0.34), "steel")
    sink.cuboid("faucet_spout", (-0.24, -0.02, 0.3), (0.02, 0.02, 0.34), "steel")
    sink.save()


def noise(size, cells, octaves, rng):
    y, x = np.mgrid[0:size, 0:size] / size
    total = np.zeros((size, size))
    for octave in range(octaves):
        count = cells * 2 ** octave
        grid = rng.random((count + 1, count + 1))
        gx, gy = x * count, y * count
        ix, iy = gx.astype(int), gy.astype(int)
        fx, fy = gx - ix, gy - iy
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        top = grid[iy, ix] * (1 - fx) + grid[iy, ix + 1] * fx
        bottom = grid[iy + 1, ix] * (1 - fx) + grid[iy + 1, ix + 1] * fx
        total += (top * (1 - fy) + bottom * fy) / 2 ** octave
    return total / total.max(), x, y


def texture(name, rgba):
    target = ASSETS / "textures" / f"{name}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA").save(target)


def flame():
    for variant in range(4):
        rng = np.random.default_rng(210 + variant)
        field, x, y = noise(512, 6, 5, rng)
        body = np.zeros_like(field)
        for centre, reach, spread in ((0.5, 0.96, 0.22), (0.33, 0.63, 0.12), (0.68, 0.74, 0.13)):
            height = np.clip(y / reach, 0, 1)
            bend = 0.065 * np.sin(9 * height + rng.uniform(0, 6)) * height
            width = spread * (1 - height) ** 0.85
            edge = 1 - np.abs(x - centre - bend) / np.maximum(width, 0.001)
            tongue = np.clip(edge + 0.7 * (field - 0.5), 0, 1) * (y < reach)
            body = np.maximum(body, tongue)
        alpha = np.clip(body * 2.4, 0, 1) * np.clip(y * 35, 0, 1)
        heat = np.clip(body * (1.3 - 0.9 * y), 0, 1)
        rgb = [np.ones_like(heat), 0.12 + 0.85 * heat ** 0.6, 0.015 + 0.7 * heat ** 3]
        rgb = [channel * np.clip(alpha * 8, 0, 1) for channel in rgb]
        texture("flame" if variant == 0 else f"flame_{variant}", np.flipud(np.dstack(rgb + [alpha])))


def smoke():
    for variant in range(4):
        rng = np.random.default_rng(410 + variant)
        field, x, y = noise(512, 5, 6, rng)
        envelope = np.zeros_like(field)
        for _ in range(9):
            cx, cy = rng.uniform(0.28, 0.72, 2)
            radius = rng.uniform(0.12, 0.23)
            envelope += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius ** 2))
        border = np.clip(1 - ((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.24, 0, 1)
        alpha = np.clip(envelope / envelope.max() * (0.3 + field) * border ** 1.2, 0, 1)
        shade = np.clip(0.6 + 0.4 * field + 0.12 * y, 0, 1)
        texture(f"smoke_{variant}", np.dstack([shade, shade, shade, alpha]))


def kraft():
    rng = np.random.default_rng(530)
    mottle, _, _ = noise(512, 6, 4, rng)
    grain, _, _ = noise(512, 96, 2, rng)
    fibres = np.clip(rng.normal(0.0, 1.0, (512, 512)), -2, 2) / 2
    shade = 0.88 + 0.08 * mottle + 0.05 * grain + 0.02 * fibres
    texture("kraft", np.dstack([0.69 * shade, 0.52 * shade, 0.34 * shade, np.ones_like(shade)]))


def fabrics():
    rng = np.random.default_rng(640)
    size = 512
    y, x = np.mgrid[0:size, 0:size] / size
    fine, _, _ = noise(size, 96, 2, rng)
    mottle, _, _ = noise(size, 4, 3, rng)
    loops = 0.8 + 0.2 * fine + 0.05 * mottle
    texture("terry", np.dstack([0.93 * loops, 0.92 * loops, 0.88 * loops, np.ones_like(loops)]))
    twill = 0.82 + 0.1 * np.sin(2 * np.pi * 160 * (x + y)) + 0.08 * fine + 0.06 * mottle
    texture("denim", np.dstack([0.16 * twill, 0.25 * twill, 0.42 * twill, np.ones_like(twill)]))
    ribs = 0.86 + 0.08 * np.sin(2 * np.pi * 220 * x) + 0.06 * fine + 0.04 * mottle
    texture("jersey", np.dstack([0.72 * ribs, 0.13 * ribs, 0.14 * ribs, np.ones_like(ribs)]))


def grocery_bag():
    bag = Asset("objects/grocery_bag.usda")
    paper = bag.textured("kraft", "../textures/kraft.png", 0.85)
    width, depth, height = BAG_M
    x, y = width / 2, depth / 2
    outline = [(-x, -y), (x, -y), (x - GUSSET_M, 0.0), (x, y), (-x, y), (-x + GUSSET_M, 0.0)]
    rim = [(px + np.sign(px) * RIM_OUT_M, py + np.sign(py) * RIM_OUT_M) for px, py in outline]
    points, faces, uvs = [], [], []

    def wall(ring, low, high):
        along = 0.0
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
            start = len(points)
            points.extend([(ax, ay, low), (bx, by, low), (bx, by, high), (ax, ay, high)])
            span = np.hypot(bx - ax, by - ay)
            faces.append([start, start + 1, start + 2, start + 3])
            uvs.extend([(along / TILE_M, low / TILE_M), ((along + span) / TILE_M, low / TILE_M),
                        ((along + span) / TILE_M, high / TILE_M), (along / TILE_M, high / TILE_M)])
            along += span

    wall(outline, 0.0, height)
    wall(rim, height - RIM_M, height)
    start = len(points)
    points.extend((px, py, 0.002) for px, py in outline)
    faces.append(list(range(start, start + len(outline))))
    uvs.extend((px / TILE_M, py / TILE_M) for px, py in outline)
    bag.mesh("body", points, faces, uvs, paper)
    for index, side in enumerate((-1.0, 1.0)):
        bag.mesh(f"handle_{index}", *handle(side, y, height), paper, normals=handle(side, y, height, normals=True))
    bag.save()


def handle(side, y, height, normals=False):
    along, around = np.linspace(0.0, np.pi, 33), np.linspace(0.0, 2 * np.pi, 9)[:-1]
    centre = np.stack([-HANDLE_SPAN_M * np.cos(along), side * (y - 0.003 - (y - HANDLE_GAP_M) * np.sin(along)),
                       height - 0.02 + (HANDLE_RISE_M + 0.02) * np.sin(along)], axis=1)
    tangent = np.gradient(centre, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.cross(tangent, (0.0, 1.0, 0.0))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    binormal = np.cross(tangent, normal)
    directions = [np.cos(turn) * normal[step] + np.sin(turn) * binormal[step] for step in range(len(along)) for turn in around]
    if normals:
        return directions
    twist = 1 + 0.18 * np.cos(3 * around[None, :] + 40 * along[:, None])
    points = [centre[step] + CORD_M * twist[step, spot] * directions[step * len(around) + spot]
              for step in range(len(along)) for spot in range(len(around))]
    faces, uvs = [], []
    count = len(around)
    for step in range(len(along) - 1):
        for spot in range(count):
            following = (spot + 1) % count
            faces.append([step * count + spot, step * count + following, (step + 1) * count + following, (step + 1) * count + spot])
            uvs.extend([(spot / count, step / 32), ((spot + 1) / count, step / 32), ((spot + 1) / count, (step + 1) / 32), (spot / count, (step + 1) / 32)])
    return points, faces, uvs


def main():
    hinged_door("doors/hinged_door.usda", 1.0)
    garage_door()
    casement_window("windows/casement_window.usda", 1.2, 1.4)
    fixed_window("windows/fixed_window.usda", 1.2, 1.4)
    panel_radiator("fixtures/panel_radiator.usda", 1.0, 0.6)
    range_hood("fixtures/range_hood.usda", 0.6)
    roller_blind("devices/roller_blind.usda", 1.2, 1.25)
    small_device("devices/smart_lock.usda", (0.04, 0.07, 0.14), "dark", "steel")
    small_device("devices/contact_sensor.usda", (0.015, 0.03, 0.08), "plastic", "plastic")
    small_device("devices/leak_sensor.usda", (0.05, 0.05, 0.015), "plastic", "plastic")
    small_device("devices/doorbell.usda", (0.025, 0.045, 0.12), "dark", "plastic")
    small_device("devices/thermostat.usda", (0.03, 0.1, 0.1), "plastic", "dark")
    small_device("devices/smart_plug.usda", (0.035, 0.06, 0.09), "plastic", "dark")
    light_switch()
    smart_light_switch()
    ceiling_light()
    wall_light()
    bed("furniture/queen_bed.usda", 0.8)
    bed("furniture/single_bed.usda", 0.48)
    bed("furniture/oak_queen_bed.usda", 0.8, "oak", "linen", "sage")
    bed("furniture/white_queen_bed.usda", 0.8, "paint", "fabric", "clay")
    bed("furniture/oak_single_bed.usda", 0.48, "oak", "linen", "clay")
    bed("furniture/white_single_bed.usda", 0.48, "paint", "fabric", "sage")
    dresser()
    vanity("fixtures/bathroom_vanity.usda", 1.24)
    shower("fixtures/walk_in_shower.usda", 1.5, 0.9)
    laundry_machine("fixtures/washer.usda")
    laundry_machine("fixtures/dryer.usda", drum_lamp=True)
    laundry_pedestal()
    fabrics()
    cloth("objects/towel.usda", "terry", (0.34, 0.26), 0.09, 11)
    cloth("objects/shirt.usda", "jersey", (0.3, 0.24), 0.07, 12)
    cloth("objects/jeans.usda", "denim", (0.34, 0.24), 0.08, 13)
    laundry_basket()
    pill_box()
    water_heater()
    kitchen_sink()
    dishwasher("fixtures/dishwasher.usda", 0.786)
    dishwasher("fixtures/counter_dishwasher.usda", COUNTER_M)
    corner_counter()
    fridge("fixtures/fridge.usda", 0.91)
    cooker()
    flame()
    smoke()
    kraft()
    grocery_bag()


if __name__ == "__main__":
    main()
