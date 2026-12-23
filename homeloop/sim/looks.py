from math import cos, pi, sin
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade

PARTICLE_MDL = Path(__file__).resolve().parents[2] / "assets" / "shaders" / "particle.mdl"


def surface(stage, path, color, roughness):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def bind(gprim, material):
    UsdShade.MaterialBindingAPI.Apply(gprim.GetPrim()).Bind(material)


def liquid(stage, path, tint, ior, roughness):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/shader")
    shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(ior)
    shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return material


class Sprite:
    def __init__(self, stage, path, texture, color, opacity, glow=0.0, segments=1, crossed=False):
        root = UsdGeom.Xform.Define(stage, path)
        self.translate = root.AddTranslateOp()
        self.rotation = root.AddRotateXYZOp()
        self.scale = root.AddScaleOp()
        material = UsdShade.Material.Define(stage, f"{path}/look")
        shader = UsdShade.Shader.Define(stage, f"{path}/look/shader")
        shader.SetSourceAsset(Sdf.AssetPath(str(PARTICLE_MDL)), "mdl")
        shader.SetSourceAssetSubIdentifier("particle", "mdl")
        shader.CreateInput("particle_texture", Sdf.ValueTypeNames.Asset).Set(str(texture))
        self.color = shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f)
        self.color.Set(Gf.Vec3f(*color))
        self.opacity = shader.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float)
        self.opacity.Set(opacity)
        self.emission = shader.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float)
        self.emission.Set(glow)
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        angles = (0.0, pi / 3, 2 * pi / 3) if crossed else (0.0,)
        rows = np.linspace(0, 1, segments + 1)
        uvs = [(u, float(v)) for v in rows for u in (0, 1)]
        self._rest = np.array([
            [[cos(angle) * (u - 0.5), sin(angle) * (u - 0.5), v - 0.5] for u, v in uvs]
            for angle in angles
        ], dtype=np.float32)
        points = self._rest.reshape(-1, 3)
        mesh = UsdGeom.Mesh.Define(stage, f"{path}/mesh")
        self._points = mesh.CreatePointsAttr(points)
        self._extent = mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(points))
        mesh.CreateFaceVertexCountsAttr([4] * (len(angles) * segments))
        faces = [
            offset + vertex
            for offset in range(0, len(points), len(uvs))
            for row in range(segments)
            for vertex in (2 * row, 2 * row + 1, 2 * row + 3, 2 * row + 2)
        ]
        mesh.CreateFaceVertexIndicesAttr(faces)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
        corners = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        corners.Set([Gf.Vec2f(*uv) for uv in uvs] * len(angles))
        bind(mesh, material)

    def bend(self, offsets):
        row_offsets = np.repeat(np.asarray(offsets, dtype=np.float32), 2, axis=0)
        points = (self._rest + row_offsets).reshape(-1, 3)
        self._points.Set(points)
        self._extent.Set(UsdGeom.Mesh.ComputeExtent(points))
