from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

HIDDEN = "hidden"
WORN = "worn"
# a garment's role, read off the mesh name the character ships with; reflective panels come first
# because they are named for the garment they overlay
ROLES = {
    "hivis": ("retro__reflective",),
    "top": ("shirt",),
    "bottom": ("pants", "jeans"),
    "outer": ("vest", "coat"),
    "shoes": ("shoes", "boots", "sneakers"),
    "head": ("hat", "cap"),
    "hands": ("gloves",),
    "eyes": ("glasses",),
    "gear": ("radio", "badge", "stethoscope", "earprotection"),
}


def role_of(mesh):
    for role, names in ROLES.items():
        if any(name in mesh for name in names):
            return role
    return None


def checked(wearing):
    for role, worn in wearing.items():
        if role not in ROLES:
            raise ValueError(f"unknown garment {role!r}; choose from {', '.join(ROLES)}")
        if worn in (HIDDEN, WORN):
            continue
        if not (isinstance(worn, (list, tuple)) and len(worn) == 3 and all(isinstance(v, (int, float)) for v in worn)):
            raise ValueError(f"garment {role!r}: expected {HIDDEN!r}, {WORN!r} or a linear colour, not {worn!r}")
    return dict(wearing)


def dress(prim, wearing):
    worn = {role: 0 for role in wearing}
    for mesh in (child for child in Usd.PrimRange(prim) if child.IsA(UsdGeom.Mesh)):
        role = role_of(mesh.GetName())
        if role not in wearing:
            continue
        worn[role] += 1
        if wearing[role] == HIDDEN:
            UsdGeom.Imageable(mesh).MakeInvisible()
        else:
            UsdGeom.Imageable(mesh).MakeVisible()
            if wearing[role] != WORN:
                tint(mesh, wearing[role])
    missing = [role for role, count in worn.items() if not count]
    if missing:
        raise ValueError(f"{prim.GetPath()} has nothing to wear as {', '.join(sorted(missing))}")


def tint(mesh, colour):
    material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
    if not material:
        raise ValueError(f"{mesh.GetPath()} has no material to tint")
    shader = UsdShade.Shader(material.GetPrim().GetChild("Shader"))
    if not shader:
        raise ValueError(f"{material.GetPath()} has no Shader")
    shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(float(v) for v in colour)))
