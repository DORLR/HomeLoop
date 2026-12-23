import json
import os
import posixpath
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdUtils
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
FETCHED = ASSETS / "fetched"
CATALOG = ROOT / "configs" / "catalog.yaml"
SOURCE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
POLYHAVEN = "https://api.polyhaven.com/files/"
POLYHAVEN_RESOLUTION = "2k"
TEXTURE_PX = 2048
RENDERER_MDL = {"OmniPBR.mdl", "OmniGlass.mdl", "OmniSurface.mdl", "OmniSurfaceLite.mdl", "OmniPBR_ClearCoat.mdl", "OmniPBR_Opacity.mdl"}
# A relative MDL import: `using .::X import`, `using ..::Templates::X import`, or a bare `import X::member;`
MDL_RELATIVE = re.compile(r"^\s*(?:using (\.\.?(?:::\w+)+) import|import (\w+)::\w+;)", re.MULTILINE)
MDL_TEXTURE = re.compile(r'texture_2d\("\./([^"]+)"')
ARCHVIS = "Assets/ArchVis/Residential/"
OFFICE = "Assets/Isaac/5.1/Isaac/Environments/Office/Props/"
FOLDERS = {"furniture.Furniture": "furniture", "plants.Plant": "furniture", "furniture.Prop": "props", "objects.Rigid": "objects", "objects.Container": "objects"}
DOWNLOADS = {
    # catalog type: (class, source, label, degrees that turn its front to +X)
    "appleseed_sofa": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Appleseed/Appleseed_Sofa.usd", "sofa", 90),
    "appleseed_coffee_table": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Appleseed/Appleseed_CoffeeTable.usd", "coffee_table", -90),
    "appleseed_end_table": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Appleseed/Appleseed_EndTable.usd", "end_table", -90),
    "yellow_armchair": ("furniture.Furniture", ARCHVIS + "Furniture/Chairs/Armchair.usd", "armchair", 0),
    "wall_tv": ("furniture.Furniture", ARCHVIS + "Electronics/Televisions/TV_Wall.usd", "tv", 0),
    "media_console": ("furniture.Furniture", ARCHVIS + "Furniture/MediaTables/CreveCoeur.usd", "media_console", -90),
    "floor_lamp": ("furniture.Furniture", ARCHVIS + "Lighting/Floor Lamps/FloorLamp.usd", "lamp", 0),
    "potted_plant": ("plants.Plant", ARCHVIS + "Plants/Plant_01.usd", "plant", 0),
    "desk_plant": ("plants.Plant", ARCHVIS + "Plants/Plant_02.usd", "plant", 0),
    "farmhouse_table": ("furniture.Furniture", ARCHVIS + "Furniture/DiningSets/EastRural/EastRural_Table.usd", "dining_table", 0),
    "farmhouse_chair": ("furniture.Furniture", ARCHVIS + "Furniture/DiningSets/EastRural/EastRural_Chair.usd", "chair", -90),
    "kitchen_cabinet": ("furniture.Furniture", "Assets/Isaac/5.1/Isaac/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd", "counter", 0),
    "range": ("furniture.Furniture", ARCHVIS + "Appliances/Oven/stove.usd", "stove", -90),
    "microwave": ("furniture.Furniture", ARCHVIS + "Appliances/Microwaves/microwave.usd", "microwave", -90),
    "desk": ("furniture.Furniture", ARCHVIS + "Furniture/Desks/Desk_01.usd", "desk", 0),
    "porch_bench": ("furniture.Furniture", ARCHVIS + "Furniture/Outdoors/Roxana/Roxana_DiningBench.usd", "bench", 0),
    "desk_chair": ("furniture.Furniture", ARCHVIS + "Furniture/Chairs/Chair_Desk.usd", "chair", 0),
    "bookshelf": ("furniture.Furniture", ARCHVIS + "Furniture/Bookshelves/Fenton.usd", "bookshelf", -90),
    "nightstand": ("furniture.Furniture", ARCHVIS + "Furniture/EndTables/Ellendale.usd", "nightstand", -90),
    "toilet": ("furniture.Furniture", "Assets/Isaac/5.1/Isaac/Environments/Office/Props/SM_Toilet.usd", "toilet", 0),
    "covered_car": ("furniture.Furniture", "polyhaven/covered_car", "car", 90),
    "tool_cart": ("furniture.Furniture", "polyhaven/tool_cart", "tool_cart", 0),
    "metal_toolbox": ("furniture.Furniture", "polyhaven/metal_toolbox", "toolbox", 0),
    "trash_can": ("furniture.Furniture", OFFICE + "SM_TrashCan_01.usd", "trash_can", 0),
    "laptop": ("furniture.Prop", OFFICE + "SM_Laptop.usd", "laptop", 0),
    "desk_lamp": ("furniture.Prop", ARCHVIS + "Lighting/Table Lamps/BlackTableLamp.usd", "lamp", 0),
    "table_lamp": ("furniture.Prop", ARCHVIS + "Lighting/Table Lamps/Isabelle.usd", "lamp", 0),
    "painting": ("furniture.Prop", ARCHVIS + "Decor/Pictures/Painting_01.usd", "painting", 0),
    "rug": ("furniture.Prop", ARCHVIS + "Decor/Rugs/Blue_Rugs.usd", "rug", 0),
    "doormat": ("furniture.Prop", OFFICE + "SM_Mat.usd", "doormat", 0),
    "cutting_board": ("furniture.Prop", ARCHVIS + "Kitchen/Kitchenware/CuttingBoards/cutting_board_A.usd", "cutting_board", 0),
    "fruit_stand": ("furniture.Prop", ARCHVIS + "Kitchen/Kitchenware/StorageAndOrganization/fruit_bowl.usd", "fruit_stand", 0),
    "apple": ("furniture.Prop", ARCHVIS + "Food/Fruit/Apple.usd", "apple", 0),
    "pomegranate": ("furniture.Prop", ARCHVIS + "Food/Fruit/Pomegranate01.usd", "pomegranate", 0),
    "lime": ("furniture.Prop", ARCHVIS + "Food/Fruit/Lime01.usd", "lime", 0),
    "avocado": ("furniture.Prop", ARCHVIS + "Food/Fruit/Avocado01.usd", "avocado", 0),
    "orange": ("furniture.Prop", ARCHVIS + "Decor/Tchotchkes/Orange_01.usd", "orange", 0),
    "lemon": ("furniture.Prop", ARCHVIS + "Decor/Tchotchkes/Lemon_01.usd", "lemon", 0),
    "frying_pan": ("objects.Rigid", ARCHVIS + "Kitchen/Kitchenware/Cookware/pan_B.usd", "pan", 0),
    "saucepan": ("objects.Rigid", ARCHVIS + "Kitchen/Kitchenware/Cookware/Pan_F.usd", "saucepan", 0),
    "coffee_grinder": ("furniture.Prop", ARCHVIS + "Kitchen/Kitchenware/GadgetsAndTools/coffee_grinder.usd", "coffee_grinder", 0),
    "soap_dispenser": ("furniture.Prop", ARCHVIS + "Kitchen/Dispensers/soapdispenser02.usd", "soap_dispenser", 0),
    "mug": ("objects.Rigid", "Assets/Isaac/5.1/Isaac/Props/Mugs/SM_Mug_C1.usd", "mug", 0),
    "parcel": ("objects.Rigid", "Assets/Isaac/5.1/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxA_01.usd", "parcel", 0),
    "groceries": ("objects.Rigid", "polyhaven/long_life_food", "groceries", 0),
    "glasses": ("objects.Rigid", "polyhaven/round_spectacles", "glasses", 0),
    "watering_can": ("objects.Container", "polyhaven/watering_can_metal_01", "watering_can", 90),
    "book_row": ("furniture.Prop", ARCHVIS + "Decor/Books/BookStack_01.usd", "books", 0),
    "book_pile": ("furniture.Prop", ARCHVIS + "Decor/Books/BookStack_02.usd", "books", 0),
    "mantel_clock": ("furniture.Prop", ARCHVIS + "Decor/Clocks/MantelClock.usd", "clock", 90),
    "clay_vase": ("furniture.Prop", ARCHVIS + "Decor/Vases/Earthenware01.usd", "vase", 0),
    "glass_vase": ("furniture.Prop", ARCHVIS + "Decor/Vases/CellVase02.usd", "vase", 0),
    "small_painting": ("furniture.Prop", ARCHVIS + "Decor/Pictures/Painting_02.usd", "painting", 90),
    "portrait_painting": ("furniture.Prop", ARCHVIS + "Decor/Pictures/Painting_03.usd", "painting", 90),
    "large_painting": ("furniture.Prop", ARCHVIS + "Decor/Pictures/Painting_04.usd", "painting", 90),
    "framed_canvas": ("furniture.Prop", ARCHVIS + "Decor/Pictures/FancyFrame01.usd", "painting", 90),
    "wire_shelving": ("furniture.Furniture", "Assets/DigitalTwin/Assets/Warehouse/Shelving/Industrial/WireShelving_A/WireShelving_A03_PR_NVD_01.usd", "shelving", 90),
    "crestwood_sofa": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Crestwood/Crestwood_Sofa.usd", "sofa", 90),
    "hazelwood_sofa": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Hazelwood/Hazelwood_Sofa.usd", "sofa", 90),
    "maplewood_sofa": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Maplewood/Maplewood_Sofa.usd", "sofa", 90),
    "whitecliff_sofa": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Whitecliff/Whitecliff_Sofa.usd", "sofa", 90),
    "moline_sofa": ("furniture.Furniture", ARCHVIS + "Furniture/Sofas/Moline.usd", "sofa", -90),
    "appleseed_loveseat": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Appleseed/Appleseed_Loveseat.usd", "sofa", 90),
    "crestwood_loveseat": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Crestwood/Crestwood_Loveseat.usd", "sofa", 90),
    "maplewood_loveseat": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Maplewood/Maplewood_Loveseat.usd", "sofa", 90),
    "crestwood_armchair": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Crestwood/Crestwood_Chair.usd", "armchair", 90),
    "dutchtown_armchair": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Dutchtown/Dutchtown_Chair.usd", "armchair", 90),
    "hazelwood_armchair": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Hazelwood/Hazelwood_Chair.usd", "armchair", 90),
    "whitecliff_armchair": ("furniture.Furniture", ARCHVIS + "Furniture/FurnitureSets/Whitecliff/Whitecliff_Chair.usd", "armchair", 90),
    "bevo_armchair": ("furniture.Furniture", ARCHVIS + "Furniture/Chairs/Bevo.usd", "armchair", 90),
    "meramec_armchair": ("furniture.Furniture", ARCHVIS + "Furniture/Chairs/Meramec_Chair.usd", "armchair", -90),
    "make_coffee_table": ("furniture.Furniture", ARCHVIS + "Furniture/CoffeeTables/Make.usd", "coffee_table", 0),
    "midtown_coffee_table": ("furniture.Furniture", ARCHVIS + "Furniture/CoffeeTables/Midtown.usd", "coffee_table", 0),
    "round_coffee_table": ("furniture.Furniture", "polyhaven/coffee_table_round_01", "coffee_table", 0),
    "modern_coffee_table": ("furniture.Furniture", "polyhaven/modern_coffee_table_01", "coffee_table", 90),
    "huntliegh_console": ("furniture.Furniture", ARCHVIS + "Furniture/MediaTables/Huntliegh.usd", "media_console", 0),
    "manchester_console": ("furniture.Furniture", ARCHVIS + "Furniture/MediaTables/Manchester.usd", "media_console", 90),
    "soulard_console": ("furniture.Furniture", ARCHVIS + "Furniture/MediaTables/Soulard.usd", "media_console", 90),
    "despere_table": ("furniture.Furniture", ARCHVIS + "Furniture/DiningSets/DesPeres/DesPeres_Table.usd", "dining_table", 0),
    "jennings_table": ("furniture.Furniture", ARCHVIS + "Furniture/DiningSets/Jennings/Jennings_Table.usd", "dining_table", 0),
    "despere_chair": ("furniture.Furniture", ARCHVIS + "Furniture/DiningSets/DesPeres/DesPeres_Chair.usd", "chair", 90),
    "jennings_chair": ("furniture.Furniture", ARCHVIS + "Furniture/DiningSets/Jennings/Jennings_Chair.usd", "chair", 90),
    "sedie_chair": ("furniture.Furniture", ARCHVIS + "Furniture/Chairs/Sedie_Chair.usd", "chair", 0),
    "festus_nightstand": ("furniture.Furniture", ARCHVIS + "Furniture/EndTables/Festus01.usd", "nightstand", 90),
    "classic_nightstand": ("furniture.Furniture", "polyhaven/ClassicNightstand_01", "nightstand", 90),
    "painted_nightstand": ("furniture.Furniture", "polyhaven/painted_wooden_nightstand", "nightstand", 90),
    "gothic_commode": ("furniture.Furniture", "polyhaven/GothicCommode_01", "dresser", 90),
    "drawer_cabinet": ("furniture.Furniture", "polyhaven/drawer_cabinet", "dresser", 90),
    "dogtown_bookshelf": ("furniture.Furniture", ARCHVIS + "Furniture/Bookshelves/Dogtown.usd", "bookshelf", 90),
    "ladue_bookshelf": ("furniture.Furniture", ARCHVIS + "Furniture/Bookshelves/Ladue.usd", "bookshelf", 90),
    "gothic_bed": ("furniture.Furniture", "polyhaven/GothicBed_01", "bed", 90),
    "brass_floor_lamp": ("furniture.Furniture", ARCHVIS + "Lighting/Floor Lamps/BrassFloorLamp.usd", "lamp", 0),
    "vintage_floor_lamp": ("furniture.Furniture", ARCHVIS + "Lighting/Floor Lamps/VintageFloorLamp.usd", "lamp", 0),
    "colbert_lamp": ("furniture.Prop", ARCHVIS + "Lighting/Table Lamps/Colbert.usd", "lamp", 0),
    "jackson_lamp": ("furniture.Prop", ARCHVIS + "Lighting/Table Lamps/Jackson.usd", "lamp", 0),
    "succulent_plant": ("plants.Plant", ARCHVIS + "Plants/Plant_Succulent_01.usd", "plant", 0),
}
REPAINT = {"toilet": (0.95, 0.95, 0.93)}
RESIZE = {"parcel": 0.5}
POWERED = {
    # catalog type: what a smart plug switches, in the wrapper frame
    "floor_lamp": ("bulb", (0.0, 0.0, 1.448)),
    "table_lamp": ("bulb", (0.033, -0.024, 0.529)),
    "desk_lamp": ("bulb", (-0.072, 0.0, 0.615)),
    "brass_floor_lamp": ("bulb", (0.0, 0.0, 1.428)),
    "vintage_floor_lamp": ("bulb", (0.0, -0.163, 1.139)),
    "colbert_lamp": ("bulb", (0.006, 0.0, 0.464)),
    "jackson_lamp": ("bulb", (0.0, 0.0, 0.521)),
    "wall_tv": ("screen", "textures/tv_picture.jpg"),
}
# catalog type: the mesh of the pot a plant is watered into
POT = {"potted_plant": "vase_8", "desk_plant": "vase_8", "succulent_plant": "pot"}
BULB_INTENSITY = 40000.0
BULB_RADIUS_M = 0.03
SCREEN_INSET_M = 0.012
SCREEN_BRIGHTNESS = 0.35


SPOT_SOURCE = "Assets/Isaac/5.1/Isaac/Robots/BostonDynamics/spot"
SPOT_ASSET = f"{SPOT_SOURCE}/spot_with_arm.usd"
DOWNLOAD_WORKERS = 16
DOWNLOAD_TIMEOUT_S = 30


def fetch_tree(sources, base_dir, root_prefix="", seen=None):
    first = sources if isinstance(sources, str) else None
    pending = [sources] if first is not None else list(sources)
    seen = seen if seen is not None else set()
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        while pending:
            wave = []
            for path in pending:
                if path in seen or posixpath.basename(path) in RENDERER_MDL:
                    continue
                seen.add(path)
                rel = posixpath.relpath(path, root_prefix) if root_prefix else path
                wave.append((path, base_dir / rel))
            pending = []
            todo = [(path, target) for path, target in wave if not target.exists()]
            list(pool.map(lambda item: retrieve(*item), todo))
            for path, target in wave:
                if not target.exists():
                    continue
                folder = posixpath.dirname(path)
                if target.suffix == ".mdl":
                    text = target.read_text()
                    pending += [posixpath.normpath(posixpath.join(folder, *(dotted or f".::{bare}").split("::"))) + ".mdl"
                                for dotted, bare in MDL_RELATIVE.findall(text)]
                    pending += [posixpath.normpath(posixpath.join(folder, tex)) for tex in MDL_TEXTURE.findall(text)]
                elif target.suffix in (".usd", ".usda", ".usdc"):
                    sublayers, references, payloads = UsdUtils.ExtractExternalReferences(str(target))
                    pending += [posixpath.normpath(posixpath.join(folder, ref))
                                for ref in sublayers + references + payloads if "://" not in ref]
    return first


def fetch(source):
    if source.startswith("polyhaven/"):
        return fetch_polyhaven(posixpath.basename(source))
    return fetch_tree(source, FETCHED)


def fetch_nvidia():
    """Download non-redistributable NVIDIA Omniverse props, MDLs, and Spot without overwriting shipped wrappers."""
    seen = set()
    sources = sorted({source for _, source, _, _ in DOWNLOADS.values() if not source.startswith("polyhaven/")})
    fetch_tree(sources, FETCHED, seen=seen)
    mdls = set()
    for source in sources:
        stage = Usd.Stage.Open(str(FETCHED / source))
        for prim in stage.Traverse():
            material = prim.GetAttribute("info:mdl:sourceAsset")
            if material and material.Get() and "://" in material.Get().path:
                mdls.add(urllib.parse.urlparse(material.Get().path).path.lstrip("/"))
    fetch_tree(sorted(mdls), FETCHED, seen=seen)
    fetch_tree(SPOT_ASSET, ASSETS / "robots" / "spot", root_prefix=SPOT_SOURCE)


def retrieve(path, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f".part_{threading.get_ident()}_{target.name}")
    try:
        with urllib.request.urlopen(SOURCE + urllib.parse.quote(path), timeout=DOWNLOAD_TIMEOUT_S) as response:
            part.write_bytes(response.read())
    except urllib.error.HTTPError as error:
        part.unlink(missing_ok=True)
        if error.code != 404:
            raise
        print(f"{path}: referenced by its pack but not published")
        return False
    except Exception:
        part.unlink(missing_ok=True)
        raise
    if part.suffix.lower() in (".png", ".jpg", ".jpeg"):
        capped(part)
    part.replace(target)
    return True


def capped(texture):
    image = Image.open(texture)
    if max(image.size) > TEXTURE_PX:
        image.thumbnail((TEXTURE_PX, TEXTURE_PX), Image.LANCZOS)
        image.save(texture)


def fetch_polyhaven(name):
    files = json.load(download(POLYHAVEN + name))["usd"][POLYHAVEN_RESOLUTION]["usd"]
    model = f"polyhaven/{name}/{posixpath.basename(files['url'])}"
    for path, file in [(model, files), *((f"polyhaven/{name}/{relative}", include) for relative, include in files["include"].items())]:
        target = FETCHED / path
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(download(file["url"]).read())
    return model


def download(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "homeloop-asset-pipeline"}))


def wrap(name, folder, source, turn_deg):
    original = Usd.Stage.Open(str(FETCHED / source))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(original.GetPseudoRoot()).ComputeAlignedRange()
    target = ASSETS / folder / f"{name}.usda"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(target))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    model = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("model"))
    source_prim = UsdGeom.Xform.Define(stage, model.GetPath().AppendChild("source")).GetPrim()
    source_prim.GetReferences().AddReference(os.path.relpath(FETCHED / source, target.parent))
    # RTX renders a MaterialX surface red, so the UsdPreviewSurface beside it is used instead
    for prim in Usd.PrimRange(source_prim):
        if prim.HasAttribute("outputs:mtlx:surface"):
            prim.GetAttribute("outputs:mtlx:surface").SetConnections([])
        if prim.HasAPI(UsdLux.LightAPI):
            prim.SetActive(False)
        material = prim.GetAttribute("info:mdl:sourceAsset")
        if material and "://" in material.Get().path:
            local = fetch(urllib.parse.urlparse(material.Get().path).path.lstrip("/"))
            material.Set(Sdf.AssetPath(os.path.relpath(FETCHED / local, target.parent)))
        # a pack's own semantic labels would split the entity's instance in segmentation
        for schema in prim.GetPrimTypeInfo().GetAppliedAPISchemas():
            if schema.startswith("Semantics"):
                prim.RemoveAppliedSchema(schema)
    centre = box.GetMidpoint()
    model.AddRotateZOp().Set(turn_deg)
    model.AddScaleOp().Set(Gf.Vec3d(UsdGeom.GetStageMetersPerUnit(original) * RESIZE.get(name, 1.0)))
    model.AddTranslateOp().Set(Gf.Vec3d(-centre[0], -centre[1], -box.GetMin()[2]))
    if name in POWERED:
        kind, value = POWERED[name]
        powered = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("powered")).GetPath()
        {"bulb": add_bulb, "screen": add_screen}[kind](stage, powered, value)
    if name in POT:
        pot = next(prim for prim in Usd.PrimRange(source_prim) if prim.GetName() == POT[name])
        rim = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(pot).ComputeAlignedRange()
        pour = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("pour"))
        pour.AddTranslateOp().Set(Gf.Vec3d(*(round(value, 4) for value in (*rim.GetMidpoint()[:2], rim.GetMax()[2]))))
    if name in REPAINT:
        porcelain = UsdShade.Material.Define(stage, root.GetPath().AppendChild("porcelain"))
        shader = UsdShade.Shader.Define(stage, porcelain.GetPath().AppendChild("shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*REPAINT[name]))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.15)
        porcelain.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(model.GetPrim()).Bind(porcelain, UsdShade.Tokens.strongerThanDescendants)
    stage.Save()
    return target


def add_bulb(stage, path, position):
    bulb = UsdLux.SphereLight.Define(stage, path.AppendChild("bulb"))
    bulb.CreateRadiusAttr(BULB_RADIUS_M)
    bulb.CreateNormalizeAttr(True)
    bulb.CreateIntensityAttr(BULB_INTENSITY)
    bulb.AddTranslateOp().Set(Gf.Vec3d(*position))


def add_screen(stage, path, picture):
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetPrimAtPath(path.GetParentPath())).ComputeAlignedRange()
    front = box.GetMax()[0] + 0.001
    y0, y1, z0, z1 = box.GetMin()[1] + SCREEN_INSET_M, box.GetMax()[1] - SCREEN_INSET_M, box.GetMin()[2] + SCREEN_INSET_M, box.GetMax()[2] - SCREEN_INSET_M
    screen = UsdGeom.Mesh.Define(stage, path.AppendChild("screen"))
    screen.CreatePointsAttr([Gf.Vec3f(front, y0, z0), Gf.Vec3f(front, y1, z0), Gf.Vec3f(front, y1, z1), Gf.Vec3f(front, y0, z1)])
    screen.CreateFaceVertexCountsAttr([4])
    screen.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    uvs = UsdGeom.PrimvarsAPI(screen).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uvs.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    material = UsdShade.Material.Define(stage, path.AppendChild("picture"))
    reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("uv"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("texture"))
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.relpath(ASSETS / picture, Path(stage.GetRootLayer().realPath).parent))
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(SCREEN_BRIGHTNESS, SCREEN_BRIGHTNESS, SCREEN_BRIGHTNESS, 1.0))
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(screen.GetPrim()).Bind(material)


def main():
    yaml = YAML()
    yaml.width = 4096
    catalog = yaml.load(CATALOG)
    for name in sys.argv[1:] or DOWNLOADS:
        cls, source, label, turn_deg = DOWNLOADS[name]
        wrap(name, FOLDERS[cls], fetch(source), turn_deg)
        entry = catalog.get(name) or CommentedMap()
        entry.update({"class": cls, "asset": f"{FOLDERS[cls]}/{name}.usda", "label": label})
        if name in POT:
            entry["pourable"] = True
        else:
            entry.pop("pourable", None)
        entry.fa.set_flow_style()
        catalog[name] = entry
    yaml.dump(catalog, CATALOG)


if __name__ == "__main__":
    main()
