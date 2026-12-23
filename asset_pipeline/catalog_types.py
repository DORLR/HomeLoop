"""Catalog types and the parts cut to a home's openings and slots, with every type's bounds."""
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from pxr import Usd, UsdGeom
from ruamel.yaml import YAML

import build_fixtures as build

CATALOG = Path(__file__).resolve().parents[1] / "configs" / "catalog.yaml"
MATERIALS = CATALOG.parent / "materials.yaml"
UNFIT = CATALOG.parent / "unfit.yaml"
HOMES = CATALOG.parent / "homes"
SIZED = "sized"
KINDS = {
    "hinged_door": ("doors", build.hinged_door),
    "glazed_door": ("doors", build.glazed_door),
    "doorway": ("doors", build.doorway),
    "panel_radiator": ("fixtures", build.panel_radiator),
    "range_hood": ("fixtures", build.range_hood),
    "casement_window": ("windows", build.casement_window),
    "fixed_window": ("windows", build.fixed_window),
    "roller_blind": ("devices", lambda path, width, height: build.roller_blind(path, width, height + 0.05)),
    "curtain": ("devices", build.curtain),
    "vanity": ("fixtures", build.vanity),
    "shower_tray": ("fixtures", build.shower),
    "bathtub": ("fixtures", build.bathtub),
    "wardrobe": ("furniture", build.wardrobe),
    "base_cabinet": ("fixtures", build.base_cabinet),
    "fridge": ("fixtures", build.fridge),
}


def merged(path):
    """A hand-written file, plus the generated file each source writes into a folder beside it."""
    entries = dict(YAML().load(path))
    for extra in sorted((path.parent / path.stem).glob("*.yaml")):
        entries.update(YAML().load(extra))
    return entries


class Part(NamedTuple):
    type: str
    asset: str


def cm(value):
    return round(value * 100)


def build_part(asset, root):
    kind, dims = Path(asset).stem.rsplit("_", 1)
    KINDS[kind][1](str(root / asset), *(int(value) / 100 for value in dims.split("x")))
    return root / asset


def write_sized(*corpora):
    """Rebuild every sized part the homes under configs/homes, or in another corpus given, name."""
    shutil.rmtree(build.ASSETS / SIZED, ignore_errors=True)
    yaml = YAML()
    paths = {path.resolve() for root in (HOMES, *corpora) for path in Path(root).glob("**/*.yaml")}
    named = {fields["asset"] for path in sorted(paths) for fields in yaml.load(path)["entities"].values()
             if str(fields.get("asset", "")).startswith(f"{SIZED}/")}
    for asset in sorted(named):
        build_part(asset, build.ASSETS)


class Catalog:
    def __init__(self):
        self.entries = merged(CATALOG)
        self.unfit = merged(UNFIT)
        self.floors = defaultdict(list)
        for entry in merged(MATERIALS).values():
            self.floors[entry["kind"]].append(entry["asset"])
        self.scratch = Path(tempfile.mkdtemp())
        self.boxes = {}
        self.pools = {}

    def bounds(self, type):
        low, high = self.box(type)
        return (low[0], low[1]), (high[0], high[1])

    def top(self, type):
        return self.box(type)[1][2]

    def box(self, type):
        """An imported asset records its size and was centred on the origin with its base on z=0, or its top if it is a light
        hung from the ceiling, so its bounds follow from the catalog and the file need not be opened."""
        if type not in self.boxes:
            entry = self.entries.get(type, {}) if isinstance(type, str) else {}
            if entry.get("size_m"):
                across, along, up = entry["size_m"]
                drop = up if "lights." in entry.get("class", "") else 0.0
                self.boxes[type] = ((-across / 2, -along / 2, -drop), (across / 2, along / 2, up - drop))
            else:
                path = build_part(type.asset, self.scratch) if isinstance(type, Part) else build.ASSETS / self.entries[type]["asset"]
                stage = Usd.Stage.Open(str(path))
                box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
                if box.IsEmpty():
                    raise ValueError(f"{path} has no geometry to bound")
                self.boxes[type] = (tuple(box.GetMin()), tuple(box.GetMax()))
        return self.boxes[type]

    def part(self, kind, *dims):
        return Part(kind, f"{SIZED}/{KINDS[kind][0]}/{kind}_{'x'.join(str(cm(value)) for value in dims)}.usda")

    def door(self, width, glazed):
        return self.part("glazed_door" if glazed else "hinged_door", width)

    def doorway(self, width, height):
        return self.part("doorway", width, height)

    def window(self, width, height, opens=True):
        return self.part("casement_window" if opens else "fixed_window", width, height)

    def radiator(self, width, height):
        return self.part("panel_radiator", width, height)

    def hood(self, width):
        return self.part("range_hood", width)

    def blind(self, width, height):
        return self.part("roller_blind", width, height)

    def curtain(self, width, drop):
        return self.part("curtain", width, drop)

    def vanity(self, width):
        return self.part("vanity", width)

    def shower(self, width, depth):
        return self.part("shower_tray", width, depth)

    def bathtub(self, length, width):
        return self.part("bathtub", length, width)

    def wardrobe(self, width):
        return self.part("wardrobe", width)

    def cabinet(self, width):
        return self.part("base_cabinet", width)

    def fridge(self, width):
        return "fridge" if width > 0.8 else self.part("fridge", width)
