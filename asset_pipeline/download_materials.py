import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / "assets" / "materials"
SOURCE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/NVIDIA/Materials/Base"
TEXTURE = re.compile(r'texture_2d\("\./([^"]+)"')
TEXTURE_SIZE_M = {
    "Carpet/Carpet_Beige": 1.0,
    "Carpet/Carpet_Gray": 1.0,
    "Architecture/Shingles_01": 1.0,
    "Masonry/Brick_Pavers": 1.22,
    "Masonry/Brick_Wall_Brown": 1.02,
    "Masonry/Concrete_Smooth": 2.0,
    "Natural/Grass_Cut": 2.0,
    "Stone/Ceramic_Tile_12": 0.91,
    "Stone/Porcelain_Tile_4": 1.02,
    "Stone/Slate": 1.22,
    "Wood/Oak_Planks": 1.2,
    "Wood/Walnut_Planks": 1.2,
}
WRAPPER = """#usda 1.0
(
    defaultPrim = "{name}"
)

def Material "{name}"
{{
    token outputs:mdl:surface.connect = </{name}/shader.outputs:out>

    def Shader "shader"
    {{
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @./{name}.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "{name}"
        float2 inputs:texture_scale = ({size}, {size})
        token outputs:out
    }}
}}
"""


def download(relative):
    target = MATERIALS / relative
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{SOURCE}/{relative}", target)
    return target


def main():
    for name, size in sorted(TEXTURE_SIZE_M.items()):
        mdl = download(f"{name}.mdl")
        for texture in TEXTURE.findall(mdl.read_text()):
            download(f"{Path(name).parent}/{texture}")
        mdl.with_suffix(".usda").write_text(WRAPPER.format(name=Path(name).name, size=size))


if __name__ == "__main__":
    main()
