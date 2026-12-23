"""Fetch and assemble non-redistributable NVIDIA Omniverse and Isaac Sim assets locally.

Run under Isaac Sim 5.1's Python environment after `python scripts/fetch_assets.py`:

    scripts/start.sh scripts/fetch_nvidia_assets.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "asset_pipeline"))

CHARACTERS = (
    "F_Business_02",
    "F_Medical_01",
    "M_Medical_01",
    "female_adult_police_01_new",
    "female_adult_police_02",
    "female_adult_police_03_new",
    "male_adult_construction_01_new",
    "male_adult_construction_03",
    "male_adult_construction_05_new",
    "male_adult_police_04",
)
EXPECTED = (
    "assets/robots/spot/spot_with_arm.usd",
    "assets/materials/Natural/Grass_Cut.usda",
    "assets/people/body.usda",
    "assets/people/textures/female_adult_police_02_BaseColor.png",
    "assets/people/textures/female_adult_police_03_BaseColor.png",
    *(f"assets/people/clips/{name}.usd" for name in CHARACTERS),
    *(f"assets/people/poses/{name}.usda" for name in CHARACTERS),
)


def missing_files():
    return [path for path in EXPECTED if not (ROOT / path).is_file()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify NVIDIA assets are present without downloading")
    args = parser.parse_args()
    if args.check:
        missing = missing_files()
        for path in missing:
            print(f"missing: {path}")
        raise SystemExit(1 if missing else 0)

    # Run retargeting in a child process so Kit exits and frees GPU memory before standalone pxr stages open.
    need_clips = [name for name in CHARACTERS if not (ROOT / "assets" / "people" / "clips" / f"{name}.usd").is_file()]
    if need_clips:
        print(f"Retargeting animations for {len(need_clips)} NVIDIA characters...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "asset_pipeline" / "retarget_people.py"), *need_clips], check=True)

    import build_people
    import download_assets
    import download_materials

    print("Fetching NVIDIA Omniverse props, shaders, and Spot...", flush=True)
    download_assets.fetch_nvidia()
    print("Fetching NVIDIA Base materials...", flush=True)
    download_materials.main()
    print("Building character poses and textures...", flush=True)
    build_people.main([])

    missing = missing_files()
    if missing:
        raise SystemExit(f"incomplete NVIDIA asset setup, missing: {', '.join(missing)}")
    print("NVIDIA assets ready.", flush=True)


if __name__ == "__main__":
    main()
