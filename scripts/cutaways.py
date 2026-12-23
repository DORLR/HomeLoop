"""Render each home cut open from above at an angle, one JPEG apiece, all in one Isaac process.

cutaways.py --output DIR [<home>...]
Every home when none is named; a home whose JPEG is already in DIR is skipped, so a stopped run resumes.
"""
import argparse
import time
import traceback
from math import radians
from pathlib import Path

import numpy as np
from PIL import Image

from homeloop import config
from homeloop.sim.app import app
import carb
import omni.replicator.core as rep
from homeloop.sim.cutaway import CAMERA, WHITE_SCALE, cut_open
from homeloop.sim.home import DT, Home
from homeloop.sim.render import SUBFRAMES
from homeloop.sim.stage import new_stage

SCENARIO = "daylight"
QUALITY = 92
RESOLUTION = (2000, 1400)
AZIMUTH = radians(-120.0)
ELEVATION = radians(50.0)


def render(name, output):
    home = Home(config.scenario(name, SCENARIO, "g1_d"), new_stage())
    carb.settings.get_settings().set("/rtx/post/histogram/whiteScale", WHITE_SCALE)
    home.advance(2 * DT)
    cut_open(home, "open", AZIMUTH, ELEVATION, set(), RESOLUTION)
    # Isaac keeps a product's render buffers under its name until exit, so every home reuses this one
    product = rep.create.render_product(CAMERA, RESOLUTION, force_new=True, name="cutaway")
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    try:
        rep.orchestrator.step(rt_subframes=SUBFRAMES, delta_time=0.0, pause_timeline=False)
        Image.fromarray(np.asarray(rgb.get_data())[..., :3]).save(output / f"{name}.jpg", quality=QUALITY)
    finally:
        rgb.detach()
        product.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("homes", nargs="*")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    homes = [name for name in args.homes or sorted(config.names("homes")) if not (args.output / f"{name}.jpg").exists()]
    try:
        for index, name in enumerate(homes, 1):
            started = time.monotonic()
            try:
                render(name, args.output)
            except Exception:
                print(f"{index}/{len(homes)} {name} failed\n{traceback.format_exc()}", flush=True)
                continue
            print(f"{index}/{len(homes)} {name} {time.monotonic() - started:.1f}s", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
