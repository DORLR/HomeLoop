"""Load homes one after another in one process and save every house camera's view: smoke.py <scenario> <home>... [--again]"""
import argparse
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from homeloop import config
from homeloop.sim.app import app
from homeloop.sim.entities.camera import Camera
from homeloop.sim.home import Home
from homeloop.sim.stage import new_stage

SETTLE_S = 1.0


def gpu_mib():
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.splitlines()
    return sum(int(used) for pid, used in (row.split(", ") for row in rows) if int(pid) == os.getpid())


def look(scenario, home_name, robot, output):
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    home = Home(config.scenario(home_name, scenario, robot), new_stage())
    home.advance(SETTLE_S)
    views = {}
    for camera in (entity for entity in home.entities.values() if isinstance(entity, Camera)):
        frame = camera.capture(f"{home_name}_{camera.id}", home.people(), override_privacy=True)
        (output / f"{frame.image.id}.png").write_bytes(frame.image.data)
        views[camera.id] = frame.rgb.astype(float)
    return {"seconds": round(time.monotonic() - started, 1), "cameras": len(views), "gpu_mib": gpu_mib()}, views


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario")
    parser.add_argument("homes", nargs="+")
    parser.add_argument("--robot", default="g1_d", choices=config.robots())
    parser.add_argument("--output", type=Path, default=Path("results") / "smoke")
    parser.add_argument("--again", action="store_true")
    args = parser.parse_args()
    homes = args.homes + args.homes[:1] if args.again else args.homes
    loads = []
    try:
        for index, home_name in enumerate(homes):
            load, views = look(args.scenario, home_name, args.robot, args.output / f"{index}_{home_name}")
            first = views if index == 0 else first
            if args.again and index == len(homes) - 1:
                load["drift"] = {id: round(float(np.abs(views[id] - first[id]).mean()), 2) for id in first}
            loads.append({"home": home_name, **load})
            print(loads[-1], flush=True)
    except Exception:
        loads.append({"error": traceback.format_exc()})
        print(loads[-1]["error"], flush=True)
    finally:
        (args.output / "report.json").write_text(json.dumps(loads, indent=2))
        app.close()


if __name__ == "__main__":
    main()
