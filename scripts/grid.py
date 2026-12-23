"""Tile a run's camera videos into one grid, labelled by room and privacy."""

import argparse
import json
import subprocess
from pathlib import Path

COLUMNS, WIDTH, HEIGHT, FPS = 4, 480, 270, 5
AGENT, DEBUG = "0x2f7d55", "0x2a6fb8"
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf")
PRIVACY = {"none": "open", "mask_people": "masked", "block": "blocked"}


def cameras(run):
    config = next(run.rglob("episode.json"), None)
    entities = json.loads(config.read_text())["entities"] if config else {}
    return {
        id: (PRIVACY.get(fields.get("privacy"), "?"), AGENT if "agent" in fields.get("feeds", ["agent"]) else DEBUG)
        for id, fields in entities.items()
        if fields.get("class") == "camera.Camera"
    }


def videos(run):
    return sorted((run / "videos").glob("*.mp4"), key=lambda video: (video.stem == "robot", video.stem))


def layout(count):
    corners = []
    for index in range(count):
        column, row = index % COLUMNS, index // COLUMNS
        corners.append(("+".join(["w0"] * column) or "0") + "_" + ("+".join(["h0"] * row) or "0"))
    return "|".join(corners)


def tile(index, video, font, meta):
    privacy, colour = meta.get(video.stem, ("", AGENT))
    label = f"{video.stem.removesuffix('_camera').replace('_', ' ')}   {privacy}".rstrip()
    return (
        f"[{index}:v]scale={WIDTH}:{HEIGHT},"
        f"drawbox=x=0:y=0:w=iw:h=ih:color={colour}@0.95:t=6,"
        f"drawtext=fontfile={font}:text='{label}':x=8:y=8:fontsize=19:"
        f"fontcolor=white:box=1:boxcolor={colour}@0.75:boxborderw=5[v{index}];"
    )


def grid(run, out, font):
    feeds = videos(run)
    if not feeds:
        return f"{run.name:24s} no videos"
    meta = cameras(run)
    tiles = "".join(tile(index, video, font, meta) for index, video in enumerate(feeds))
    stack = "".join(f"[v{index}]" for index in range(len(feeds)))
    target = out / f"{run.name}.mp4"
    command = ["ffmpeg", "-y", "-loglevel", "error"]
    for video in feeds:
        command += ["-i", str(video)]
    command += ["-filter_complex", f"{tiles}{stack}xstack=inputs={len(feeds)}:layout={layout(len(feeds))}:fill=black[out]"]
    command += ["-map", "[out]", "-r", str(FPS), "-pix_fmt", "yuv420p", str(target)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        return f"{run.name:24s} failed: {done.stderr.strip()[:120]}"
    hidden = sum(1 for _, colour in meta.values() if colour == DEBUG)
    return f"{run.name:24s} {len(feeds):2d} feeds -> {target.stat().st_size / 1e6:5.1f} MB, {hidden} debug only"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="run directories, or a directory holding them")
    parser.add_argument("--out", type=Path, help="where the grids go, default <path>/grids")
    args = parser.parse_args()
    font = next((path for path in FONTS if Path(path).exists()), None)
    if font is None:
        raise SystemExit(f"no font for the labels; looked for {', '.join(FONTS)}")
    for path in args.paths:
        runs = [path] if (path / "videos").is_dir() else sorted(run for run in path.iterdir() if (run / "videos").is_dir())
        out = args.out or path / "grids"
        out.mkdir(parents=True, exist_ok=True)
        for run in runs:
            print(grid(run, out, font), flush=True)


main()
