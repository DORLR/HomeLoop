import argparse
import json
import os
import sys
from hashlib import sha256
from html import escape
from pathlib import Path

import wandb
from dotenv import load_dotenv
from PIL import Image
from ruamel.yaml import YAML

from homeloop.spend import dollars, usage_of

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["turn", "at", "sim_s", "latency_s", "usd", "thought", "skill", "args", "result", "error",
           "events", "budget", "image", "input_tokens", "cached_tokens", "written_tokens", "output_tokens",
           "reasoning_tokens"]


def main():
    parser = argparse.ArgumentParser(description="Upload episode directories to W&B, each as a run holding the whole directory as an artifact. "
                                                 "Run it from its own Python environment: Isaac's bundled packages conflict with wandb.")
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--project", default="homeloop")
    parser.add_argument("--entity", default=None)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=False)
    prices = YAML().load(ROOT / "configs" / "prices.yaml")
    for directory in args.records:
        if not (directory / "result.json").exists():
            report(f"{directory} -> SKIPPED: no result.json, so the episode never finished")
            continue
        uploaded = directory / "wandb.txt"
        if uploaded.exists():
            report(f"{directory} -> SKIPPED: already uploaded to {uploaded.read_text().strip()}")
            continue
        url = upload(directory, prices, args.project, args.entity)
        uploaded.write_text(f"{url}\n")
        report(f"{directory} -> {url}")


def report(line):
    """Progress on stderr, since stdout carries the replayed episode console into W&B."""
    print(line, flush=True, file=sys.stderr)


def upload(records, prices, project, entity=None):
    run_info = read(records / "run.json")
    world = read(records / "world.json") if (records / "world.json").exists() else {}
    task = read(records / "task.json") if (records / "task.json").exists() else {}
    agent = read(records / "agent.json") if (records / "agent.json").exists() else {}
    result = read(records / "result.json")
    rates = prices.get(agent.get("settings", {}).get("model")) if agent else None
    provider = agent.get("model", {}).get("provider") if agent else None
    exchanges = lines(records / "responses.jsonl")
    steps = timeline(records, world.get("clock", "00:00"), by_turn(exchanges), rates, provider)
    robot = run_info["robot"]
    run = wandb.init(entity=entity, project=project, name=f"{run_info['task']} · {run_info['agent']} · {robot}",
                     group=run_info["agent"], job_type=run_info["task"], tags=tags(run_info, agent, result) + [robot],
                     config=config(records, run_info, world, task, agent),
                     settings=wandb.Settings(api_key=os.environ["WANDB_API_KEY"], disable_git=True,
                                             console="wrap"))
    replay(records / "console.log")
    trace(steps)
    for index, point in enumerate(series(steps)):
        run.log(point, step=index)
    run.log(media(records, steps, agent))
    run.summary.update(summary(records, result, exchanges, rates, provider))
    run.save(str(records / "*.*"), base_path=str(records), policy="now")
    url = run.url
    run.finish()
    return url


def replay(path):
    """The episode's terminal, re-emitted through W&B's console capture into the run's Logs tab."""
    with path.open(errors="replace") as log:
        for chunk in iter(lambda: log.read(1 << 20), ""):
            sys.stdout.write(chunk)
    sys.stdout.flush()


def trace(steps):
    """Every turn in full for the Logs tab: what the model thought, what it called and what came back."""
    for cells in steps:
        print(f"--- turn {cells['turn']} · {cells.get('at')} · {cells['skill']}")
        for name in ("thought", "args", "result", "error", "events"):
            if cells.get(name) not in (None, "", "[]"):
                print(f"{name}: {cells[name]}")
    sys.stdout.flush()


def timeline(records, clock, exchanges, rates, provider):
    calls = lines(records / "calls.jsonl")
    if not (records / "agent.json").exists():
        return [step(records, clock, None, call, None, rates, provider) for call in calls]
    by_call = by_turn(calls)
    steps = [step(records, clock, decision, by_call.get(decision["turn"]), exchanges.get(decision["turn"]), rates, provider)
             for decision in lines(records / "decisions.jsonl")]
    if (records / "final.json").exists():
        final = read(records / "final.json")
        cells = step(records, clock, dict(final, skill="finish"), None, exchanges.get(final["turn"]), rates, provider)
        steps.append({**cells, "result": final["text"]})
    return steps


def step(records, clock, decision, call, exchange, rates, provider):
    decision = decision or {}
    usage = usage_of(exchange["response"], provider) if exchange and "response" in exchange else None
    cells = {"turn": decision.get("turn"), "thought": decision.get("thought"), "skill": decision.get("skill"),
             "error": decision.get("error"), "latency_s": exchange["latency_s"] if exchange else None,
             "usd": dollars(rates, usage)}
    if exchange and "error_type" in exchange:
        cells["error"] = exchange["error_type"]
    if usage:
        cells.update(input_tokens=usage["input"], cached_tokens=usage["cached"],
                     written_tokens=usage["cache_write"], output_tokens=usage["output"],
                     reasoning_tokens=usage["reasoning"])
    if call:
        cells.update(at=at(clock, call["sim_s"]), sim_s=round(call["sim_s"], 2), skill=call["skill"],
                     args=json.dumps(call["args"]), result=json.dumps(call["data"]), error=call["error"],
                     events=json.dumps(call["events"]), budget=call["cost"], image=picture(records, call))
    return cells


def series(steps):
    usd, tokens, budget = 0.0, 0, 0.0
    for cells in steps:
        usd += cells.get("usd") or 0.0
        tokens += (cells.get("input_tokens") or 0) + (cells.get("output_tokens") or 0)
        budget += cells.get("budget") or 0
        yield {"turn": cells.get("turn"), "step/latency_s": cells.get("latency_s"), "step/usd": cells.get("usd"),
               "step/output_tokens": cells.get("output_tokens"), "step/budget": cells.get("budget"),
               "total/usd": usd, "total/tokens": tokens, "total/budget": budget}


def media(records, steps, agent):
    panels = {"timeline": wandb.Table(columns=COLUMNS, data=[[cells.get(name) for name in COLUMNS] for cells in steps]),
              **{f"video/{path.stem}": wandb.Video(str(path))
                 for path in sorted((records / "videos").glob("*.mp4"))}}
    if agent:
        panels["prompt/system"] = page(agent["system_prompt"])
        panels["prompt/skills"] = page(json.dumps(agent["skills"], indent=2, sort_keys=True))
    return panels


def page(text):
    return wandb.Html(f"<pre style='white-space:pre-wrap;font-family:monospace'>{escape(text)}</pre>")


def summary(records, result, exchanges, rates, provider):
    totals = {"input": 0, "cached": 0, "cache_write": 0, "output": 0, "reasoning": 0}
    usd, latencies, failures = 0.0, [], []
    for exchange in exchanges:
        latencies.append(exchange["latency_s"])
        if "error_type" in exchange:
            failures.append(exchange["error_type"])
            continue
        usage = usage_of(exchange["response"], provider)
        if usage is None:
            continue
        for key in totals:
            totals[key] += usage[key]
        usd += dollars(rates, usage) or 0.0
    flat = {key: value for key, value in result.items() if key not in ("call_log", "checks")}
    flat.update({f"checks/{name}": passed for name, passed in (result.get("checks") or {}).items()})
    flat.update({f"tokens/{key}": value for key, value in totals.items()})
    flat.update(skill_calls=len(lines(records / "calls.jsonl")), decisions=len(lines(records / "decisions.jsonl")),
                api_requests=len(exchanges), api_errors=len(failures),
                api_error_types=sorted(set(failures)) or None)
    if exchanges:
        flat.update(usd_total=usd if rates else None, price_source="prices.yaml" if rates else "unpriced")
    if latencies:
        flat.update({"latency/total_s": sum(latencies), "latency/mean_s": sum(latencies) / len(latencies),
                     "latency/max_s": max(latencies)})
    return flat


def config(records, run_info, world, task, agent):
    settings = dict(run_info)
    if world and task:
        settings.update(requirements=task["success_criteria"], clock=world["clock"], horizon_s=task["horizon_s"], budget=task["budget"],
                        robot=run_info["robot"])
    if (records / "wake_event.json").exists():
        settings["wake_event"] = read(records / "wake_event.json")
    if agent:
        settings.update(flatten("agent", agent["settings"]))
        settings.update(flatten("model", agent["model"]))
        settings["prompt_sha"] = sha256(agent["system_prompt"].encode()).hexdigest()[:12]
    return settings


def flatten(prefix, value):
    if isinstance(value, dict) and value:
        return {key: item for name, nested in value.items() for key, item in flatten(f"{prefix}.{name}", nested).items()}
    return {prefix: value}


def tags(run_info, agent, result):
    marks = [run_info["agent"], run_info["task"], "success" if result.get("success") else "fail"]
    if not result.get("valid", True):
        marks.append("invalid")
    if result.get("stop_reason"):
        marks.append(result["stop_reason"])
    if run_info.get("videos"):
        marks.append("videos")
    if agent:
        marks.append(agent["model"]["model"])
    return marks


def at(clock, sim_s):
    hours, minutes = clock.split(":")
    seconds = int(int(hours) * 3600 + int(minutes) * 60 + sim_s) % 86400
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"


def by_turn(rows):
    return {row["turn"]: row for row in rows if row.get("turn") is not None}


def picture(records, call):
    data = call["data"]
    if "image" in data:
        return wandb.Image(str(records / data["image"]["file"]))
    if "images" in data:
        return wandb.Image(sweep([records / image["file"] for image in data["images"]]))
    if data.get("detections"):
        return wandb.Image(str(records / "frames" / f"{call['args']['image']}.png"), boxes=boxes(data["detections"]))
    return None


def sweep(paths):
    """A scan's frames side by side, in the order the robot turned, since a cell holds one picture."""
    frames = [Image.open(path) for path in paths]
    width, height = frames[0].size
    strip = Image.new("RGB", (width * len(frames), height))
    for index, frame in enumerate(frames):
        strip.paste(frame.convert("RGB"), (index * width, 0))
    return strip


def boxes(detections):
    captions = [" ".join(str(value) for key, value in detection.items() if key != "box") for detection in detections]
    return {"detections": {
        "box_data": [{"position": dict(zip(["minX", "minY", "maxX", "maxY"], detection["box"])), "domain": "pixel",
                      "class_id": index, "box_caption": captions[index]} for index, detection in enumerate(detections)],
        "class_labels": dict(enumerate(captions)),
    }}


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


if __name__ == "__main__":
    main()
