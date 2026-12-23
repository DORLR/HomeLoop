import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from homeloop import applicability, config
from homeloop.errors import Inapplicable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--homes", nargs="+", default=sorted(config.names("homes")))
    parser.add_argument("--tasks", nargs="+", default=sorted(config.names("tasks")))
    parser.add_argument("--robots", nargs="+", default=config.robots(), choices=config.robots())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    triples = [(home, task, robot, args.seed) for home in args.homes for task in args.tasks for robot in args.robots]
    rows = []
    with ProcessPoolExecutor(args.jobs) as workers:
        for row in workers.map(verdict, triples):
            rows.append(row)
            print(f"{row['home']} {row['task']} {row['robot']}: {describe(row)}", flush=True)
    counted = Counter(row["verdict"] for row in rows)
    print(f"{counted['applicable']} applicable, {counted['refused']} refused, {counted['error']} broken, of {len(rows)}", flush=True)
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))


def verdict(triple):
    home, task, robot, seed = triple
    row = {"home": home, "task": task, "robot": robot}
    try:
        world, resolved = config.resolve(home, task, robot, seed)
        return {**row, "verdict": "applicable", "unchecked": applicability.check(world, resolved)}
    except Inapplicable as refusal:
        return {**row, "verdict": "refused", "reason": str(refusal)}
    except Exception as error:
        return {**row, "verdict": "error", "reason": f"{type(error).__name__}: {error}"}


def describe(row):
    if row["verdict"] != "applicable":
        return f"{row['verdict']}, {row['reason']}"
    unchecked = [need for needs in row["unchecked"].values() for need in needs]
    return "applicable" + (f", not checked: {', '.join(unchecked)}" if unchecked else "")


if __name__ == "__main__":
    main()
