"""Build the corpus a release ships, from the order select_homes.py wrote.

build_homes.py <geometries.csv> [--count N] [--keep N] [--selection selection.csv] [--report report.json]
               [--corpus DIR] [--seed K] [--jobs N]

Wholesale: the corpus folder, the sized parts and the ids are rebuilt every run, so nothing accumulates.
The first --count apartments are built and a home is rejected for a structural fault — the plan will not
import, furnishing cannot place a fixture, the written file does not satisfy the home schema — or for an
audit finding in audit_homes.DISQUALIFYING. The first --keep homes that pass, in selection order, stay.
"""
import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_homes
import furnish
from furnish.reach import ROBOT_RADIUS_M, unreachable
import swiss_dwellings
from catalog_types import Catalog, write_sized

from homeloop import config

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "configs" / "homes" / "sd"
SELECTION = ROOT / "configs" / "selection.csv"

catalog = None


def start():
    global catalog
    catalog = audit_homes.catalog = Catalog()


def main():
    global CORPUS
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--count", type=int)
    parser.add_argument("--keep", type=int)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--corpus", type=Path, default=CORPUS,
                        help="where to write, so a trial build cannot take the corpus a run is reading")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    CORPUS = args.corpus
    with args.selection.open() as file:
        wanted = list(csv.DictReader(file))[:args.count]
    print(f"{len(wanted)} homes selected, reading the source", flush=True)
    rows = swiss_dwellings.read(args.source, {row["apartment_id"] for row in wanted})
    shutil.rmtree(CORPUS, ignore_errors=True)
    suffix = f"_v{args.seed}" if args.seed else ""
    tasks = [(f"sd_{row['apartment_id']}{suffix}", row["apartment_id"], row["site_id"], rows[row["apartment_id"]], args.seed)
             for row in wanted]
    built = {row["home"]: row for row in run(tasks, args.jobs)}
    for row in run([(name,) for name, found in built.items() if not found["rejected"]], args.jobs, validate):
        built[row["home"]].update(rejected=row["rejected"], reason=row["reason"])
    passed = [row for row in built.values() if not row["rejected"]]
    for row in passed[args.keep or len(passed):]:
        row.update(rejected="surplus", reason=f"beyond the first {args.keep}")
    for row in built.values():
        if row["rejected"]:
            (CORPUS / row["site"] / f"{row['home']}.yaml").unlink(missing_ok=True)
    write_sized(CORPUS)
    report(list(built.values()), args.report)


def run(tasks, jobs, work=None):
    done = []
    with ProcessPoolExecutor(jobs, initializer=start) as workers:
        for row in workers.map(work or build, tasks):
            done.append(row)
            if len(done) % 50 == 0:
                print(f"{len(done)} of {len(tasks)}", flush=True)
    return done


def build(task):
    name, apartment, site, rows, seed = task
    found = {"home": name, "apartment": apartment, "site": site, "rejected": None, "reason": ""}
    stage = "plan"
    try:
        plan = swiss_dwellings.plan(apartment, rows)
        stage = "furnish"
        layout = furnish.furnish(plan, catalog, ROBOT_RADIUS_M, seed)
        stage = "write"
        path = CORPUS / site / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(furnish.dump(furnish.home(layout), [f"Apartment {apartment} of {swiss_dwellings.ATTRIBUTION}"]))
        unreached = unreachable(layout)
        switchless = [id for id in plan.rooms if layout.indoors(id) and f"{id}_light_switch" not in layout.entities]
    except Exception as error:
        return {**found, "rejected": stage, "reason": f"{type(error).__name__}: {error}"}
    return {**found, "rooms": sorted(plan.rooms), "unreachable": unreached, "switchless": switchless,
            "entities": len(layout.entities)}


def validate(task):
    name, = task
    path = next(CORPUS.glob(f"*/{name}.yaml"))
    try:
        written = config.yaml.load(path)
        dangling = config.references(config.Home, written) - config.defined(written)
    except Exception as error:
        return {"home": name, "rejected": "schema", "reason": f"{type(error).__name__}: {error}"}
    if dangling:
        return {"home": name, "rejected": "dangling", "reason": ", ".join(sorted(dangling))}
    _, findings = audit_homes.audit(path)
    faults = sorted(set(findings) & audit_homes.DISQUALIFYING)
    if faults:
        return {"home": name, "rejected": "audit", "reason": ", ".join(faults)}
    return {"home": name, "rejected": None, "reason": ""}


def report(built, output):
    kept = [row for row in built if not row["rejected"]]
    funnel = Counter(row["rejected"] or "kept" for row in built)
    print(f"\n{len(kept)} homes of {len(built)}: {dict(funnel)}", flush=True)
    for stage in ("plan", "furnish", "write", "schema", "dangling", "audit"):
        reasons = Counter(reason for row in built if row["rejected"] == stage
                          for reason in (row["reason"].split(", ") if stage == "audit" else [row["reason"].split(":")[0]]))
        for reason, count in reasons.most_common(5):
            print(f"  {stage}: {count} x {reason}", flush=True)
    unreachable = Counter(room for row in kept for room in row["unreachable"])
    print(f"  rooms the {ROBOT_RADIUS_M} m disc cannot reach: {dict(unreachable.most_common(8))}", flush=True)
    switchless = Counter(room for row in kept for room in row["switchless"])
    print(f"  rooms with no switch, so no ceiling light: {sum(switchless.values())} in "
          f"{sum(1 for row in kept if row['switchless'])} homes, {dict(switchless.most_common(5))}", flush=True)
    if output:
        output.write_text(json.dumps(built, indent=2))
        print(f"{output} holds the funnel", flush=True)


if __name__ == "__main__":
    main()
