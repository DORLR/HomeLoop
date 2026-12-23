import argparse
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from homeloop import agents, config
from homeloop.errors import Inapplicable, ProviderError
from homeloop.provenance import capture
from homeloop.records import Records


def main():
    parser = argparse.ArgumentParser(description="Run episodes one after another in one Isaac process.")
    parser.add_argument("--episode", nargs=4, action="append", required=True, metavar=("HOME", "TASK", "ROBOT", "TRIAL"))
    parser.add_argument("--agent", required=True)
    parser.add_argument("--seed", type=int, default=0, help="scenario sampling; TRIAL only labels a repeat")
    parser.add_argument("--vms", type=int, metavar="PORT")
    parser.add_argument("--output", type=Path, help="each episode writes to OUTPUT/HOME/TASK/ROBOT/trialTRIAL")
    parser.add_argument("--videos", nargs="?", const="all", choices=("all", "robot", "none"), help="cameras to record; the robot's for a model agent unless given")
    parser.add_argument("--withhold", nargs="+", default=[], metavar="SERVICE", help="services the agent is not granted, such as hub or robot")
    parser.add_argument("--cost-aware", action="store_true", help="show the agent each skill's price and each call's cost")
    parser.add_argument("--no-images", action="store_true", help="send the agent no images; perception still reads them")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.videos = args.videos or ("robot" if config.agent(args.agent).agent == "model" else "none")
    root = args.output or Path("results") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    episodes = [(home, task, robot, int(trial), root / home / task / robot / f"trial{int(trial)}") for home, task, robot, trial in args.episode]
    unknown = {robot for _, _, robot, _, _ in episodes} - set(config.robots())
    if unknown:
        parser.error(f"unknown robots: {', '.join(sorted(unknown))}")
    taken = [str(output) for *_, output in episodes if output.exists()]
    if taken or len({output for *_, output in episodes}) < len(episodes):
        parser.error(f"episodes need outputs of their own: {', '.join(taken) or 'an episode is listed twice'}")
    if args.preflight:
        raise SystemExit(0 if all([episode(args, *spec) for spec in episodes]) else 1)
    from homeloop.sim.app import close

    status = 1
    try:
        status = 0 if all([episode(args, *spec) for spec in episodes]) else 1
    finally:
        close(status)


def episode(args, home, task, robot, trial, output):
    records = Records(output)
    try:
        with records.console():
            return run(args, home, task, robot, trial, records, output)
    finally:
        if not args.preflight:
            from homeloop.sim.app import log

            (output / "isaac.log").write_bytes(log.read())
        records.manifest()


def run(args, home, task, robot, trial, records, output):
    start = monotonic()
    agent = None
    result = None
    termination = "infrastructure_error"
    try:
        records.write("run.json", {"schema_version": 2, "episode_id": records.episode_id,
                                   "started_at": records.stamp()["wall_time"], "home": home, "task": task,
                                   "robot": robot, "agent": args.agent, "seed": args.seed, "trial": trial,
                                   "videos": args.videos, "withheld": args.withhold, "cost_aware": args.cost_aware,
                                   "no_images": args.no_images, "preflight": args.preflight, **capture(records)})
        records.event("episode_started")
        config.resolve(home, task, robot, args.seed)
        agent = agents.build(args.agent, task, records, args.cost_aware, args.no_images)
        if args.preflight:
            termination = "preflight"
            print(f"Configuration and credentials are ready. Output: {output}", flush=True)
            return True
        from homeloop.episode import run_episode

        result = run_episode(home, task, robot, agent, seed=args.seed, vms_port=args.vms, withheld=args.withhold,
                             records=records, videos=output / "videos" if args.videos != "none" else None, video_cameras=args.videos)
        reason = result["stop_reason"]
        termination = {"completed": "model_done" if hasattr(agent, "conversation") else "agent_done",
                       "horizon": "timeout", "request_limit": "step_limit"}.get(reason, reason)
        print(json.dumps({key: value for key, value in result.items() if key != "call_log"}, indent=2), flush=True)
        print(f"Episode records: {output}", flush=True)
        return True
    except (Exception, KeyboardInterrupt) as error:
        termination = "interrupted" if isinstance(error, KeyboardInterrupt) else "infrastructure_error"
        result = {"valid": False, "error_type": type(error).__name__, "error": str(error)}
        if isinstance(error, ProviderError):
            termination = "api_error"
            result.update(error_type=error.error_type, status=error.status_code, code=error.code,
                          provider_request_id=error.request_id)
        elif isinstance(error, Inapplicable):
            termination = "inapplicable"
        else:
            (output / "error.txt").write_text(traceback.format_exc())
        evaluation = output / "evaluation.json"
        if evaluation.exists():
            result["checks_at_stop"] = json.loads(evaluation.read_text())["checks"]
        result["stop_reason"] = termination
        print(json.dumps(result, indent=2), flush=True)
        if isinstance(error, KeyboardInterrupt):
            raise
        return False
    finally:
        if result is not None:
            result.update(wall_seconds=monotonic() - start, termination_reason=termination)
            records.write("result.json", result)
        records.event("episode_terminated", reason=termination)
        records.write("termination.json", {**records.stamp(), "reason": termination})
        if agent is not None and hasattr(agent, "close"):
            agent.close()


if __name__ == "__main__":
    main()
