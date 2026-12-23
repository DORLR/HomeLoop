import math
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from itertools import count

from homeloop import applicability, checks, config
from homeloop.errors import EpisodeOver
from homeloop.records import fingerprint
from homeloop.skills import call_record, call_skill, describe_skills, granted_skills, quote
from homeloop.services.cameras import Cameras
from homeloop.services.clock import Clock
from homeloop.services.hub import Hub
from homeloop.services.messaging import Messaging
from homeloop.services.perception import Perception
from homeloop.services.robot import Robot
from homeloop.services.wearables import Wearables
from homeloop.sim.home import Home
from homeloop.sim.stage import new_stage
from homeloop.sim.recording import Recording
from homeloop.sim.telemetry import Detections, Frames, GroundTruth
from homeloop.vms import VMS

WAKE_WITHIN_S = 300


@dataclass(frozen=True)
class Episode:
    home: Home
    calls: list = field(default_factory=list)
    frames: dict = field(default_factory=dict)
    detections: dict = field(default_factory=dict)
    misses: list = field(default_factory=list)


class EventQueue:
    def __init__(self, home, records=None):
        self.home = home
        self.records = records
        self.events = []

    def push(self, event):
        self.events.append({"time": self.home.clock(), **event})
        if self.records:
            self.records.event("queued_event", event=self.events[-1])

    def listen(self, service, entity_class, key):
        def relay(entity, type, data):
            self.push({"service": service, "type": type, key: entity.id, **data})

        self.home.listeners.append((entity_class, relay))

    def drain(self):
        events, self.events = self.events, []
        return events

    def wait_for(self, wake_on, within_s):
        wanted = wake_on.model_dump(exclude_none=True)

        def matches(event):
            return wanted.items() <= event.items()

        if not self.home.advance(within_s, until=lambda: any(map(matches, self.events))):
            raise TimeoutError(f"no event matched {wanted} within {within_s} s")
        index = next(i for i, event in enumerate(self.events) if matches(event))
        return self.events.pop(index)


def build_services(world, messages, episode, event_queue):
    home = episode.home
    enrolled = {person.id: person.name for person in home.people() if person.name}
    return {
        "hub": Hub(home, event_queue),
        "cameras": Cameras(home, episode.frames),
        "robot": Robot(home, episode.frames, episode.detections),
        "perception": Perception(episode.frames, episode.detections, enrolled, episode.misses),
        "wearables": Wearables(home, event_queue),
        "messaging": Messaging(home, event_queue, world["contacts"], messages),
        "clock": Clock(home, event_queue),
    }


class Session:
    """A task or scenario on a fresh stage, with its skills and the one way to call them."""

    def __init__(self, world, task, records=None, budget=math.inf, withheld=()):
        self.world, self.task, self.records, self.budget = world, task, records, budget
        self.costs = config.load("costs")
        self.home = Home(world, new_stage())
        self.truth = None
        if records:
            records.sim_clock = lambda: self.home.time
            self.truth = GroundTruth(records, self.home, world)
            self.home.listeners.append((object, self.truth.notify))
            self.home.tracer = records.event
        self.episode = Episode(self.home, frames=Frames(records), detections=Detections(records))
        self.events = EventQueue(self.home, records)
        messages = task.messages if task else []
        self.skills = granted_skills(build_services(world, messages, self.episode, self.events), self.costs, withheld)
        self.monitor = None
        self.call_ids = count(1)

    def wake(self):
        wake_event = self.events.wait_for(self.task.wake_on, within_s=WAKE_WITHIN_S)
        if self.records:
            self.records.write("wake_event.json", wake_event)
        if self.truth:
            self.truth.checkpoint("wake")
        self.monitor = checks.Monitor(self.task.success_criteria, self.episode, self.records,
                                      self.truth.checkpoint if self.truth else None)
        return wake_event

    def observe(self):
        if self.monitor:
            self.monitor.observe(self.episode)

    def spent(self):
        return sum(call["cost"] for call in self.episode.calls)

    def limit(self, price=None):
        if (self.spent() >= self.budget) if price is None else (self.spent() + price > self.budget):
            raise EpisodeOver("budget")
        if self.home.time >= self.home.end_time - 1e-6:
            raise EpisodeOver("horizon")

    def act(self, skill_name, /, **args):
        records = self.records
        with records.scope(call_id=f"call{next(self.call_ids)}") if records else nullcontext():
            if records:
                records.event("action_started", family=skill_name.split(".")[0], skill=skill_name, arguments=args)
            try:
                self.limit(quote(self.skills, self.costs, skill_name, args))
            except EpisodeOver as error:
                if records:
                    records.event("action_blocked", reason=str(error), executed=False)
                raise
            try:
                result = call_skill(self.skills, self.costs, self.events, skill_name, args, records)
            except BaseException as error:
                if records:
                    records.event("action_failed", error_type=type(error).__name__, error=str(error))
                self.observe()
                raise
            else:
                record = call_record(self.home.time, skill_name, args, result)
                self.episode.calls.append(record)
                self.observe()
                if records:
                    records.append("calls.jsonl", record)
                    records.event("action_completed", success=result.error is None)
                print(f"{self.home.time:.1f}s {skill_name} {args}" + (f" -> {result.error}" if result.error else ""), flush=True)
            finally:
                if self.truth:
                    self.truth.checkpoint("action")
            self.limit()
            return result


def run_episode(home_name, task_name, robot, agent, records, videos=None, video_cameras="all", seed=0, vms_port=None, withheld=()):
    world, task = config.resolve(home_name, task_name, robot, seed)
    records.write("world.json", world)
    records.write("task.json", task.model_dump())
    unchecked = applicability.check(world, task)
    session = Session(world, task, records, task.budget, withheld)
    home = session.home
    with ExitStack() as cleanup:
        cleanup.callback(home.close)
        cleanup.callback(lambda: session.truth.checkpoint("final"))
        recording = None
        if videos:
            feeds = home.open_feeds("record") if video_cameras == "all" else {"robot": home.robot.open_feeds("record")}
            recording = Recording(feeds, videos)
            cleanup.callback(recording.close)
            home.observers.append(recording.observe)
        if vms_port:
            watcher = VMS(home.open_feeds, vms_port)
            cleanup.callback(watcher.close)
            home.observers.append(watcher.observe)
        descriptions = describe_skills(session.skills, session.costs)
        cleanup.callback(lambda: records.write("misses.json", session.episode.misses))
        records.write("skills.json", {"skills": descriptions, "tool_schema_version": fingerprint(descriptions)})
        wake_event = session.wake()
        wake_time = home.time
        home.end_time = wake_time + task.horizon_s

        def save_evaluation():
            session.monitor.observe(session.episode)
            records.write("evaluation.json", {"checks": session.monitor.results, "success": session.monitor.success})

        cleanup.callback(save_evaluation)
        try:
            reason = agent.run(home, wake_event, descriptions, session.act) or "completed"
        except EpisodeOver as error:
            reason = str(error)
        stopped = home.time
        if task.scored == "at_horizon":
            if recording:
                home.observers.remove(recording.observe)
            home.advance(home.end_time - home.time)
        monitor = session.monitor
        return {"success": monitor.success, "checks": monitor.results, "unchecked": unchecked, "valid": True, "stop_reason": reason,
                "cost": session.spent(), "sim_seconds": stopped - wake_time, "call_log": session.episode.calls}
