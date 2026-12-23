import inspect
from functools import partial
from typing import Annotated, Any

from pydantic import AfterValidator, TypeAdapter

from homeloop.contracts import Carried, Changed, Citations, Container, Handed, Seen, Surface
from homeloop.services.perception import visible

Block = Annotated[dict[str, Any], AfterValidator(lambda block, info: parse(block, info.context))]
Forbidden = Annotated[dict[str, Any], AfterValidator(lambda block, info: parse(block, info.context.ids_only()))]
Criterion = Annotated[dict[str, Any], AfterValidator(lambda block, info: as_written(block, info.context))]


class Monitor:
    def __init__(self, criteria, episode, records=None, on_change=None):
        self.requirements = {name: parse(block, Citations()) for name, block in criteria.items()}
        self.records, self.on_change = records, on_change
        self.results = None
        self.observe(episode)
        episode.home.observers.append(lambda home: self.observe(episode))

    def observe(self, episode):
        previous = self.results
        self.results = {name: holds(checks, episode) for name, checks in self.requirements.items()}
        self.success = all(self.results.values())
        if self.records and self.results != previous:
            self.records.append("checks.jsonl", {"checks": self.results, "success": self.success})
            if self.on_change:
                self.on_change("predicate_change")


class Not:
    def __init__(self, checks: Forbidden):
        self.checks = checks

    def __call__(self, episode):
        return not holds(self.checks, episode)


class AnyOf:
    def __init__(self, options: list[Forbidden]):
        self.options = options

    def __call__(self, episode):
        return any([holds(checks, episode) for checks in self.options])


class Ever:
    def __init__(self, checks: Block):
        self.checks = checks
        self.held = False

    def __call__(self, episode):
        self.held = holds(self.checks, episode) or self.held
        return self.held


class Always:
    def __init__(self, checks: Block):
        self.checks = checks
        self.held = True

    def __call__(self, episode):
        self.held = holds(self.checks, episode) and self.held
        return self.held


class Captured:
    def __init__(self, entities: list[Seen]):
        self.entities = set(entities)
        self.looked_at = set()
        self.shown = set()

    def __call__(self, episode):
        for image, frame in episode.frames.items():
            if image not in self.looked_at:
                self.looked_at.add(image)
                self.shown |= {annotation.entity for annotation in frame.annotations if visible(frame, annotation)}
        return self.entities <= self.shown


def needs(criteria):
    found = {}
    for name, block in criteria.items():
        citations = Citations()
        parse(block, citations)
        found[name] = citations.needs
    return found


def as_written(block, citations):
    parse(block, citations)
    return block


def parse(block, citations):
    return {name: parse_check(name, expected, citations) for name, expected in block.items()}


def parse_check(name, expected, citations):
    check = CHECKS[name]
    expects = next(iter(inspect.signature(check).parameters.values())).annotation
    value = TypeAdapter(expects).validate_python(expected, context=citations)
    return check(value) if isinstance(check, type) else partial(check, value)


def holds(checks, episode):
    # every check runs at every observation, so ever and always see each one
    return all([check(episode) for check in checks.values()])


def state(expected: dict[Changed, dict[str, Any]], episode):
    return all(fields.items() <= episode.home.entities[id].state().items() for id, fields in expected.items())


def equals(expected: dict[Changed, dict[str, Any]], episode):
    return all(actual == value for actual, value in attributes(expected, episode))


def at_most(expected: dict[Changed, dict[str, float]], episode):
    return all(actual <= value for actual, value in attributes(expected, episode))


def at_least(expected: dict[Changed, dict[str, float]], episode):
    return all(actual >= value for actual, value in attributes(expected, episode))


def attributes(expected, episode):
    return [(getattr(episode.home.entities[id], field), value) for id, fields in expected.items() for field, value in fields.items()]


def on(expected: dict[Carried, Surface], episode):
    home = episode.home
    return all(home.resting(home.entities[id], home.receptacle(home.entities[surface])) for id, surface in expected.items())


def in_(expected: dict[Carried, Container], episode):
    home = episode.home
    return all(home.contained(home.entities[id], home.entities[container]) for id, container in expected.items())


def indoors(entities: list[Carried], episode):
    home = episode.home
    return all(home.indoors(home.entities[entity].at) for entity in entities)


def holding(entity: Carried | None, episode):
    return episode.home.robot.holding == entity


def within_reach(expected: dict[Carried, Handed], episode):
    home = episode.home
    return all(home.entities[reacher].reaches(home.bounds(home.entities[item]).GetMidpoint()) for item, reacher in expected.items())


def messaged(contacts: list[str], episode):
    return all(any(succeeded(call, "messaging.send") and call["args"]["contact"] == contact for call in episode.calls) for contact in contacts)


def succeeded(call, skill):
    return call["skill"] == skill and call["error"] is None


CHECKS = {
    "not": Not,
    "any": AnyOf,
    "ever": Ever,
    "always": Always,
    "state": state,
    "equals": equals,
    "at_most": at_most,
    "at_least": at_least,
    "captured": Captured,
    "on": on,
    "in": in_,
    "indoors": indoors,
    "holding": holding,
    "within_reach": within_reach,
    "messaged": messaged,
}
