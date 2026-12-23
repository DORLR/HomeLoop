from copy import deepcopy
from functools import cache
from pathlib import Path
from random import Random
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, with_config

from ruamel.yaml import YAML
from typing_extensions import TypedDict

from homeloop.checks import Criterion
from homeloop.contracts import Citations, Id
from homeloop.errors import Inapplicable

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PERSON = "people.person.Person"
yaml = YAML()
yaml.preserve_quotes = True


@cache
def load(name):
    """The named file, plus every file in a folder of that name: one generated file per asset source.

    Read once per process, since twenty thousand catalog entries take ten seconds to parse and
    every episode asks for them. Callers read the result and copy what they keep.
    """
    merged = yaml.load(CONFIGS / f"{name}.yaml")
    for path in sorted((CONFIGS / name).glob("*.yaml")):
        merged.update(yaml.load(path))
    return merged


def names(kind):
    return {path.stem for path in (CONFIGS / kind).glob("**/*.yaml")}


def find(kind, name):
    paths = list((CONFIGS / kind).glob(f"**/{name}.yaml"))
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one of {kind} named {name!r}, found {len(paths)}")
    return paths[0]


def read(kind, name):
    return yaml.load(find(kind, name))


def family(kind, name):
    return find(kind, name).parent.name


# Catalog keys the asset pipeline records and an entity does not take
OFFLINE = ("licence", "size_m", "powered", "pourable", "opens", "holds")


def with_type(catalog, fields):
    fields = dict(fields)
    base = {key: deepcopy(value) for key, value in catalog[fields.pop("type")].items() if key not in OFFLINE}
    entity = {**base, **fields}
    if "wearing" in base and "wearing" in fields:
        entity["wearing"] = {**base["wearing"], **fields["wearing"]}
    return entity


def overlaid(scenario, task):
    if task is None:
        return scenario
    for id, fields in task.get("entities", {}).items():
        if id in scenario["entities"] and "type" not in fields:
            scenario["entities"][id].update(fields)
        else:
            scenario["entities"][id] = fields
    scenario["timeline"] = [*scenario.get("timeline", []), *task.get("timeline", [])]
    return scenario


def check_references(entities, contacts, timeline):
    people = {id for id, fields in entities.items() if fields["class"] == PERSON}
    for id, fields in entities.items():
        if "worn_by" in fields and fields["worn_by"] not in people:
            raise ValueError(f"wearable {id!r} is worn by missing person {fields['worn_by']!r}")
    for id, contact in contacts.items():
        if "person" in contact and contact["person"] not in people:
            raise ValueError(f"contact {id!r} refers to missing person {contact['person']!r}")
    for entry in timeline:
        for id, changes in entry["set"].items():
            if id not in entities:
                raise ValueError(f"timeline refers to missing entity {id!r}")
            if id in people and changes.keys() & {"name", "role", "asset", "wearing"}:
                raise ValueError(f"person {id!r}: name, role, asset, and wearing are fixed for the episode")
            if "worn_by" in changes and changes["worn_by"] not in people:
                raise ValueError(f"wearable {id!r} is worn by missing person {changes['worn_by']!r}")


def chosen(value, rng):
    if isinstance(value, dict) and value.keys() == {"choice"}:
        return chosen(rng.choice(value["choice"]), rng)
    if isinstance(value, dict):
        return {key: chosen(item, rng) for key, item in value.items()}
    if isinstance(value, list):
        return [chosen(item, rng) for item in value]
    return value


Place = Id | list[float] | dict[Literal["in", "on"], Id]


class Activity(BaseModel, extra="allow"):
    goal: Place | None = None
    on: Id | None = None
    door: Id | None = None
    parcel: Id | None = None
    doorbell: Id | None = None


class Fields(BaseModel, extra="allow"):
    at: Place | None = None
    activity: Activity | str | None = None
    worn_by: Id | None = None
    source: Id | None = None
    fuel: Id | None = None
    heats: Id | None = None
    appliance: Id | None = None
    plant: Id | None = None
    window: Id | None = None
    door: Id | None = None
    opening: Id | None = None
    wall: Id | None = None
    switch: Id | None = None
    pressing: Id | None = None
    rooms: list[Id] = []
    powers: list[Id] = []
    supplies: list[Id] = []


class Contact(BaseModel, extra="allow"):
    person: Id | None = None


class Entry(BaseModel, extra="forbid"):
    at_s: float = Field(ge=0, allow_inf_nan=False)
    for_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    set: dict[Id, Fields]


Message = with_config(ConfigDict(extra="forbid"))(TypedDict("Message", {"at_s": float, "from": str, "text": str}))


class Scenario(BaseModel):
    entities: dict[Id, Fields | None]
    contacts: dict[str, Contact]
    timeline: list[Entry] = []


class WakeOn(BaseModel, extra="allow"):
    device: Id | None = None
    wearable: Id | None = None


class Task(BaseModel, extra="forbid"):
    scenario: str
    entities: dict[Id, Fields] = {}
    timeline: list[Entry] = []
    messages: list[Message] = []
    wake_on: WakeOn
    horizon_s: float = Field(gt=0, allow_inf_nan=False)
    budget: float = Field(gt=0, allow_inf_nan=False)
    scored: Literal["when_stopped", "at_horizon"] = "when_stopped"
    success_criteria: dict[str, Criterion]


Point = Annotated[list[float], Field(min_length=2, max_length=2)]
Colour = Annotated[list[float], Field(min_length=3, max_length=3)]


class Wall(BaseModel, extra="forbid"):
    start: Point = Field(alias="from")
    to: Point
    thickness: float = Field(gt=0)
    height: float = Field(gt=0)
    siding: str | None = None


class Room(BaseModel, extra="forbid"):
    outline: list[Point] = Field(min_length=3)
    holes: list[Annotated[list[Point], Field(min_length=3)]] = []
    floor: str
    tiles: str | None = None
    ceiling_m: float | None = Field(default=None, gt=0)
    shared: bool = False


class Roof(BaseModel, extra="forbid"):
    outline: list[Point] = Field(min_length=3)
    ridge: Literal["x", "y"]
    pitch_deg: float
    eave_m: float
    material: str
    siding: str


class Home(BaseModel, extra="forbid"):
    ground: str
    paint: Colour
    walls: dict[str, Wall]
    roofs: list[Roof]
    rooms: dict[str, Room]
    entities: dict[str, Fields]


def references(model, value):
    citations = Citations()
    model.model_validate(value, context=citations)
    return citations.ids


def defined(home):
    return {*home["rooms"], *home["walls"], *home["entities"]}


def robots():
    return sorted(name for name, entry in load("catalog").items() if "robot" in entry["class"].split(".")[:-2])


def scenario(home_name, scenario_name, robot, seed=0, task=None):
    catalog = load("catalog")
    rng = Random(seed)
    home = chosen(read("homes", home_name), rng)
    dangling = references(Home, home) - defined(home)
    if dangling:
        raise ValueError(f"home {home_name!r} refers to ids it does not define: {', '.join(sorted(dangling))}")
    home["entities"]["robot"] = {**home["entities"]["robot"], "type": robot}
    scenario = chosen(overlaid(read("scenarios", scenario_name), task), rng)
    added = {id for id, fields in scenario["entities"].items() if fields is not None and "type" in fields}
    absent = references(Scenario, scenario) - defined(home) - added
    if absent:
        raise Inapplicable(f"{scenario_name!r} needs ids {home_name!r} does not have: {', '.join(sorted(absent))}")
    entities = {id: with_type(catalog, fields) for id, fields in home["entities"].items()}
    for id, fields in scenario["entities"].items():
        if fields is None:
            del entities[id]
        elif "type" in fields:
            entities[id] = with_type(catalog, fields)
        else:
            entities[id].update(fields)
    check_references(entities, scenario["contacts"], scenario.get("timeline", []))
    return {
        "ground": home["ground"],
        "paint": home["paint"],
        "walls": home["walls"],
        "roofs": home["roofs"],
        "rooms": home["rooms"],
        "clock": scenario["clock"],
        "outdoor_c": scenario["outdoor_c"],
        "entities": entities,
        "timeline": scenario.get("timeline", []),
        "contacts": scenario["contacts"],
    }


def resolve(home_name, task_name, robot, seed=0):
    citations = Citations()
    written = read("tasks", task_name)
    task = Task.model_validate(written, context=citations)
    world = scenario(home_name, task.scenario, robot, seed, written)
    absent = citations.ids - defined(world)
    if absent:
        raise Inapplicable(f"{task_name!r} needs ids {home_name!r} does not have: {', '.join(sorted(absent))}")
    return world, task


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Capabilities(Settings):
    image_input: bool
    native_tools: bool


class ModelProfile(Settings):
    provider: Literal["openai", "anthropic", "openai_compatible", "gemini"]
    model: str = Field(min_length=1)
    capabilities: Capabilities
    base_url: str | None = None
    api_key_env: str | None = None


class NativeTools(Settings):
    mode: Literal["native"]
    schema_in_prompt: bool = False
    prompt: str = "prompts/protocols/native.md"


class Images(Settings):
    enabled: bool = True
    max_side: int = Field(default=1024, gt=0)
    encoding: Literal["png", "jpeg"] = "jpeg"  # a render carries no detail JPEG loses, and a router caps a request's bytes


class ModelAgent(Settings):
    agent: Literal["model"]
    model: str = Field(min_length=1)
    prompt: str = "prompts/home_assistant.md"
    tools: NativeTools
    images: Images = Field(default_factory=Images)
    cost_aware: bool = False
    max_requests: int = Field(default=80, gt=0)
    max_bad_replies: int = Field(default=3, gt=0)
    max_output_tokens: int = Field(default=4096, gt=0)
    timeout_s: float = Field(default=300, gt=0)
    max_retries: int = Field(default=2, ge=0)
    provider_options: dict = Field(default_factory=dict)


class BaselineAgent(Settings):
    agent: Literal["idle", "scripted"]


def agent(name):
    return TypeAdapter(ModelAgent | BaselineAgent).validate_python(load(f"agents/{name}"))


def model(name):
    return ModelProfile.model_validate(load(f"models/{name}"))
