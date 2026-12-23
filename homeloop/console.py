import inspect
import json
from copy import deepcopy

import numpy as np
from ruamel.yaml.comments import CommentedMap

from homeloop import config
from homeloop.episode import Session
from homeloop.records import public
from homeloop.sim.app import app
from homeloop.vms import VMS


class Console(Session):
    def __init__(self, home_name, name, robot):
        if name in config.names("tasks"):
            world, task = config.resolve(home_name, name, robot)
        else:
            world, task = config.scenario(home_name, name, robot), None
        self.home_name = home_name
        self.scenario_name = task.scenario if task else name
        written = config.read("tasks", name) if task else None
        self.written = config.overlaid(config.read("scenarios", self.scenario_name), written)
        super().__init__(world, task)
        self.playing = False
        if task:
            show(self.wake())
        self.loaded = {id: fields_of(entity) for id, entity in self.home.entities.items()}


session = None
viewer = None
viewer_port = None


def load(home_name, name, robot):
    global session
    close_viewer()
    if session:
        session.home.close()
    session = Console(home_name, name, robot)
    open_viewer()


def vms(port=8080):
    global viewer_port
    close_viewer()
    viewer_port = port
    open_viewer()


def open_viewer():
    global viewer
    if session and viewer_port:
        viewer = VMS(session.home.open_feeds, viewer_port)
        session.home.observers.append(viewer.observe)
        print(f"vms on port {viewer_port}", flush=True)


def close_viewer():
    global viewer
    if viewer:
        session.home.observers.remove(viewer.observe)
        viewer.close()
        viewer = None


def call(skill_name, **args):
    result = session.act(skill_name, **args)
    show(result)
    return result


def edit(id, **fields):
    session.home.edit({id: fields})


def play():
    session.playing = True


def pause():
    session.playing = False


def step(seconds):
    session.home.advance(seconds)


def events():
    show(session.events.drain())


def check():
    print(session.monitor.success, flush=True)


def save(name):
    if name in config.names("scenarios"):
        raise FileExistsError(f"a scenario named {name!r} exists")
    scenario = deepcopy(session.written)
    catalog = config.load("catalog")
    home_entities = config.read("homes", session.home_name)["entities"]
    moved = []
    for id, entity in session.home.entities.items():
        now = fields_of(entity)
        changed = {field: value for field, value in now.items() if value != session.loaded[id][field]}
        if changed.keys() & {"at", "yaw_deg"}:
            moved.append(id)
            changed |= {"at": now["at"], "yaw_deg": now["yaw_deg"]}
        if not changed:
            continue
        entry = scenario["entities"].setdefault(id, flow({}))
        entry.update(changed)
        if id in home_entities and "type" not in entry:
            authored = {**defaults(entity), **config.with_type(catalog, home_entities[id])}
            for field in [field for field, value in entry.items() if plain(authored[field]) == value]:
                del entry[field]
            if not entry:
                del scenario["entities"][id]
    path = config.find("scenarios", session.scenario_name).parent / f"{name}.yaml"
    config.yaml.dump(scenario, path)
    print(f"saved {path}; placed at coordinates of this home: {moved}", flush=True)


def tick():
    if session and session.playing:
        session.home.step()
    else:
        app.update()
        if viewer:
            viewer.observe(session.home)


def on(device):
    return call("hub.set_state", device=device, state={"on": True})


def off(device):
    return call("hub.set_state", device=device, state={"on": False})


def lock(device):
    return call("hub.set_state", device=device, state={"locked": True})


def unlock(device):
    return call("hub.set_state", device=device, state={"locked": False})


def collapse(person):
    edit(person, activity="collapse")


def cutaway(on=True):
    for path in ("/World/ceilings", "/World/roofs"):
        session.home.stage.GetPrimAtPath(path).SetActive(not on)


def fields_of(entity):
    return {name: plain(getattr(entity, name)) for name in parameters(entity)}


def defaults(entity):
    empty = inspect.Parameter.empty
    return {name: parameter.default for name, parameter in parameters(entity).items() if parameter.default is not empty}


def parameters(entity):
    return {
        name: parameter
        for cls in reversed(type(entity).__mro__[:-1])
        if "__init__" in vars(cls)
        for name, parameter in inspect.signature(cls.__init__).parameters.items()
        if parameter.kind is parameter.POSITIONAL_OR_KEYWORD and name not in ("self", "id")
    }


def plain(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 3)
    return value


def flow(fields):
    mapping = CommentedMap(fields)
    mapping.fa.set_flow_style()
    return mapping


def show(value):
    print(json.dumps(public(value), indent=2), flush=True)
