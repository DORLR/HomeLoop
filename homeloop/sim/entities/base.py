import re

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import TypedDict


class Entity:
    def __init__(self, id, at=None, yaw_deg=0.0, tilt_deg=0.0):
        self.id = id
        self.at = at
        self.prim = None
        self.yaw_deg = yaw_deg
        self.tilt_deg = tilt_deg

    @property
    def kind(self):
        return re.sub(r"(?<!^)(?=[A-Z])", "_", self.__class__.__name__).lower()

    def spawn(self, home):
        pass

    def step(self, home, dt):
        pass

    def close(self):
        pass

    def holds(self, opening):
        return False

    def edit(self, **fields):
        for field, value in fields.items():
            if not hasattr(self, field):
                raise AttributeError(f"{self.id} has no field {field!r}")
            setattr(self, field, value)

    def notify(self, home, type, **data):
        home.notify(self, type, **data)


@with_config(ConfigDict(extra="forbid"))
class Changes(TypedDict, total=False):
    pass


class Device(Entity):
    accepts = Changes
    unavailable = None

    def set_state(self, changes):
        for field, value in TypeAdapter(self.accepts).validate_python(changes).items():
            setattr(self, field, value)


class Wearable(Entity):
    def __init__(self, worn_by, **fields):
        super().__init__(**fields)
        self.worn_by = worn_by


class Sensor:
    def __init__(self, fault=None, **fields):
        super().__init__(**fields)
        self.fault = fault

    def inputs(self, home):
        return {**self.sense(home), **(self.fault or {})}
