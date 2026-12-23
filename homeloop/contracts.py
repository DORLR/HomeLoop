from dataclasses import dataclass
from typing import Annotated

from pydantic import AfterValidator

# The joints a person detector counts, the head first
DETECTOR_JOINTS = ("Head", *(f"{side}_{part}" for side in "LR" for part in ("Upperarm", "Forearm", "Hand", "Thigh", "Calf", "Foot")))


@dataclass(frozen=True)
class Need:
    verb: str
    id: str

    def __str__(self):
        return f"{self.verb} {self.id}"


class Citations:
    def __init__(self, ids=None):
        self.ids = set() if ids is None else ids
        self.needs = []

    def cite(self, id):
        self.ids.add(id)

    def need(self, need):
        if need not in self.needs:
            self.needs.append(need)

    def ids_only(self):
        return Citations(self.ids)


def cite(id, info):
    info.context.cite(id)
    return id


def needed(verb):
    def cite_need(id, info):
        info.context.need(Need(verb, id))
        return id

    return cite_need


CARRY = "carry"
FILL = "put something in"

Id = Annotated[str, AfterValidator(cite)]
Carried = Annotated[Id, AfterValidator(needed(CARRY))]
Surface = Annotated[Id, AfterValidator(needed("put something on"))]
Container = Annotated[Id, AfterValidator(needed(FILL))]
Handed = Annotated[Id, AfterValidator(needed("hand something to"))]
Seen = Annotated[Id, AfterValidator(needed("see"))]
Changed = Annotated[Id, AfterValidator(needed("change"))]


@dataclass(frozen=True)
class Image:
    id: str
    data: bytes
    media_type: str = "image/png"


@dataclass(frozen=True)
class Result:
    data: dict
    error: str | None
    cost: float
    events: list[dict]


@dataclass(frozen=True)
class Skill:
    description: str
    parameters: dict
    cost: float | dict
