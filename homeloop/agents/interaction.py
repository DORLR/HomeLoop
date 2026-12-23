import json
import math
from dataclasses import dataclass


class BadReply(ValueError):
    pass


@dataclass(frozen=True)
class Call:
    id: str | None
    name: str
    arguments: dict | str


@dataclass(frozen=True)
class Reply:
    text: str = ""
    calls: tuple[Call, ...] = ()
    stop: str = "completed"
    thought: str = ""


@dataclass(frozen=True)
class Finish:
    text: str


@dataclass(frozen=True)
class Observation:
    text: str
    images: tuple = ()
    call_id: str | None = None
    error: bool = False


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BadReply(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def invalid_number(value):
    raise BadReply(f"invalid JSON number {value}")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        invalid_number(value)
    return number


def read_json(text):
    try:
        return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_number, parse_float=finite_float)
    except (ValueError, TypeError) as error:
        raise BadReply(str(error)) from error


class Interaction:
    def __init__(self, settings, skills):
        self.settings = settings
        self.names = {name.replace(".", "_"): name for name in sorted(skills)}
        if len(self.names) != len(skills):
            raise ValueError("tool names collide after provider encoding")
        self.catalogue = [{"name": alias, "description": skills[name].description,
                           "parameters": skills[name].parameters} for alias, name in self.names.items()]
        self.native_tools = self.catalogue

    def prompt_schemas(self):
        if not self.settings.schema_in_prompt:
            return ""
        return json.dumps(self.catalogue, indent=2, sort_keys=True)

    def decode(self, reply):
        if len(reply.calls) > 1:
            raise BadReply("request exactly one tool call at a time; none of these calls executed")
        if not reply.calls:
            if not reply.text.strip():
                raise BadReply("reply with one tool call or a final text summary")
            return Finish(reply.text)
        call = reply.calls[0]
        args = read_json(call.arguments) if isinstance(call.arguments, str) else call.arguments
        if not isinstance(args, dict):
            raise BadReply("tool arguments must be a JSON object")
        return Call(call.id, self.names.get(call.name, call.name), args)
