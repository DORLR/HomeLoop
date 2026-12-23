from math import atan2, degrees, hypot

from pxr import Usd

from homeloop import checks, config
from homeloop.contracts import CARRY, FILL
from homeloop.errors import Inapplicable
from homeloop.sim.entities.furniture import Furniture
from homeloop.sim.home import Home

NO_GRIP = "no grasp on it fits these hands"
NO_ROOM = "nothing goes inside it"


def check(world, task):
    home = Home(world, Usd.Stage.CreateInMemory())
    refusal, unchecked = judge(home, task.success_criteria, at_rest(world))
    if refusal:
        raise Inapplicable(f"this robot cannot {refusal}")
    return unchecked


def at_rest(world):
    entities = world["entities"]
    people = {id for id, fields in entities.items() if fields["class"] == config.PERSON}

    def in_someones_hands(fields):
        placed = fields.get("at")
        return isinstance(placed, str) and placed in people

    return {id for id, fields in entities.items() if not in_someones_hands(fields)}


def judge(home, criteria, resting):
    unchecked = {}
    for name, needs in checks.needs(criteria).items():
        for need in needs:
            entity = home.entities[need.id]
            if need.verb == FILL and not fillable(home, entity):
                return f"{need}: {NO_ROOM}", unchecked
            if need.verb != CARRY:
                unchecked.setdefault(name, []).append(str(need))
            elif need.id in resting:
                if refusal := cannot_carry(home, entity):
                    return f"{need}: {refusal}", unchecked
            elif home.robot.hold_for(entity) is None:
                return f"{need}: {NO_GRIP}", unchecked
            else:
                unchecked.setdefault(name, []).append(f"reach {need.id} where its holder offers it")
    return None, unchecked


def fillable(home, entity):
    """Whether the thing, or any part of it, has anywhere inside. A door that shuts on a solid block takes nothing."""
    return bool(home.cavities(entity))


def cannot_carry(home, entity):
    body = home.robot
    hold = body.hold_for(entity)
    if hold is None:
        return NO_GRIP
    room = home.room_of(entity)
    reachable = home.cells_in(room) & home.navigation.region(home.navigation.cell(body.at))
    if not reachable:
        return f"no way into the {room} at this size"
    front = entity.front() if isinstance(entity, Furniture) else None
    point = entity.body().face(front) if front else entity.at
    navigation = home.layout(body)
    spots = [spot for _, spot in navigation.standing(point, body.stand_off_m, reachable, body.at[:2], front)]
    if not spots:
        return "no place to stand within reach of it"
    spot = min(spots, key=lambda spot: hypot(spot[0] - point[0], spot[1] - point[1]))
    heading = atan2(point[1] - spot[1], point[0] - spot[0])
    return body.grasp_failure(entity, hold, [spot, *navigation.shuffles(spot, heading)], degrees(heading))
