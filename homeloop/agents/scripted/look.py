from math import atan2, degrees, hypot, radians, tan

from homeloop.contracts import DETECTOR_JOINTS
from homeloop.services.perception import MIN_VISIBLE

VIEW_M = 1.0
# Shorter than this the body stays where it is
STEP_M = 0.05
# Closer to square than this and moving gains nothing
SQUARE_DEG = 3.0
# What a parcel is set down on: a top the robot looks down onto, and not a seat or a worktop
TOPS = {"coffee_table", "side_table", "table", "dining_table", "desk",
        "media_console", "console", "sideboard", "dresser"}


def seen(act, home, id, skill, wanted=lambda detection: True):
    """Go to the room a thing is in, light it and look at it."""
    room = room_for(home, id)
    act("robot.navigate_to", target=room)
    lights_on(act, room)
    return spotted(act, home, id, skill, wanted)


def look_at(act, home, id):
    """Walk to where a thing can be made out and frame it."""
    walk(act, home, in_sight(home, id))
    return framed(act, home, id)


def framed(act, home, id):
    """Face a thing with the camera no nearer than VIEW_M, then stand where the tilt the camera reaches points at it."""
    ahead, eye = home.robot.eye()
    distance = sighted(act, home, id, ahead)
    if distance < VIEW_M:
        distance = stand_at(act, home, id, ahead, distance, VIEW_M)
    drop = eye - where(home, id)[2]
    wanted = degrees(atan2(drop, distance))
    reached = act("robot.look", degrees=wanted).data["degrees"]
    square = drop / tan(radians(reached)) if reached else 0.0
    if abs(reached - wanted) > SQUARE_DEG and square > 0:
        stand_at(act, home, id, ahead, distance, square)
    return act("robot.capture").data


def spotted(act, home, id, skill, wanted=lambda detection: True, look=look_at):
    """Look at a thing and recognise it; not seeing it where it is means the simulator is broken."""
    view = look(act, home, id)
    found = aimed_at(view, act(skill, image=view["image"].id).data["detections"], wanted)
    if not found:
        raise LookupError(f"looked at {id} from the {home.room_of(home.robot)} and did not see it")
    return found


def stand_at(act, home, id, ahead, distance, wanted_m):
    """Walk to where the view wants the camera, ignoring a step too small for the body to take."""
    if abs(wanted_m - distance) < STEP_M:
        return distance
    act("robot.move", metres=distance - wanted_m)
    return sighted(act, home, id, ahead)


def sighted(act, home, id, ahead):
    """Face a thing and report how far the camera, which sits ahead of the body, stands from it."""
    return face(act, home, id) - ahead


def face(act, home, id):
    return turn_to(act, home, where(home, id))


def turn_to(act, home, point):
    robot = home.robot
    dx, dy = point[0] - robot.at[0], point[1] - robot.at[1]
    act("robot.turn", degrees=(degrees(atan2(dy, dx)) - robot.yaw_deg + 180) % 360 - 180)
    return hypot(dx, dy)


def in_sight(home, id):
    """The place in the thing's room nearest it from which recognition can make it out, no nearer than VIEW_M where one is,
    or where the robot stands when nowhere is."""
    robot, target = home.robot, tuple(where(home, id))
    (ahead, eye), obstructions, points = robot.eye(), home.obstructions(home.entities[id]), sights(home, id)
    navigation = home.occupancy(robot)
    reachable = navigation.region(navigation.cell(robot.at))
    spots = sorted((navigation.point(cell) for cell in home.cells_in(room_for(home, id)) & reachable if not navigation.turning[cell]),
                   key=lambda spot: (hypot(spot[0] - target[0], spot[1] - target[1]) - ahead < VIEW_M, hypot(spot[0] - target[0], spot[1] - target[1])))
    return next((spot for spot in spots if made_out((*camera_at(spot, target, ahead), eye), points, obstructions)), tuple(robot.at[:2]))


def camera_at(spot, target, ahead):
    """Where the camera stands when the body at a spot faces a target."""
    distance = hypot(target[0] - spot[0], target[1] - spot[1])
    return tuple(spot[i] + (target[i] - spot[i]) * ahead / distance for i in range(2)) if distance else spot


def sights(home, id):
    """The points recognition counts, the one it cannot do without first: a person's joints from the head, or a thing's middle."""
    entity = home.entities[id]
    if entity not in home.people():
        return [tuple(where(home, id))]
    joints = entity.joints()
    return [tuple(joints[name]) for name in DETECTOR_JOINTS]


def made_out(eye, points, obstructions):
    """Whether the first point and MIN_VISIBLE of them all show; a box holding a point is what it rests in, not what hides it."""
    shown = [not any(box.crossed(eye, point) and not box.holds(point) for box in obstructions) for point in points]
    return shown[0] and sum(shown) >= MIN_VISIBLE * len(shown)


def walk(act, home, spot):
    """Follow the planner's route to a spot a straight leg at a time."""
    for waypoint in home.occupancy(home.robot).path(home.robot.at, spot) if spot != tuple(home.robot.at[:2]) else []:
        act("robot.move", metres=turn_to(act, home, waypoint))


def set_down(home, id):
    """The nearest thing indoors with room on top to set a thing on: a task that asks only for it indoors takes any of them."""
    thing, point = home.entities[id], where(home, id)
    half = home.footprint(thing, thing.yaw_deg)
    tops = [entity for entity in home.entities.values()
            if getattr(entity, "label", None) in TOPS and home.indoors(entity.at) and has_room(home, entity, half)
            and home.receptacle(entity).GetMax()[2] < home.robot.eye()[1]]
    return min(tops, key=lambda top: hypot(top.at[0] - point[0], top.at[1] - point[1]))


def has_room(home, top, half):
    """Whether a thing lies on the top itself, not on something already standing there."""
    surface = home.receptacle(top)
    spot = home.laid_on(surface, half, surface.GetMidpoint())
    return spot is not None and spot[2] <= surface.GetMax()[2]


def room_for(home, id):
    """A door or window has its middle inside its wall, and its `at` is the point it opens into."""
    entity = home.entities[id]
    return home.room_of(entity) if getattr(entity, "wall", None) else home.room_at(where(home, id))


def where(home, id):
    """A person's head, which recognition needs in view, or the middle of anything else."""
    entity = home.entities[id]
    return entity.joints()["Head"] if entity in home.people() else home.bounds(entity).GetMidpoint()


def lights_on(act, room):
    lit(act, room, True)


def lights_off(act, room):
    lit(act, room, False)


def lit(act, room, on):
    """Light a room or put it out: a bulb takes its power from its switch, so the switch goes on first and off last."""
    devices = [device for device in act("hub.list_devices").data["devices"] if device["room"] == room]
    switches = [device["id"] for device in devices if device["kind"] == "smart_light_switch"]
    bulbs = [device["id"] for device in devices if device["kind"] == "smart_light"]
    for id in switches + bulbs if on else bulbs + switches:
        act("hub.set_state", device=id, state={"on": on})


def aimed_at(view, detections, wanted):
    """Of the things that fit, the one nearest the middle of the frame, which is the way the body faced."""
    matches = [detection for detection in detections if wanted(detection)]
    return min(matches, key=lambda detection: off_centre(detection["box"], view["width"], view["height"]))["id"] if matches else None


def off_centre(box, width, height):
    return hypot((box[0] + box[2]) / 2 - width / 2, (box[1] + box[3]) / 2 - height / 2)


def labelled(label):
    return lambda detection: detection["label"] == label


def lying(detection):
    return detection["posture"] == "lying"


def identified(person_id, posture=None):
    return lambda detection: detection.get("person_id") == person_id and (posture is None or detection["posture"] == posture)
