from itertools import islice
from math import atan2, ceil, copysign, cos, degrees, hypot, radians, sin, sqrt

from homeloop.errors import SkillFailed
from homeloop.sim.entities.articulation import Articulated
from homeloop.sim.entities.devices.lights import LightSwitch
from homeloop.sim.entities.furniture import Furniture
from homeloop.sim.entities.objects import Container, Rigid
from homeloop.sim.entities.openings import Door
from homeloop.sim.entities.people.person import Person
from homeloop.sim.entities.plants import Plant
from homeloop.sim.entities.robot.mobile_manipulator import NO_FREE_HAND
from homeloop.sim.navigation import CELL_M, REPLAN_S
from homeloop.sim.stage import inside

SEEN_TOLERANCE_M = 0.15
HANDING_M = 0.8
HANDOFF_REACH_M = 2.0
# A door is worked from this near its leaf, shut or open, on either side: moving along with a swinging leaf is not modelled
BESIDE_M = 1.0
ENTER_M = 1.0
DRIVE_TIMEOUT_S = 300
ARM_TIMEOUT_S = 30
POUR_S = 3.0
PROBE_M = 0.05
REACH_TRIES = 12
TILT_STEP_DEG = 1.0


class Robot:
    def __init__(self, home, frames, detections):
        self.home = home
        self.frames = frames
        self.detections = detections
        self.body = home.robot

    def record(self, kind, **data):
        if self.home.tracer:
            self.home.tracer(kind, **data)

    def status(self) -> dict:
        """Report the room the robot is in, the label of what it holds, and its cameras."""
        held = self.body.held
        return {"room": self.home.room_of(self.body), "holding": held.label if held else None, "cameras": list(self.body.cameras)}

    def capture(self, camera: str | None = None) -> dict:
        """Capture an image from one of the robot's cameras: the one named, else the one it is looking through. Reports which camera that was and the frame's size, which is what the pixels of a detection's box are counted in."""
        if camera is not None and camera not in self.body.cameras:
            raise SkillFailed(f"no camera {camera!r}; this robot has {', '.join(self.body.cameras)}")
        camera = camera or self.body.viewing
        frame = self.body.capture(f"image{len(self.frames) + 1}", self.home.people(), camera)
        self.frames[frame.image.id] = frame
        height, width = frame.rgb.shape[:2]
        return {"image": frame.image, "camera": camera, "width": width, "height": height}

    def turn(self, degrees: float) -> dict:
        """Turn the robot in place. Positive degrees turn left."""
        self.body.turn_by(degrees)
        self.finish("the turn did not finish")
        return {}

    def look(self, degrees: float) -> dict:
        """Aim the robot's aimable camera this many degrees below horizontal, as far as it can without running into anything. Reports the tilt it reached."""
        clearance = self.body.cameras[self.body.aimed_camera].near_m
        clear = not self.home.touches(self.body.aimed_eye(), clearance)
        start, end = self.body.aim_deg(), self.body.look(degrees)
        steps = ceil(abs(end - start) / TILT_STEP_DEG)
        reached = start
        for step in range(1, steps + 1):
            tilt = start + (end - start) * step / steps
            self.body.look(tilt)
            if clear and self.home.touches(self.body.aimed_eye(), clearance):
                break
            reached = tilt
        self.body.look(reached)
        self.finish("the camera did not finish tilting")
        return {"degrees": round(reached)}

    def move(self, metres: float) -> dict:
        """Drive straight ahead, or backwards when metres is negative, without turning. Stops short of anything in the way and reports how far it went."""
        navigation = self.home.occupancy(self.body)
        heading = radians(self.body.yaw_deg)
        start = tuple(self.body.at[:2])
        self.body.step_to(self.clear_run(navigation, heading, metres))
        if not self.home.advance(DRIVE_TIMEOUT_S, until=lambda: self.body.idle):
            raise SkillFailed("did not arrive")
        gone = hypot(self.body.at[0] - start[0], self.body.at[1] - start[1])
        return {"metres": round(copysign(gone, metres), 2)}

    def clear_run(self, navigation, heading, metres):
        ahead = (cos(heading) * copysign(1.0, metres), sin(heading) * copysign(1.0, metres))
        reached, gone = tuple(self.body.at[:2]), 0.0
        while gone < abs(metres):
            gone = min(gone + PROBE_M, abs(metres))
            spot = (self.body.at[0] + ahead[0] * gone, self.body.at[1] + ahead[1] * gone)
            if not navigation.free(navigation.cell(spot)):
                break
            reached = spot
        return reached

    def scan(self) -> dict:
        """Turn a full circle, capturing as often as the camera's field of view needs to see all of it, and report the images in the order taken."""
        views = self.body.sweep()
        images = []
        for _ in range(views):
            images.append(self.capture()["image"])
            if views > 1:
                self.body.turn_by(360 / views)
                self.finish("the turn did not finish")
        return {"images": images}

    def navigate_to(self, target: str) -> dict:
        """Drive a little way into a room and face its far end, opening closed doors on the way. A locked door blocks the route."""
        if target not in self.home.rooms:
            raise SkillFailed(f"no room {target!r}")
        navigation, reachable = self.plan()
        goal = self.home.spot_in(target, reachable, navigation)
        if goal is None:
            raise SkillFailed(self.unreachable(target))
        self.drive(navigation, self.way_in(navigation, target, goal))
        # driving replans around whatever has moved, and the nearest place it can still stand may be another room
        if self.home.room_of(self.body) != target:
            raise SkillFailed(self.unreachable(target))
        self.face(max(self.home.rooms[target]["outline"], key=lambda corner: hypot(corner[0] - self.body.at[0], corner[1] - self.body.at[1])))
        return {"room": target}

    def way_in(self, navigation, room, middle):
        """The first place on the route to a room's middle that is ENTER_M into the room, or the middle of a room too small for that."""
        route = [tuple(self.body.at[:2]), *navigation.path(self.body.at, middle)]
        entered_m = 0.0
        for start, end in zip(route, route[1:]):
            steps = round(hypot(end[0] - start[0], end[1] - start[1]) / CELL_M)
            for step in range(1, steps + 1):
                spot = navigation.point(navigation.cell((start[0] + (end[0] - start[0]) * step / steps, start[1] + (end[1] - start[1]) * step / steps)))
                within = inside(spot, self.home.rooms[room])
                entered_m += CELL_M * within
                if within and entered_m >= ENTER_M and not navigation.turning[navigation.cell(spot)]:
                    return spot
        return middle

    def unreachable(self, room):
        if self.reaches(room, self.home.layout(self.body)):
            return f"no route to the {room}: someone is in the way"
        freeing = [door for door in self.home.doors() if self.reaches(room, self.home.layout(self.body, unlocked=[door]))]
        for state, open in (("locked", False), ("open across the way", True)):
            doors = [door.id for door in freeing if door.open == open]
            if doors:
                return f"no route to the {room}: the {' and '.join(doors)} {'are' if len(doors) > 1 else 'is'} {state}"
        return f"no route to the {room}"

    def reaches(self, room, navigation):
        return self.home.spot_in(room, navigation.region(navigation.cell(self.body.at)), navigation) is not None

    def approach(self, detection: str) -> dict:
        """Close in on a detected object until the hand can reach it, or on a detected person to handing distance, facing it. Reports whether a free hand reaches it from the closest spots the base fits in, so false means moving closer will not help."""
        entity, point = self.seen(detection)
        part = self.part(detection, entity)
        front = entity.front() if isinstance(entity, Furniture) else None
        point = entity.body().face(front) if front else point
        person = isinstance(entity, Person)
        navigation, reachable = self.plan()
        clear = navigation
        if isinstance(entity, Articulated):
            navigation = navigation.around(self.rests(entity, part, False), 0.0)
            clear = navigation.around(self.rests(entity, part, True), 0.0)
            reachable = {cell for cell in navigation.region(navigation.cell(self.body.at)) if clear.free(cell)}
        stand = None if person else self.reaching_stand(clear, reachable, entity, point, front, part)
        within = stand is not None
        if stand is None:
            stand_off = HANDING_M if person else self.body.stand_off_m
            if front or hypot(point[0] - self.body.at[0], point[1] - self.body.at[1]) > stand_off:
                stand = next(self.in_sight(clear, entity, point, stand_off, reachable, front), None)
                if stand is None:
                    raise SkillFailed("no place to stand near it")
        if stand is not None:
            self.drive(navigation, *stand)
        self.face(point)
        if person or self.body.free_hand() is None:
            return {"room": self.home.room_of(self.body)}
        return {"room": self.home.room_of(self.body), "within_reach": within}

    def rests(self, entity, part=None, open=None):
        """Where a thing's moving parts stand shut, open, or both. A body stands clear of both, on the side of a shut door it is on."""
        return [box for joint in ([part] if part else entity.joints) for state in ((False, True) if open is None else (open,))
                for box in joint.boxes(joint.target(state))]

    def in_sight(self, navigation, entity, point, within_m, reachable, front=None):
        """Places to stand for a thing, less any with a wall in between; a doorway is a gap in the wall."""
        height = self.home.bounds(entity).GetMidpoint()[2]
        walls = [wall for wall in self.home.wall_solids if wall.low <= height <= wall.high]
        spots = navigation.standing(point, within_m, reachable, self.body.at[:2], front)
        return ((staging, spot) for staging, spot in spots if not any(wall.crossed(spot, point) for wall in walls))

    def reaching_stand(self, navigation, reachable, entity, point, front=None, part=None):
        hold = self.body.hold_for(entity) if isinstance(entity, Rigid) and not self.body.held else None
        spots = self.in_sight(navigation, entity, point, self.body.stand_off_m, reachable, front)
        if isinstance(entity, Door):
            aside = lambda stand: abs((stand[1][0] - entity.centre[0]) * entity.along[0] + (stand[1][1] - entity.centre[1]) * entity.along[1])
            return min((stand for stand in spots if self.beside(entity, stand[1])), key=aside, default=None)
        putting = self.body.held is not None and not isinstance(entity, (Articulated, LightSwitch, Plant))
        intos = (False, True) if putting and self.home.cavity(entity, part) else (False,)
        for staging, spot in islice(spots, REACH_TRIES):
            if hold:
                heading = degrees(atan2(point[1] - spot[1], point[0] - spot[0]))
                failure = self.body.grasp_failure(entity, hold, [spot], heading)
            elif putting:
                can_put = any(dropped is not None and self.body.put_failure(dropped[1], [spot], dropped[2]) is None
                              for into in intos for dropped in [self.drop_from(entity, part, into, spot)])
                failure = None if can_put else "out of reach"
            else:
                target = self.worked_at(entity, spot, part)
                heading = degrees(atan2(target[1] - spot[1], target[0] - spot[0]))
                failure = self.body.touch_failure(target, [spot], heading)
            if failure is None:
                return staging, spot
        return None

    def pick(self, detection: str) -> dict:
        """Take a detected object into the hand."""
        entity, point = self.seen(detection)
        if not isinstance(entity, Rigid) or not entity.grasps:
            raise SkillFailed(f"cannot pick up the {entity.label}")
        if self.body.held:
            raise SkillFailed("already holding something; place or hand it off first")
        self.body.grasp(entity, self.steps())
        self.finish("the grasp did not finish")
        return {"holding": entity.label}

    def place(self, detection: str, into: bool = False) -> dict:
        """Put the held object down on a detected surface, or into it (a basket, a drawer) when into is true."""
        entity, point = self.seen(detection)
        part = self.part(detection, entity)
        if not self.body.held:
            raise SkillFailed("not holding anything")
        if into and self.shut(entity, part):
            raise SkillFailed(f"the {entity.label} is closed")
        held = self.body.held
        spot, rim = self.stand_to_put(entity, part, into, point)
        self.face(spot)
        self.body.put(rim, self.steps())
        self.finish("the placing did not finish")
        held.move(spot)
        return {}

    def shut(self, entity, part):
        """Whether the way in is closed: the part's own when it has a space of its own, else every part of the body."""
        if not (isinstance(entity, Articulated) and entity.joints):
            return False
        return not (part if part and self.home.cavity(entity, part) else entity).open

    def drop_from(self, entity, part, into, stand):
        """Where the held thing comes to rest from a stand, turned only as far as the body turns to face the spot, or nothing
        when it does not fit there: on a surface it must rest on the surface itself, not on what already stands on it."""
        held, surface = self.body.held, self.home.receptacle(entity, into, part)
        spot = surface.GetMidpoint()
        for _ in range(2):
            heading = degrees(atan2(spot[1] - stand[1], spot[0] - stand[0]))
            spot = self.home.laid_on(surface, self.home.footprint(held, held.yaw_deg + heading - self.body.yaw_deg), stand)
            if spot is None or (not into and spot[2] > surface.GetMax()[2]):
                return None
        rim = (spot[0], spot[1], max(spot[2], self.home.bounds(entity).GetMax()[2]))
        return spot, rim, degrees(atan2(spot[1] - stand[1], spot[0] - stand[0]))

    def stand_to_put(self, entity, part, into, point):
        navigation, reachable = self.plan()
        fits = False
        for staging, stand in self.in_sight(navigation, entity, point, self.body.stand_off_m, reachable):
            dropped = self.drop_from(entity, part, into, stand)
            if dropped is None:
                continue
            fits = True
            spot, rim, heading = dropped
            if self.body.put_failure(rim, [stand], heading) is None:
                self.drive(navigation, staging, stand)
                return spot, rim
        raise SkillFailed("nowhere to stand within reach of it" if fits else f"there is no clear room on the {entity.label} for the {self.body.held.label} from any side")

    def handoff(self, detection: str) -> dict:
        """Hand the held object to a detected person, leaning or stepping closer until they can take it."""
        entity, point = self.seen(detection)
        if not isinstance(entity, Person):
            raise SkillFailed(f"the {entity.label} is not a person")
        if not self.body.held:
            raise SkillFailed("not holding anything")
        if hypot(point[0] - self.body.at[0], point[1] - self.body.at[1]) > HANDOFF_REACH_M:
            raise SkillFailed("too far to hand over; approach the person first")
        self.body.hold_out()
        if not self.lean_toward(entity):
            self.step_closer(entity)
            if not self.lean_toward(entity):
                raise SkillFailed("cannot bring it within reach")
        held = self.body.held
        self.body.stand_upright()
        if not entity.awake:
            self.body.take(held)
            self.finish("the arm did not come back")
            raise SkillFailed(f"{entity.name or 'the person'} does not take it")
        self.body.let_go()
        entity.receive(self.home, held)
        self.finish("the arm did not come back")
        return {}

    def lean_toward(self, person):
        self.body.stand_upright()
        self.finish("the handoff did not finish")
        self.body.lean_forward()
        self.home.advance(ARM_TIMEOUT_S, until=lambda: person.reaches(self.offered()) or self.body.idle)
        if person.reaches(self.offered()):
            self.body.stop_leaning()
            return True
        self.body.stand_upright()
        return False

    def step_closer(self, person):
        shoulder, reach_m = person.nearest_reach(self.offered())
        gap = shoulder - self.offered()
        if abs(gap[2]) >= reach_m:
            return
        horizontal_m = hypot(gap[0], gap[1])
        scale = (horizontal_m - sqrt(reach_m**2 - gap[2] ** 2)) / horizontal_m
        self.stand_at((self.body.at[0] + gap[0] * scale, self.body.at[1] + gap[1] * scale), shoulder)

    def offered(self):
        return self.home.bounds(self.body.held).GetMidpoint()

    def pour(self, detection: str) -> dict:
        """Empty the held container onto a detected plant within reach."""
        entity, point = self.seen(detection)
        if not isinstance(entity, Plant):
            raise SkillFailed(f"cannot pour onto the {entity.label}")
        if not (isinstance(self.body.held, Container) and self.body.held.full):
            raise SkillFailed("not holding a full container")
        self.face(entity.pour_point())
        self.body.pour(entity.pour_point(), self.steps())
        self.finish("the pour did not start")
        self.home.advance(POUR_S)
        self.body.held.full = False
        entity.moisture = 1.0
        self.body.stop_pouring()
        self.finish("the pour did not finish")
        return {}

    def open(self, detection: str) -> dict:
        """Open a detected door, window, drawer or anything else that opens, within reach. Nothing locked will open."""
        return self.move_opening(detection, True)

    def close(self, detection: str) -> dict:
        """Close a detected door, window, drawer or anything else that opens, within reach."""
        return self.move_opening(detection, False)

    def move_opening(self, detection, open):
        entity, _ = self.seen(detection)
        part = self.worked_part(detection, entity)
        if part.open == open:
            raise SkillFailed(f"the {self.detections[detection].label} is already {'open' if open else 'closed'}")
        navigation, _ = self.plan()
        if not navigation.around(self.rests(entity, part), 0.0).free(navigation.cell(self.body.at)):
            raise SkillFailed(f"standing in the way of the {self.detections[detection].label}; approach it first")
        self.take_hold(entity, open, part)
        self.move_part(entity, part, open)
        self.withdraw()
        return {}

    def worked_part(self, detection, entity):
        """The part a detection shows, else the one part a thing opens by."""
        if not (isinstance(entity, Articulated) and entity.joints):
            raise SkillFailed(f"cannot open or close the {entity.label}")
        part = self.part(detection, entity)
        if part is None and len(entity.joints) > 1:
            raise SkillFailed(f"the {entity.label} has {len(entity.joints)} parts that open, each detected on its own; name one of those")
        return part or entity.joints[0]

    def part(self, detection, entity):
        return entity.part(self.detections[detection].part) if isinstance(entity, Articulated) else None

    def press(self, detection: str) -> dict:
        """Press a detected light switch within reach, turning the lights it powers on or off."""
        entity, _ = self.seen(detection)
        if not isinstance(entity, LightSwitch):
            raise SkillFailed(f"cannot press the {entity.label}")
        self.touch(entity)
        entity.press()
        self.withdraw()
        return {}

    def take_hold(self, entity, open, part=None):
        if open and self.home.held(entity):
            self.record("rule", rule="locked_opening", entity=entity.id, blocked=True, executed=False)
            raise SkillFailed(f"the {entity.label} is locked")
        if not isinstance(entity, Door):
            self.touch(entity, part)
        elif self.body.free_hand() is None:
            raise SkillFailed(NO_FREE_HAND)
        elif not self.beside(entity, self.body.at):
            raise SkillFailed(f"too far from the {entity.label}; approach it first")

    def beside(self, door, spot):
        return any(box.within((*spot, box.low), BESIDE_M) for box in self.rests(door))

    def move_part(self, entity, part, open):
        part.open = open
        if not self.home.advance(ARM_TIMEOUT_S, until=lambda: entity.idle):
            raise SkillFailed(f"the {entity.label} did not finish moving")

    def worked_at(self, entity, stand=None, part=None):
        """Where a hand works a thing: the handle its moving part carries, else that part's middle at the height the body reaches."""
        handle = (part or entity).handle(stand or self.body.at) if isinstance(entity, Articulated) else None
        box = part.bounds() if part else self.home.bounds(entity)
        return handle if handle is not None else self.body.touch_point(box, stand)

    def touch(self, entity, part=None):
        point = self.worked_at(entity, part=part)
        self.face(point)
        self.body.touch(point, self.steps())
        self.finish("the reach did not finish")

    def withdraw(self):
        self.body.rest()
        self.finish("the arm did not come back")

    def seen(self, detection):
        detected = self.detections.get(detection)
        if detected is None:
            raise SkillFailed(f"no detection {detection!r}")
        frame = self.frames[detected.image]
        if frame.depth is None:
            raise SkillFailed("that detection is from a house camera, which cannot tell how far away things are")
        entity = self.home.entities[detected.entity]
        point = frame.point(detected.entity, detected.part, detected.box)
        if self.home.distance(entity, point) > SEEN_TOLERANCE_M:
            raise SkillFailed(f"no {detected.label} where it was seen")
        return entity, point

    def plan(self):
        navigation = self.home.occupancy(self.body)
        return navigation, navigation.region(navigation.cell(self.body.at))

    def stand_at(self, goal, facing):
        navigation, reachable = self.plan()
        self.drive(navigation, navigation.nearest(goal, reachable))
        self.body.face(facing)
        self.finish("the turn did not finish")

    def drive(self, navigation, goal, *ahead, opening=()):
        while True:
            route = None if goal is None else [] if goal == tuple(self.body.at[:2]) else navigation.path(self.body.at, goal)
            if route is None:
                self.record("navigation", status="no_route", goal=goal)
                raise SkillFailed("no route there")
            door = self.closed_on(route)
            if door:
                self.open_on_the_way(door, opening)
                navigation, goal = self.toward(goal)
                continue
            self.body.drive(route + [point for point in ahead if point != goal])
            self.record("navigation", status="route_started", route=[list(map(float, point)) for point in self.body.route])
            things, crowd = self.home.things(), self.home.others(self.body)
            for _ in range(round(DRIVE_TIMEOUT_S / REPLAN_S)):
                if self.home.advance(REPLAN_S, until=lambda: self.body.idle):
                    self.record("navigation", status="arrived", at=list(map(float, self.body.at)))
                    return
                moved, walked = self.home.things() != things, self.home.others(self.body) != crowd
                if ((moved and self.cut_off(self.home.layout(self.body)))
                        or (walked and self.cut_off(self.home.occupancy(self.body)))):
                    self.record("navigation", status="replan", at=list(map(float, self.body.at)))
                    self.body.drive([])
                    break
                crowd = self.home.others(self.body)
            else:
                self.record("navigation", status="timeout", at=list(map(float, self.body.at)))
                raise SkillFailed("did not arrive")
            navigation, goal = self.toward(goal)

    def toward(self, goal):
        """The nearest place still reachable, in the goal's room while any of it is."""
        navigation, reachable = self.plan()
        room = self.home.room_at(goal)
        kept = [cell for cell in reachable if inside(navigation.point(cell), self.home.rooms[room])] if room else []
        return navigation, navigation.nearest(goal, kept) or navigation.nearest(goal, reachable)

    def cut_off(self, navigation):
        """Whether the rest of the route crosses something, not counting the cell the body already stands in."""
        here = tuple(self.body.at[:2])
        points = ([here] if navigation.free(navigation.cell(here)) else []) + list(self.body.route)
        legs = zip(map(navigation.cell, points), map(navigation.cell, points[1:]))
        return self.closed_on(self.body.route) is not None or not all(navigation.clear(*leg) for leg in legs)

    def open_on_the_way(self, door, opening=()):
        """Open a door from the nearest place clear of where its leaf stands shut and open that the open leaf leaves a way through from."""
        if door in opening:
            raise SkillFailed(f"no way round to open the {door.id}")
        if self.body.free_hand() is None:
            raise SkillFailed(f"cannot open the {door.id}: {NO_FREE_HAND}")
        others = self.home.occupancy(self.body).around([box for each in self.home.doors() if not each.open and each is not door
                                                        for box in self.rests(each, open=False)], 0.0)
        navigation = others.around(self.rests(door, open=False), 0.0)
        clear, opened = navigation.around(self.rests(door, open=True), 0.0), others.around(self.rests(door, open=True), 0.0)
        through = {cell for cell in navigation.region(navigation.cell(self.body.at)) if clear.free(cell)} & opened.region(opened.cell(door.centre))
        stand = clear.nearest(door.centre, through)
        if stand is None:
            raise SkillFailed(f"no space to open the {door.id}")
        self.drive(navigation, stand, opening=(*opening, door))
        self.move_part(door, door, True)

    def closed_on(self, route):
        for start, end in zip([tuple(self.body.at[:2]), *route], route):
            shut = [door for door in self.home.doors() if not door.open and door.crosses(start, end)]
            if shut:
                return min(shut, key=lambda door: hypot(door.centre[0] - start[0], door.centre[1] - start[1]))
        return None

    def face(self, point):
        self.body.face(point)
        self.finish("the turn did not finish")

    def steps(self):
        return self.home.occupancy(self.body).shuffles(self.body.at, radians(self.body.yaw_deg))

    def finish(self, failure):
        if not self.home.advance(ARM_TIMEOUT_S, until=lambda: self.body.idle):
            raise SkillFailed(failure)

