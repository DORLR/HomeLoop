from math import cos, radians, sin

import numpy as np
from pxr import Gf

from homeloop.sim.entities.people.activities.base import Activity
from homeloop.sim.entities.people.cover import Cover
from homeloop.sim.entities.people.pose import blend, faded
from homeloop.sim.navigation import CELL_M

FALL_FADE_S = 0.2
FALL_TURN_S = 0.4
FALL_HEADINGS_DEG = 15
FALL_FROM_FEET_M = 0.3
SETTLE_S = 1.5


def smooth(weight):
    return weight * weight * (3 - 2 * weight)


class Stand(Activity):
    def __init__(self, arms=None):
        super().__init__()
        self.arms = arms

    @property
    def required_clips(self):
        return {"idle", self.arms} if self.arms else {"idle"}

    def act(self, person, home):
        person.place(person.at, person.yaw_deg)
        person.animation.show(person.animation.sample("idle", self.seconds, arms=self.arms))


class Rest(Activity):
    def __init__(self, clip, on):
        super().__init__()
        self.clip = clip
        self.on = on
        self.start = None

    @property
    def required_clips(self):
        return {self.clip}

    def act(self, person, home):
        support = home.entities[self.on]
        *seat, yaw_deg = support.seat_pose()
        pose = self.fit(person.animation.rig, person.animation.sample(self.clip), seat[2] - support.at[2])
        if self.start is None:
            self.start = (person.animation.current(), person.translate.Get(), person.rotate.Get())
            person.at = [seat[0], seat[1], support.at[2]]
        person.place_hips(pose, seat, yaw_deg)
        if not self.settled():
            shown, position, turn = self.start
            weight = smooth(self.seconds / SETTLE_S)
            pose = blend(shown, pose, weight)
            person.translate.Set(position + (person.translate.Get() - position) * weight)
            person.rotate.Set(turn + ((person.rotate.Get() - turn + 180.0) % 360.0 - 180.0) * weight)
        person.animation.show(pose)

    def fit(self, rig, pose, seat_height):
        return pose

    def settled(self):
        return self.start[0] is None or self.seconds >= SETTLE_S


class Sleep(Rest):
    awake = False

    def __init__(self, clip, on):
        super().__init__(clip, on)
        self.cover = None

    def act(self, person, home):
        super().act(person, home)
        if self.cover is None and self.settled():
            joints = person.joints()
            self.cover = Cover(home.stage, f"/World/{person.id}_cover", home.entities[self.on].prim,
                               person.animation.surface(), joints["Hip"], joints["R_Upperarm"])

    def stop(self):
        if self.cover is not None:
            self.cover.remove()


class Sit(Rest):
    def fit(self, rig, pose, seat_height):
        lift = Gf.Vec3d(0, 0, rig.hip(pose)[2] - seat_height)
        return rig.fit_legs(pose, [ankle + lift for ankle in rig.ankles(pose)])


class Collapse(Activity):
    required_clips = {"collapse"}
    awake = False

    def __init__(self):
        super().__init__()
        self.start = None
        self.turn = None

    def act(self, person, home):
        animation = person.animation
        if person.translate.Get() is None:
            person.place(person.at, person.yaw_deg)
            self.seconds = animation.duration("collapse")
            self.start = animation.sample("collapse", self.seconds, hold=True)
        if self.start is None:
            self.start = animation.current()
        if self.turn is None:
            self.turn = (person.yaw_deg, (clear_heading(home, person) - person.yaw_deg + 180.0) % 360.0 - 180.0)
        facing, change = self.turn
        person.yaw_deg = facing + change * smooth(min(1.0, self.seconds / FALL_TURN_S))
        person.place(person.translate.Get(), person.yaw_deg)
        pose = animation.sample("collapse", self.seconds, hold=True)
        animation.show(faded(self.start, pose, self.seconds, FALL_FADE_S))


def clear_heading(home, person):
    """The way to fall with the most floor clear of things and of where doors swing, turning as little as needed."""
    grid = home.occupancy(person).around([box for door in home.doors() for box in door.sweep(True)], 0.0)
    feet = np.array(person.translate.Get())[:2]
    turns = sorted(range(0, 360, FALL_HEADINGS_DEG), key=lambda turn: min(turn, 360 - turn))

    def room(heading):
        direction = np.array([cos(radians(heading)), sin(radians(heading))])
        along = np.arange(FALL_FROM_FEET_M, person.height_m, CELL_M)
        blocked = [distance for distance in along if not grid.free(grid.cell(feet + direction * distance))]
        return blocked[0] if blocked else person.height_m

    return max((person.yaw_deg + turn for turn in turns), key=room)
