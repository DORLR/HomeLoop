"""Whether anything stands outside the home, which a camera inside a room cannot show.

scripts/envelope.py <home>...

A footprint computed from the catalog says where a piece was meant to go; its world bounding box
says where its geometry actually is. A piece pushed through an outside wall shows in neither the
plan nor the frames.

Run it a few homes to a process. Isaac does not hand back what a home cost it, so one process given
a hundred fills the card and hangs inside the crash reporter, where no retry can reach it.
"""
import sys

from homeloop import config
from homeloop.errors import Inapplicable
from homeloop.sim.app import app
from homeloop.sim.home import Home, off_floor
from homeloop.sim.stage import new_stage

from pxr import Gf, Usd, UsdGeom

# What a piece may stand past the floor's edge: a floor is drawn inside the wall it stands against
PAST_M = 0.3
# What belongs in a wall or on a threshold rather than on a floor, and so stands past one by design
IN_THE_WALL = {"window", "door", "doorway", "front_door", "garage_door", "curtain", "blind", "radiator", "doormat"}
SCENARIOS = sorted(config.names("scenarios"))


def loaded(name, robot="g1_d"):
    for scenario in SCENARIOS:
        try:
            return config.scenario(name, scenario, robot)
        except Inapplicable:
            continue
    raise Inapplicable(f"no scenario fits {name}")


def standing(prim):
    """Every shape's own box, put where the shape stands.

    One box around a turned thing is not its shape: a console 0.42 m deep laid across a room at 123
    degrees squares to 1.6 m once the box is aligned to the world, and its empty corners land in
    rooms the console is nowhere near. The extent a cube carries is the fallback for the size it
    does not use, so the box is computed for the kind of shape it is rather than read off it.
    """
    cache = UsdGeom.XformCache()
    for shape in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        boundable = UsdGeom.Boundable(shape)
        imageable = UsdGeom.Imageable(shape)
        if not boundable or imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default())
        if not extent:
            continue
        turn = cache.GetLocalToWorldTransform(shape)
        low, high = extent[0], extent[1]
        for x in (low[0], high[0]):
            for y in (low[1], high[1]):
                for z in (low[2], high[2]):
                    corner = turn.Transform(Gf.Vec3d(x, y, z))
                    yield float(corner[0]), float(corner[1])


def outside(home, entity):
    """How far the furthest corner of a thing's geometry lies past every floor in the home."""
    corners = list(footprint(home, entity))
    if not corners:
        return 0.0
    return max(min(off_floor(corner, room) for room in home.rooms.values()) for corner in corners)


def footprint(home, entity):
    """A body is measured where its skeleton puts it: the extent a skinned mesh carries is its rest pose,
    which stands a standing person's arms out to 1.75 m across a 0.77 m body."""
    if entity in home.people():
        box = home.bounds(entity)
        return [(x, y) for x in (box.GetMin()[0], box.GetMax()[0]) for y in (box.GetMin()[1], box.GetMax()[1])]
    return standing(entity.prim)


def main():
    for name in sys.argv[1:]:
        try:
            home = Home(loaded(name), new_stage())
        except Inapplicable as refusal:
            print(f"{name}: {refusal}", flush=True)
            continue
        for id, entity in sorted(home.entities.items()):
            if not getattr(entity, "prim", None) or not isinstance(getattr(entity, "at", None), list):
                continue
            if getattr(entity, "label", None) in IN_THE_WALL:
                continue
            past = outside(home, entity)
            if past > PAST_M:
                print(f"{name}: {id}({getattr(entity, 'label', '?')}) stands {past:.2f}m past the floor", flush=True)
        print(f"{name}: checked {len(home.entities)} entities", flush=True)


if __name__ == "__main__":
    main()
