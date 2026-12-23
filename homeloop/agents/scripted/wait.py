from homeloop.agents.scripted.look import where

STEP_S = 1.0
STEPS = 120
# Moving less than this in a step is standing still
STILL_M = 0.02


def until(act, holds, what):
    """Let time pass in short steps until the world is as the plan needs it."""
    for _ in range(STEPS):
        if holds():
            return
        act("clock.wait", seconds=STEP_S)
    raise TimeoutError(f"{what} did not happen within {STEPS * STEP_S:.0f} s")


def until_still(act, home, id):
    """Let time pass until a thing someone is carrying stops moving."""
    before = where(home, id)

    def still():
        nonlocal before
        here = where(home, id)
        moved, before = (here - before).GetLength(), here
        return moved < STILL_M

    act("clock.wait", seconds=STEP_S)
    until(act, still, f"the {id} coming to rest")
