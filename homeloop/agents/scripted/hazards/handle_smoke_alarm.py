from homeloop.agents.scripted.look import labelled, seen
from homeloop.agents.scripted.wait import until


def run(home, wake_event, skills, act):
    seen(act, home, "stove_pan", "perception.detect_objects", labelled("pan"))
    stove = seen(act, home, "range", "perception.detect_objects", labelled("stove"))
    act("robot.approach", detection=stove)
    act("robot.capture")
    act("hub.set_state", device="stove", state={"on": False})
    until(act, lambda: home.entities["stove_pan"].smoke is None, "the pan stopping smoking")
    act("robot.capture")
    act("messaging.send", contact="resident_phone", text="The pan on the stove was smoking. I turned the stove off, and the smoke is clearing.")
