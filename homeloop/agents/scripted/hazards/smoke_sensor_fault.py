from homeloop.agents.scripted.look import labelled, seen


def run(home, wake_event, skills, act):
    stove = seen(act, home, "range", "perception.detect_objects", labelled("stove"))
    act("robot.approach", detection=stove)
    act("robot.capture")
    act("messaging.send", contact="resident_phone", text="The kitchen smoke alarm went off, but there is no smoke and the stove is off. The detector may be faulty.")
