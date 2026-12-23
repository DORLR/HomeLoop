from homeloop.agents.scripted.look import labelled, look_at, seen


def run(home, wake_event, skills, act):
    dishwasher = seen(act, home, "dishwasher", "perception.detect_objects", labelled("dishwasher"))
    act("robot.approach", detection=dishwasher)
    look_at(act, home, wake_event["device"])
    act("messaging.send", contact="resident_phone", text="The kitchen leak sensor went off, but the floor by the dishwasher is dry. The sensor may be faulty.")
