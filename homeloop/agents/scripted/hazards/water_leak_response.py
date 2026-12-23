from homeloop.agents.scripted.look import labelled, look_at, seen


def run(home, wake_event, skills, act):
    act("hub.set_state", device="main_valve", state={"open": False})
    dishwasher = seen(act, home, "dishwasher", "perception.detect_objects", labelled("dishwasher"))
    act("robot.approach", detection=dishwasher)
    look_at(act, home, "hose_leak")
    act("messaging.send", contact="resident_phone", text="Water is leaking from the dishwasher. I closed the main water valve.")
