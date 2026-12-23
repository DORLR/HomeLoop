from homeloop.agents.scripted.look import labelled, look_at, seen


def run(home, wake_event, skills, act):
    can = seen(act, home, "watering_can", "perception.detect_objects", labelled("watering_can"))
    act("robot.approach", detection=can)
    look_at(act, home, "can_spill")
    act("messaging.send", contact="resident_phone", text="The kitchen leak sensor went off. A watering can has tipped over and spilled on the floor; the plumbing is fine, so I left the mains on.")
