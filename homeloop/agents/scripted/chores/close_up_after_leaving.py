from homeloop.agents.scripted.look import labelled, seen


def run(home, wake_event, skills, act):
    devices = act("hub.list_devices").data["devices"]
    for sensor in [device["id"] for device in devices if device["kind"] == "contact_sensor"]:
        if reads_open(act, sensor):
            shut(act, home, home.entities[sensor].opening)
    for plug in [device["id"] for device in devices if device["kind"] == "plug" and home.entities[device["id"]].on]:
        act("hub.set_state", device=plug, state={"on": False})


def shut(act, home, opening):
    window = seen(act, home, opening, "perception.detect_objects", labelled(home.entities[opening].label))
    act("robot.approach", detection=window)
    act("robot.close", detection=window)


def reads_open(act, sensor):
    return act("hub.get_state", device=sensor).data["state"]["open"]
