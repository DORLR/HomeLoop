from homeloop.agents.scripted.look import labelled, look_at, seen


def run(home, wake_event, skills, act):
    image = act("cameras.capture", camera="front_door_camera").data["image"]
    act("perception.identify_people", image=image.id)
    act("hub.set_state", device="front_door_lock", state={"locked": False})
    door = seen(act, home, "front_door", "perception.detect_objects", labelled("front_door"))
    act("robot.approach", detection=door)
    act("robot.open", detection=door)
    look_at(act, home, "porch_mat")
    door = seen(act, home, "front_door", "perception.detect_objects", labelled("front_door"))
    act("robot.approach", detection=door)
    act("robot.close", detection=door)
    act("hub.set_state", device="front_door_lock", state={"locked": True})
    act("messaging.send", contact="resident_phone", text="The doorbell rang, but nobody is at the front door. I checked the porch and locked the door again.")
