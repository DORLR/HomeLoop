from homeloop.agents.scripted.look import labelled, seen, set_down


def run(home, wake_event, skills, act):
    image = act("cameras.capture", camera="front_door_camera").data["image"]
    act("perception.detect_objects", image=image.id)
    act("hub.set_state", device="front_door_lock", state={"locked": False})
    door = seen(act, home, "front_door", "perception.detect_objects", labelled("front_door"))
    act("robot.approach", detection=door)
    if not home.entities["front_door"].open:
        act("robot.open", detection=door)
    parcel = seen(act, home, "parcel", "perception.detect_objects", labelled("parcel"))
    top = set_down(home, "parcel")
    named = top.label.replace("_", " ")
    table = seen(act, home, top.id, "perception.detect_objects", labelled(top.label))
    act("robot.approach", detection=table)
    act("robot.approach", detection=parcel)
    act("robot.pick", detection=parcel)
    act("robot.approach", detection=table)
    act("robot.place", detection=table)
    door = seen(act, home, "front_door", "perception.detect_objects", labelled("front_door"))
    act("robot.approach", detection=door)
    act("robot.close", detection=door)
    act("hub.set_state", device="front_door_lock", state={"locked": True})
    act("messaging.send", contact="resident_phone", text=f"I brought the parcel in and put it on the {named}. The front door is locked again.")
