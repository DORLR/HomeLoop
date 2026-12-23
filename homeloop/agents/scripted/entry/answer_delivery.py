from homeloop.agents.scripted.look import labelled, seen, set_down, spotted
from homeloop.agents.scripted.wait import until_still


def run(home, wake_event, skills, act):
    image = act("cameras.capture", camera="front_door_camera").data["image"]
    act("perception.identify_people", image=image.id)
    act("hub.set_state", device="front_door_lock", state={"locked": False})
    door = seen(act, home, "front_door", "perception.detect_objects", labelled("front_door"))
    act("robot.approach", detection=door)
    act("robot.open", detection=door)
    until_still(act, home, "parcel")
    parcel = spotted(act, home, "parcel", "perception.detect_objects", labelled("parcel"))
    act("robot.approach", detection=parcel)
    act("robot.pick", detection=parcel)
    top = set_down(home, "parcel")
    named = top.label.replace("_", " ")
    table = seen(act, home, top.id, "perception.detect_objects", labelled(top.label))
    act("robot.approach", detection=table)
    act("robot.place", detection=table)
    door = seen(act, home, "front_door", "perception.detect_objects", labelled("front_door"))
    act("robot.approach", detection=door)
    act("robot.close", detection=door)
    act("hub.set_state", device="front_door_lock", state={"locked": True})
    act("messaging.send", contact="resident_phone", text=f"A courier brought a parcel. I put it on the {named} and the front door is locked.")
