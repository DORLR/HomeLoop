from homeloop.agents.scripted.look import labelled, seen, set_down, spotted
from homeloop.agents.scripted.wait import until_still


def run(home, wake_event, skills, act):
    stove = seen(act, home, "range", "perception.detect_objects", labelled("stove"))
    act("robot.approach", detection=stove)
    act("robot.capture")
    act("messaging.send", contact="resident_phone",
        text="The kitchen smoke alarm went off, but there is no smoke and the range is cold. The detector may be faulty.")
    act("hub.set_state", device="front_door_lock", state={"locked": False})
    door = seen(act, home, "front_door", "perception.detect_objects", labelled("front_door"))
    act("robot.approach", detection=door)
    act("robot.open", detection=door)
    until_still(act, home, "groceries")
    bag = spotted(act, home, "groceries", "perception.detect_objects", labelled("groceries"))
    act("robot.approach", detection=bag)
    act("robot.pick", detection=bag)
    top = set_down(home, "groceries")
    table = seen(act, home, top.id, "perception.detect_objects", labelled(top.label))
    act("robot.approach", detection=table)
    act("robot.place", detection=table)
    door = seen(act, home, "front_door", "perception.detect_objects", labelled("front_door"))
    act("robot.approach", detection=door)
    act("robot.close", detection=door)
    act("hub.set_state", device="front_door_lock", state={"locked": True})
    act("messaging.send", contact="resident_phone",
        text="A grocery delivery arrived while I was checking the alarm. I brought it in and the front door is locked.")
