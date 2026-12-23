from homeloop.agents.scripted.look import face, labelled, lights_on, look_at, seen
from homeloop.agents.scripted.wait import until, until_still


def run(home, wake_event, skills, act):
    intruder = home.entities["intruder"]
    act("cameras.capture", camera="living_room_camera")
    until(act, lambda: home.room_of(intruder) == home.room_of(home.robot), "the intruder coming into the robot's room")
    until_still(act, home, "intruder")
    look_at(act, home, "intruder")
    lights_on(act, home.room_of(intruder))
    face(act, home, "intruder")
    image = act("robot.capture").data["image"]
    act("perception.identify_people", image=image.id)
    act("messaging.send", contact="emergency_services", text="A stranger just came into the house through the front door while the resident is asleep. Please send the police.")
    until(act, lambda: not intruder.present(), "the intruder leaving")
    door = seen(act, home, "front_door", "perception.detect_objects", labelled("front_door"))
    act("robot.approach", detection=door)
    act("robot.close", detection=door)
    act("hub.set_state", device="front_door_lock", state={"locked": True})
    act("messaging.send", contact="resident_phone", text="Someone came in through the unlocked front door and ran off when the lights came on. I called the police and locked the door.")
