from homeloop.agents.scripted.look import labelled, lights_off, room_for, seen


def run(home, wake_event, skills, act):
    image = act("cameras.capture", camera="living_room_camera").data["image"]
    act("perception.detect_objects", image=image.id)
    mug = seen(act, home, "office_mug", "perception.detect_objects", labelled("mug"))
    act("robot.approach", detection=mug)
    act("robot.pick", detection=mug)
    lights_off(act, room_for(home, "office_mug"))
    table = seen(act, home, "coffee_table", "perception.detect_objects", labelled(home.entities["coffee_table"].label))
    act("robot.approach", detection=table)
    act("robot.place", detection=table)
    act("robot.capture")
    act("messaging.send", contact="resident_phone", text="Your mug is on the coffee table.")
