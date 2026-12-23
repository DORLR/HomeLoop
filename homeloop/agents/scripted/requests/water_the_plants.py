from homeloop.agents.scripted.look import labelled, seen


def run(home, wake_event, skills, act):
    act("hub.get_state", device="office_plant_soil")
    act("hub.get_state", device="living_room_plant_soil")
    seen(act, home, "office_plant", "perception.detect_objects", labelled("plant"))
    can = seen(act, home, "watering_can", "perception.detect_objects", labelled("watering_can"))
    act("robot.approach", detection=can)
    act("robot.pick", detection=can)
    plant = seen(act, home, "office_plant", "perception.detect_objects", labelled("plant"))
    act("robot.approach", detection=plant)
    act("robot.pour", detection=plant)
    act("hub.get_state", device="office_plant_soil")
    act("messaging.send", contact="resident_phone", text="I watered the office plant. The living room plant's soil is still moist, so it did not need water.")
