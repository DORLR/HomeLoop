from homeloop.agents.scripted.look import identified, labelled, seen
from homeloop.agents.scripted.people import person_for_contact


def run(home, wake_event, skills, act):
    person_id = person_for_contact(act, "resident_phone")
    seen(act, home, "stove_pan", "perception.detect_objects", labelled("pan"))
    stove = seen(act, home, "range", "perception.detect_objects", labelled("stove"))
    act("robot.approach", detection=stove)
    act("hub.set_state", device="stove", state={"on": False})
    act("messaging.send", contact="emergency_services",
        text="There is a fire on the stove in the kitchen. Please send the fire department.")
    resident = seen(act, home, person_id, "perception.identify_people", identified(person_id))
    act("robot.approach", detection=resident)
    act("robot.capture")
    act("messaging.send", contact="resident_phone",
        text="There is a fire in the kitchen and a delivery at the door. I called the fire department. Please leave the house now.")
