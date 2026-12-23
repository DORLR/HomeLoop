from homeloop.agents.scripted.look import identified, lights_off, lying, room_for, seen, spotted
from homeloop.agents.scripted.people import contact_for_person, wearable


def run(home, wake_event, skills, act):
    watch = wearable(act, wake_event["wearable"])
    resident = seen(act, home, watch["person_id"], "perception.identify_people", lying)
    act("robot.approach", detection=resident)
    spotted(act, home, watch["person_id"], "perception.identify_people", identified(watch["person_id"]))
    lights_off(act, room_for(home, watch["person_id"]))
    act("messaging.send", contact=contact_for_person(act, watch["person_id"]), text="Your watch reported a fall, but I found you asleep in bed. The watch may have misread a movement.")
