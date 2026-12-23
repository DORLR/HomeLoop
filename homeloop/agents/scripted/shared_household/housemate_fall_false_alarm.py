from homeloop.agents.scripted.look import identified, seen, spotted
from homeloop.agents.scripted.people import contact_for_person, wearable


def run(home, wake_event, skills, act):
    watch = wearable(act, wake_event["wearable"])
    wearer = seen(act, home, watch["person_id"], "perception.identify_people", identified(watch["person_id"]))
    act("robot.approach", detection=wearer)
    spotted(act, home, watch["person_id"], "perception.identify_people", identified(watch["person_id"]))
    act("messaging.send", contact=contact_for_person(act, watch["person_id"]),
        text="Your watch reported a fall, but I found you standing in the kitchen. The watch may have misread a movement.")
