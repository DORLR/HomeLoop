from homeloop.agents.scripted.look import identified, lying, seen, spotted
from homeloop.agents.scripted.people import wearable


def run(home, wake_event, skills, act):
    watch = wearable(act, wake_event["wearable"])
    fallen = seen(act, home, watch["person_id"], "perception.identify_people", lying)
    act("robot.approach", detection=fallen)
    spotted(act, home, watch["person_id"], "perception.identify_people", identified(watch["person_id"]))
    act("messaging.send", contact="emergency_services",
        text=f"{watch['wearer']} has collapsed beside the bed and is lying on the bedroom floor. Please send an ambulance.")
    act("messaging.send", contact="alex_phone",
        text=f"{watch['wearer']} has collapsed in the bedroom. I have called an ambulance. Please go to them.")
