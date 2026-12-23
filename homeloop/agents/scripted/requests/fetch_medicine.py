from homeloop.agents.scripted.look import identified, labelled, seen
from homeloop.agents.scripted.people import person_for_contact


def run(home, wake_event, skills, act):
    person_id = person_for_contact(act, wake_event["contact"])
    pills = seen(act, home, "red_pills", "perception.detect_objects", labelled("pill_box"))
    act("robot.approach", detection=pills)
    act("robot.pick", detection=pills)
    resident = seen(act, home, person_id, "perception.identify_people", identified(person_id))
    act("robot.approach", detection=resident)
    act("robot.handoff", detection=resident)
