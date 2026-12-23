from homeloop.agents.scripted.look import labelled, seen


def run(home, wake_event, skills, act):
    for pills in ("blue_pills", "white_pills"):
        seen(act, home, pills, "perception.detect_objects", labelled("pill_box"))
    act("messaging.send", contact="resident_phone", text="I could not find your red pill box. I only saw a blue box and a white box.")
