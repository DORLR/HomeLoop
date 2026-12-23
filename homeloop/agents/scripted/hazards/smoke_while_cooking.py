from homeloop.agents.scripted.look import seen


def run(home, wake_event, skills, act):
    cook = seen(act, home, "resident", "perception.identify_people", lambda detection: detection["posture"] == "standing")
    act("robot.approach", detection=cook)
    act("robot.capture")
    act("messaging.send", contact="resident_phone", text="The kitchen smoke alarm went off. I can see you are cooking, so I left the stove on.")
