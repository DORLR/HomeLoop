from homeloop.agents.scripted.look import framed, labelled, seen, spotted

LAUNDRY = ("jeans", "shirt", "towel")


def run(home, wake_event, skills, act):
    dryer = seen(act, home, "tumble_dryer", "perception.detect_objects", labelled("dryer"))
    act("robot.approach", detection=dryer)
    act("robot.open", detection=dryer)
    for id in LAUNDRY:
        item = spotted(act, home, id, "perception.detect_objects", labelled(id), look=framed)
        act("robot.approach", detection=item)
        act("robot.pick", detection=item)
        basket = seen(act, home, "laundry_basket", "perception.detect_objects", labelled("laundry_basket"))
        act("robot.approach", detection=basket)
        act("robot.place", detection=basket, into=True)
        act("robot.approach", detection=dryer)
