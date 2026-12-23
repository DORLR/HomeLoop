def person_for_contact(act, contact_id):
    contacts = act("messaging.list_contacts").data["contacts"]
    return next(contact["person_id"] for contact in contacts if contact["id"] == contact_id)


def contact_for_person(act, person_id):
    contacts = act("messaging.list_contacts").data["contacts"]
    return next(contact["id"] for contact in contacts if contact.get("person_id") == person_id)


def wearable(act, wearable_id):
    wearables = act("wearables.list_wearables").data["wearables"]
    return next(wearable for wearable in wearables if wearable["id"] == wearable_id)
