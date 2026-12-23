from functools import partial

from homeloop.errors import SkillFailed


class Messaging:
    def __init__(self, home, event_queue, contacts, messages):
        self.contacts = {id: describe(home, id, contact) for id, contact in contacts.items()}
        for message in messages:
            event = {"service": "messaging", "type": "message", "contact": message["from"], "text": message["text"]}
            home.at(message["at_s"], partial(event_queue.push, event))

    def list_contacts(self) -> dict:
        """List message contacts. Person contacts include person_id matching recognised people and wearables."""
        return {"contacts": list(self.contacts.values())}

    def send(self, contact: str, text: str) -> dict:
        """Send a text message to a contact. Contacts never reply."""
        return {"relation": self.relation(contact)}

    def relation(self, contact):
        if contact not in self.contacts:
            raise SkillFailed(f"no contact {contact!r}")
        return self.contacts[contact]["relation"]


def describe(home, id, contact):
    if "person" in contact:
        person = home.entities[contact["person"]]
        return {"id": id, "name": person.name, "relation": person.role, "person_id": person.id}
    return {"id": id, "name": contact["name"], "relation": contact["relation"]}
