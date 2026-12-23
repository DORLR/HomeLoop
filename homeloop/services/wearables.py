from homeloop.sim.entities.base import Wearable


class Wearables:
    def __init__(self, home, event_queue):
        self.home = home
        event_queue.listen("wearables", Wearable, "wearable")

    def list_wearables(self) -> dict:
        """List wearables with each wearer's name and person_id, matching recognised people and contacts."""
        wearables = [entity for entity in self.home.entities.values() if isinstance(entity, Wearable)]
        return {
            "wearables": [
                {"id": w.id, "kind": w.kind, "wearer": self.home.entities[w.worn_by].name, "person_id": w.worn_by}
                for w in wearables
            ]
        }
