from pydantic import TypeAdapter

from homeloop.errors import SkillFailed
from homeloop.sim.entities.base import Device


class Hub:
    def __init__(self, home, event_queue):
        self.home = home
        event_queue.listen("hub", Device, "device")

    def list_devices(self) -> dict:
        """List devices with their kind, room, what their readings mean, and accepts: the state fields that can be changed."""
        devices = [entity for entity in self.home.entities.values() if isinstance(entity, Device)]
        return {"devices": [self.listed(device) for device in devices]}

    def listed(self, device):
        entry = {"id": device.id, "kind": device.kind, "room": self.home.room_of(device),
                 "accepts": TypeAdapter(device.accepts).json_schema()}
        reports = type(device).__doc__
        return {**entry, "reports": reports} if reports else entry

    def get_state(self, device: str) -> dict:
        """Read a device's current state."""
        return {"state": self.reach(device).state()}

    def set_state(self, device: str, state: dict) -> dict:
        """Change fields of a device's state, such as {"on": false}."""
        target = self.reach(device)
        target.set_state(state)
        return {"state": target.state()}

    def reach(self, device):
        target = self.home.find(device, Device)
        blocked = target.unavailable
        if blocked:
            raise SkillFailed(f"{device} is unavailable, {blocked}")
        return target
