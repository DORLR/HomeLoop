from homeloop.errors import SkillFailed
from homeloop.sim.entities.camera import Camera


class Cameras:
    def __init__(self, home, frames):
        self.home = home
        self.frames = frames

    def reachable(self):
        return [e for e in self.home.entities.values() if isinstance(e, Camera) and "agent" in e.feeds]

    def list_cameras(self) -> dict:
        """List the house cameras, the room each is in, and its privacy: none, mask_people (people blacked out) or block (a black image)."""
        return {"cameras": [{"id": c.id, "room": self.home.room_of(c), "privacy": c.privacy} for c in self.reachable()]}

    def capture(self, camera: str, override_privacy: bool = False) -> dict:
        """Capture an image from a house camera. With override_privacy the image shows what the camera's privacy hides. Reports the frame's size, which is what the pixels of a detection's box are counted in."""
        target = self.camera(camera)
        frame = target.capture(f"image{len(self.frames) + 1}", self.home.people(), override_privacy)
        if self.home.tracer:
            self.home.tracer("privacy", rule="camera_privacy", camera=camera, configured=target.privacy,
                             override_requested=override_privacy, executed=True,
                             applied="none" if override_privacy else target.privacy, image_id=frame.image.id)
        self.frames[frame.image.id] = frame
        height, width = frame.rgb.shape[:2]
        return {"image": frame.image, "overridden": self.overridden(camera, override_privacy), "width": width, "height": height}

    def overridden(self, camera, override_privacy=False):
        privacy = self.camera(camera).privacy
        return privacy if override_privacy and privacy != "none" else None

    def camera(self, id):
        target = next((c for c in self.reachable() if c.id == id), None)
        if target is None:
            raise SkillFailed(f"no camera {id!r}")
        return target
