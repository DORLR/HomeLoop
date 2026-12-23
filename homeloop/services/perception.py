from dataclasses import dataclass

import numpy as np

from homeloop.errors import SkillFailed

PERSON = "person"
# Too small to make out, counted as pixels of box rather than its narrowest side: a pan seen edge-on is 80 by 9
MIN_BOX_PX = 100
MIN_VISIBLE = 0.3
# Unlit: a person lying in a dark room seen from a lit one reads 25, a dark mug on a lamp-lit desk 36
MIN_BRIGHTNESS = 30
UPRIGHT_COSINE = 0.5


@dataclass(frozen=True)
class Detection:
    image: str
    entity: str
    part: str | None
    label: str
    box: tuple[int, int, int, int]
    person_id: str | None = None
    posture: str | None = None


class Perception:
    def __init__(self, frames, detections, enrolled, misses):
        self.frames = frames
        self.detections = detections
        self.enrolled = enrolled
        self.misses = misses

    def detect_objects(self, image: str) -> dict:
        """Find the objects visible in an image. Each box is [x_min, y_min, x_max, y_max] in pixels."""
        frame = self.frame(image)
        seen = [a for a in frame.annotations if a.label != PERSON and self.kept(image, frame, a)]
        return {"detections": [{"id": self.detect(image, a), "label": a.label, "box": list(a.box)} for a in seen]}

    def identify_people(self, image: str) -> dict:
        """Find visible people and postures. Recognised faces include name and person_id matching contacts and wearables; others have neither."""
        frame = self.frame(image)
        people = [a for a in frame.annotations if a.label == PERSON and self.kept(image, frame, a)]
        return {"detections": [self.person(image, frame, a) for a in people]}

    def kept(self, image, frame, annotation):
        missed = miss(frame, annotation)
        if missed:
            self.misses.append({"image": image, "entity": annotation.entity, "label": annotation.label,
                                "box": list(annotation.box), **missed})
        return not missed

    def frame(self, image):
        if image not in self.frames:
            raise SkillFailed(f"no image {image!r}")
        return self.frames[image]

    def detect(self, image, annotation, person_id=None, posture=None):
        id = f"detection{len(self.detections) + 1}"
        self.detections[id] = Detection(image, annotation.entity, annotation.part, annotation.label, annotation.box, person_id, posture)
        return id

    def person(self, image, frame, annotation):
        joints = frame.keypoints[annotation.entity]
        pose = posture(joints)
        head = joints["Head"]
        height, width = frame.rgb.shape[:2]
        head_seen = 0 <= head.u < width and 0 <= head.v < height and not head.occluded
        recognised = annotation.entity in self.enrolled and head_seen
        person_id = annotation.entity if recognised else None
        found = {"id": self.detect(image, annotation, person_id, pose), "box": list(annotation.box), "posture": pose}
        if person_id:
            found.update(name=self.enrolled[person_id], person_id=person_id)
        return found


def visible(frame, annotation):
    return miss(frame, annotation) is None


def miss(frame, annotation):
    x_min, y_min, x_max, y_max = annotation.box
    pixels = (x_max - x_min) * (y_max - y_min)
    if pixels < MIN_BOX_PX:
        return {"gate": "size", "px": pixels, "limit": MIN_BOX_PX}
    if annotation.visible < MIN_VISIBLE:
        return {"gate": "occlusion", "fraction": round(annotation.visible, 3), "limit": MIN_VISIBLE}
    lit = brightness(frame, annotation)
    if lit < MIN_BRIGHTNESS:
        return {"gate": "brightness", "value": round(float(lit), 1), "limit": MIN_BRIGHTNESS}
    return None


def brightness(frame, annotation):
    """The light on a thing's own pixels, and where its surface shows none (metal, black), the light around it in its box."""
    x_min, y_min, x_max, y_max = annotation.box
    lit = frame.light[annotation.mask]
    around = np.nanmean(frame.light[y_min : y_max + 1, x_min : x_max + 1])
    return float(np.mean(np.where(np.isnan(lit), around, lit)))


def posture(joints):
    torso = joints["Head"].position - joints["Hip"].position
    thigh = joints["L_Calf"].position - joints["L_Thigh"].position
    if not upright(torso):
        return "lying"
    return "standing" if upright(thigh) else "sitting"


def upright(segment):
    return abs(segment[2]) >= UPRIGHT_COSINE * segment.GetLength()
