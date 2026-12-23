"""Evaluator-only evidence, kept separate from observations delivered to agents."""

from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from homeloop.records import public

RUNTIME_FIELDS = (
    "at", "yaw_deg", "tilt_deg", "density", "litres", "temperature_c", "burning", "full", "moisture",
    "open", "unavailable", "fault", "activity", "awake", "pressing", "holding", "angles", "target",
    "heading_deg", "route", "travelled", "gaze_target", "aiming", "look", "started_s",
)


def value(item):
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, np.generic):
        return item.item()
    if isinstance(item, Path):
        return str(item)
    if isinstance(item, BaseModel):
        return item.model_dump(mode="json")
    if is_dataclass(item):
        return {field.name: value(getattr(item, field.name)) for field in fields(item)}
    if isinstance(item, dict):
        return {key: value(nested) for key, nested in item.items()}
    if isinstance(item, (list, tuple)):
        return [value(nested) for nested in item]
    if type(item).__module__.startswith("pxr.Gf"):
        return [value(nested) for nested in item]
    return public(item)


def snapshot(home, world):
    entities = {}
    for id, entity in home.entities.items():
        names = set(world["entities"][id]) - {"class"} | set(RUNTIME_FIELDS)
        state = {}
        for name in sorted(names):
            if hasattr(entity, name):
                field = getattr(entity, name)
                if not callable(field):
                    state[name] = value(field)
        state["class"] = f"{type(entity).__module__}.{type(entity).__name__}"
        if hasattr(entity, "state"):
            state["device_state"] = value(entity.state())
        if hasattr(entity, "carrying"):
            state["carrying"] = entity.carrying.object.id if entity.carrying else None
        if hasattr(entity, "axes"):
            state["axes"] = {name: {"value": axis.value, "target": axis.target} for name, axis in entity.axes.items()}
        if hasattr(entity, "joints") and callable(entity.joints):
            state["joints"] = value(entity.joints())
        elif hasattr(entity, "joints"):
            state["joints"] = [{"name": joint.name, "open": joint.open, "position": joint.position, "open_at": joint.open_at} for joint in entity.joints]
        if entity.prim:
            bounds = home.bounds(entity)
            if not bounds.IsEmpty():
                state["bounds"] = value([bounds.GetMin(), bounds.GetMax()])
        entities[id] = state
    return {"entities": entities}


def diff(before, after, path=()):
    changes = []
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            target = (*path, key)
            if key not in after:
                changes.append({"op": "remove", "path": list(target)})
            elif key not in before:
                changes.append({"op": "set", "path": list(target), "value": after[key]})
            else:
                changes.extend(diff(before[key], after[key], target))
    elif before != after:
        changes.append({"op": "set", "path": list(path), "value": after})
    return changes


class GroundTruth:
    def __init__(self, records, home, world):
        self.records, self.home, self.world = records, home, world
        self.previous = None
        self.index = 0
        self.checkpoint("initial")

    def checkpoint(self, reason):
        state = snapshot(self.home, self.world)
        self.index += 1
        row = {"state_id": self.index, "reason": reason}
        if self.previous is None or reason == "final":
            row["state"] = state
        else:
            row["base_state_id"] = self.index - 1
            row["changes"] = diff(self.previous, state)
        self.records.append("states.jsonl", row)
        self.previous = state

    def notify(self, entity, kind, data):
        self.records.event("environment_event", entity=entity.id, event=kind, data=value(data))


class Frames(dict):
    def __init__(self, records):
        super().__init__()
        self.records = records

    def __setitem__(self, id, frame):
        super().__setitem__(id, frame)
        if not self.records:
            return
        self.records.image(frame.image)
        arrays = {"light": frame.light}
        if frame.depth is not None:
            arrays["depth"] = frame.depth
        for index, annotation in enumerate(frame.annotations):
            arrays[f"mask_{index}"] = annotation.mask
        path = Path("frames") / f"{id}-truth.npz"
        np.savez_compressed(self.records.directory / path, **arrays)
        self.records.append("captures.jsonl", {
            "image": frame.image, "arrays": str(path),
            "pose": value(frame.pose), "projection": value(frame.projection),
            "annotations": [{"entity": a.entity, "part": a.part, "label": a.label, "box": value(a.box),
                             "visible": value(a.visible), "mask": f"mask_{i}"} for i, a in enumerate(frame.annotations)],
            "keypoints": value(frame.keypoints),
        })


class Detections(dict):
    def __init__(self, records):
        super().__init__()
        self.records = records

    def __setitem__(self, id, detection):
        super().__setitem__(id, detection)
        if self.records:
            self.records.append("detections.jsonl", {"id": id, **value(detection)})
