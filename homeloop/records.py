import io
import json
import os
import select
import sys
import threading
import uuid
from contextlib import contextmanager
from dataclasses import fields
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic

from PIL import Image as Picture

from homeloop.contracts import Image, Result, Skill


def public(value, image=lambda item: {"id": item.id}):
    if isinstance(value, Image):
        return image(value)
    if isinstance(value, (Result, Skill)):
        return {field.name: public(getattr(value, field.name), image) for field in fields(value)}
    if isinstance(value, dict):
        return {key: public(item, image) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [public(item, image) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"cannot serialize {type(value).__name__}")


def images(value):
    if isinstance(value, Image):
        return [value]
    if isinstance(value, Result):
        return images(value.data)
    if isinstance(value, dict):
        return [image for item in value.values() for image in images(item)]
    if isinstance(value, (list, tuple)):
        return [image for item in value for image in images(item)]
    return []


QUALITY = 90


def tee(source, terminal, log, draining):
    """Recording outlives mirroring; closing the read end turns a dead pump into the episode's error."""
    try:
        while True:
            if select.select([source], [], [], 0.05)[0]:
                chunk = os.read(source, 65536)
                if not chunk:
                    return
                log.write(chunk)
                log.flush()
                try:
                    while terminal is not None and chunk:
                        chunk = chunk[os.write(terminal, chunk):]
                except OSError as error:
                    log.write(f"[terminal closed: {error}]\n".encode())
                    terminal = None
            elif draining.is_set():
                return
    finally:
        os.close(source)


class Records:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "frames").mkdir()
        self.saved_images = set()
        self.turn = None
        self.episode_id = uuid.uuid4().hex
        self.sequence = 0
        self.started = monotonic()
        self.sim_clock = lambda: None
        self.context = {}

    def stamp(self):
        return {"episode_id": self.episode_id, "wall_time": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": monotonic() - self.started, "sim_s": self.sim_clock(),
                "turn": self.turn, **self.context}

    @contextmanager
    def scope(self, **context):
        previous = self.context
        self.context = {**previous, **context}
        try:
            yield
        finally:
            self.context = previous

    @contextmanager
    def console(self):
        """Both descriptors, since the simulator and the provider worker write past sys.stdout."""
        log = (self.directory / "console.log").open("wb")
        source, sink = os.pipe()
        terminal = os.dup(1), os.dup(2)
        os.dup2(sink, 1)
        os.dup2(sink, 2)
        os.close(sink)
        draining = threading.Event()
        pump = threading.Thread(target=tee, args=(source, terminal[0], log, draining))
        pump.start()
        try:
            yield
        finally:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os.dup2(terminal[0], 1)
                os.dup2(terminal[1], 2)
                draining.set()
                pump.join()
                os.close(terminal[0])
                os.close(terminal[1])
                log.close()

    def image(self, image):
        path = Path("frames") / f"{image.id}.{image.media_type.removeprefix('image/')}"
        if image.id not in self.saved_images:
            (self.directory / path).write_bytes(image.data)
            self.saved_images.add(image.id)
        return {"id": image.id, "file": str(path), "sha256": sha256(image.data).hexdigest(),
                "bytes": len(image.data), "mime_type": image.media_type}

    def encode(self, value):
        return public(value, self.image)

    def write(self, name, value):
        path = self.directory / name
        pending = path.with_name(path.name + ".tmp")
        pending.write_text(json.dumps(self.encode(value), indent=2, allow_nan=False) + "\n")
        pending.replace(path)

    def append(self, name, value):
        self.sequence += 1
        row = {**self.stamp(), "sequence": self.sequence, **self.encode(value)}
        with (self.directory / name).open("a") as target:
            target.write(json.dumps(row, allow_nan=False) + "\n")
        return row

    def event(self, kind, **data):
        return self.append("events.jsonl", {"kind": kind, **data})

    def manifest(self):
        files = []
        for path in sorted(self.directory.rglob("*")):
            if path.is_file() and path.name not in ("manifest.json", "wandb.txt"):
                digest = sha256()
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                files.append({"file": str(path.relative_to(self.directory)), "bytes": path.stat().st_size,
                              "sha256": digest.hexdigest()})
        self.write("manifest.json", {"schema_version": 1, "episode_id": self.episode_id, "files": files})

    def model_image(self, image, max_side, encoding="png"):
        self.image(image)
        with Picture.open(io.BytesIO(image.data)) as picture:
            original = picture.size
            picture.thumbnail((max_side, max_side))
            target = io.BytesIO()
            if encoding == "jpeg":
                picture.convert("RGB").save(target, format="JPEG", quality=QUALITY)
            else:
                picture.save(target, format="PNG")
            metadata = {"id": image.id, "original_size": list(original), "input_size": list(picture.size)}
        prepared = Image(f"{image.id}-input", target.getvalue(), f"image/{encoding}")
        return prepared, metadata


class Responses:
    def __init__(self, records):
        self.records = records
        self.count = 0

    def request(self, payload, send):
        self.count += 1
        request_id = f"request{self.count}"
        with self.records.scope(request_id=request_id):
            return self._request(payload, send)

    def _request(self, payload, send):
        self.records.append("requests.jsonl", {"request": payload})
        start = monotonic()
        try:
            response = send(lambda event: self.records.append("transport.jsonl", event))
        except BaseException as error:
            self.records.append("responses.jsonl", {
                "error_type": getattr(error, "error_type", type(error).__name__),
                "status": getattr(error, "status_code", None), "code": getattr(error, "code", None),
                "error": str(error), "provider_request_id": getattr(error, "request_id", None),
                "latency_s": monotonic() - start,
            })
            raise
        self.records.append("responses.jsonl", {"response": response,
                                                "latency_s": monotonic() - start})
        return response


def fingerprint(value):
    text = value if isinstance(value, str) else json.dumps(public(value), sort_keys=True, allow_nan=False)
    return sha256(text.encode()).hexdigest()
