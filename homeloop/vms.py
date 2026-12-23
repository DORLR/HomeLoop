import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from PIL import Image

from homeloop.sim.feed import grab

FPS = 2
RESOLUTION = (640, 360)
WATCHED_S = 2.0
PAGE = """<!doctype html>
<title>VMS</title>
<style>
body { margin: 0; padding: 8px 16px; background: #111; color: #ddd; font: 13px system-ui, sans-serif; }
h2 { margin: 16px 0 8px; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; color: #888; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 8px; }
figure { margin: 0; position: relative; cursor: zoom-in; outline: 2px solid #2f7d55; outline-offset: -2px; }
figure.debug { outline: 2px dashed #777; }
figure.big { grid-column: 1 / -1; cursor: zoom-out; }
img { display: block; width: 100%; background: #000; }
figcaption { position: absolute; left: 6px; top: 4px; padding: 1px 6px; background: #000a; }
.mode { position: absolute; right: 6px; top: 4px; padding: 1px 6px; background: #000a; }
.legend { margin: 10px 0 0; color: #888; font-size: 11px; }
.legend b { color: #2f7d55; }
.legend i { color: #aaa; font-style: normal; }
</style>
<p class="legend"><b>solid green</b> = the agent can use this camera &nbsp;·&nbsp; <i>dashed grey</i> = debug only, hidden from the agent &nbsp;·&nbsp; 👁 open &nbsp; 👤 people masked &nbsp; ⛔ blocked</p>
{sections}
<script>
for (const figure of document.querySelectorAll("figure")) {
  const img = figure.querySelector("img");
  const watched = () => !document.hidden && (!document.querySelector("figure.big") || figure.classList.contains("big"));
  const next = () => setTimeout(() => (watched() ? (img.src = img.dataset.src + "?" + Date.now()) : next()), {interval_ms});
  img.onload = img.onerror = next;
  figure.onclick = () => figure.classList.toggle("big");
  next();
}
</script>
"""


class VMS:
    def __init__(self, open_feeds, port):
        self.server = ThreadingHTTPServer(("", port), Handler)
        self.server.vms = self
        self.groups = open_feeds("vms", RESOLUTION)
        self.feeds = [feed for feeds in self.groups.values() for feed in feeds]
        self.requested = {}
        self.latest = (grab(self.feeds), {})
        self.next_s = time.monotonic() + 1 / FPS
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def observe(self, _home):
        now = time.monotonic()
        watched = [feed for feed in self.feeds if feed.name in self.requested and now - self.requested[feed.name] < WATCHED_S]
        if now < self.next_s or not watched:
            return
        frames, jpegs = self.latest
        fresh = grab(watched)
        self.latest = ({**frames, **fresh}, {name: jpeg for name, jpeg in jpegs.items() if name not in fresh})
        self.next_s = time.monotonic() + 1 / FPS

    def jpeg(self, name):
        frames, jpegs = self.latest
        if name not in jpegs:
            buffer = io.BytesIO()
            Image.fromarray(frames[name]).save(buffer, "JPEG", quality=80)
            jpegs[name] = buffer.getvalue()
        return jpegs[name]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        for feed in self.feeds:
            feed.close()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        vms = self.server.vms
        path = urlsplit(self.path).path
        name = path[1:].removesuffix(".jpg")
        if path == "/":
            self.reply("text/html", page(vms.groups))
        elif path.endswith(".jpg") and name in vms.latest[0]:
            vms.requested[name] = time.monotonic()
            self.reply("image/jpeg", vms.jpeg(name))
        else:
            self.send_error(404)

    def reply(self, kind, body):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


PRIVACY_ICON = {"none": "\N{EYE}", "mask_people": "\N{BUST IN SILHOUETTE}", "block": "\N{NO ENTRY}"}


def figure(feed):
    mode = f'<span class="mode">{PRIVACY_ICON.get(feed.privacy, "")} {feed.privacy}</span>' if feed.privacy else ""
    return (f'<figure class="{"" if feed.agent else "debug"}"><img data-src="/{feed.name}.jpg">'
            f'<figcaption>{feed.name}</figcaption>{mode}</figure>')


def page(groups):
    sections = "".join(
        f'<h2>{group}</h2><div class="grid">'
        + "".join(figure(feed) for feed in feeds)
        + "</div>"
        for group, feeds in groups.items()
    )
    return PAGE.replace("{sections}", sections).replace("{interval_ms}", str(1000 // FPS)).encode()
