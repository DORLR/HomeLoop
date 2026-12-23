from pathlib import Path

import imageio

from homeloop.sim.feed import grab

FPS = 5


class Recording:
    def __init__(self, groups, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.feeds = [feed for feeds in groups.values() for feed in feeds]
        self.writers = {feed.name: imageio.get_writer(directory / f"{feed.name}.mp4", fps=FPS, macro_block_size=1) for feed in self.feeds}
        self.next_s = 0.0

    def observe(self, home):
        if home.time < self.next_s:
            return
        self.next_s += 1.0 / FPS
        for name, rgb in grab(self.feeds).items():
            self.writers[name].append_data(rgb)

    def close(self):
        for feed in self.feeds:
            feed.close()
        for writer in self.writers.values():
            writer.close()
