import numpy as np

from homeloop.sim.render import render_product

FXAA = {"/rtx/post/aa/op": 2, "/rtx-transient/post/aa/limitedOps": False}
SUBFRAMES = 8


class Feed:
    def __init__(self, kind, name, prim, resolution, agent=True, privacy=None):
        import omni.replicator.core as rep

        self.name = name
        self.agent = agent
        self.privacy = privacy
        self.product = render_product(kind, prim, resolution)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach(self.product)
        self.product.hydra_texture.set_updates_enabled(False)

    def close(self):
        self.annotator.detach()
        self.product.destroy()


def grab(feeds):
    import carb
    import omni.replicator.core as rep

    settings = carb.settings.get_settings()
    renderer = {key: settings.get(key) for key in FXAA}
    for key, value in FXAA.items():
        settings.set(key, value)
    for feed in feeds:
        feed.product.hydra_texture.set_updates_enabled(True)
    rep.orchestrator.step(rt_subframes=SUBFRAMES, delta_time=0.0, pause_timeline=False)
    frames = {feed.name: np.array(feed.annotator.get_data())[..., :3] for feed in feeds}
    for feed in feeds:
        feed.product.hydra_texture.set_updates_enabled(False)
    for key, value in renderer.items():
        settings.set(key, value)
    return frames
