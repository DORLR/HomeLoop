import os
import resource

from isaacsim import SimulationApp

# A home's assets and their textures open more files than the default soft limit of 1024
resource.setrlimit(resource.RLIMIT_NOFILE, (resource.getrlimit(resource.RLIMIT_NOFILE)[1],) * 2)

headless = "DISPLAY" not in os.environ
app = SimulationApp({"headless": headless, "disable_viewport_updates": True, "extra_args": [
    "--/exts/omni.services.transport.server.http/http/enabled=false",
    "--/rtx/raytracing/fractionalCutoutOpacity=true",
    "--/rtx/translucency/maxRefractionBounces=32",
]})

import carb

# Isaac's own log file; each read returns what it wrote since the last
log = open(carb.settings.get_settings().get("/log/file"), "rb")


def stream():
    """Render the viewport, livestreamed when there is no display; only the console watches it."""
    from isaacsim.core.utils.extensions import enable_extension
    from omni.kit.viewport.utility import get_active_viewport

    get_active_viewport().updates_enabled = True
    if headless:
        enable_extension("omni.services.livestream.nvcf")


def close(status):
    """End the process with this exit status: SimulationApp.close never returns, and exits with the status Kit was asked to quit with."""
    import omni.kit.app

    omni.kit.app.get_app().post_quit(status)
    app.close()
