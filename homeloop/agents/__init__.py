from importlib import import_module

from homeloop import config
from homeloop.errors import SkillFailed


class Idle:
    def run(self, home, wake_event, skills, act):
        pass


class Scripted:
    """Knows what should work, so a failed skill means the simulator is broken. Acts through the skills like any agent,
    but knows the home, so it goes where things are instead of searching for them."""

    def __init__(self, module):
        self.module = module

    def run(self, home, wake_event, skills, act):
        def demand(skill, **args):
            result = act(skill, **args)
            if result.error:
                raise SkillFailed(f"{skill}: {result.error}")
            return result

        return self.module.run(home, wake_event, skills, demand)


def build(name, task, records, cost_aware=False, no_images=False):
    settings = config.agent(name)
    if settings.agent == "idle":
        return Idle()
    if settings.agent == "scripted":
        return Scripted(import_module(f"homeloop.agents.scripted.{config.family('tasks', task)}.{task}"))
    from homeloop.agents.model import Model

    images = settings.images.model_copy(update={"enabled": settings.images.enabled and not no_images})
    settings = settings.model_copy(update={"cost_aware": settings.cost_aware or cost_aware, "images": images})
    return Model(settings, config.model(settings.model), records)
