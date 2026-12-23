from string import Template

from homeloop import config

ROLE_BINDINGS = {"observation_mode", "tool_instructions"}


def load(name, bindings):
    template = Template((config.CONFIGS / name).read_text())
    if not template.is_valid() or not set(template.get_identifiers()) <= bindings:
        raise ValueError(f"{name} has invalid placeholders; available: {sorted(bindings)}")
    return template


def house_description(home):
    return f"Rooms: {', '.join(sorted(home.rooms))}"


def render(role, protocol, images, schemas):
    if images:
        observation = ("Captures provide image IDs and pixels. Perception tools return detection IDs and boxes "
                       "in original-image pixels. Image observations report original and transmitted dimensions.")
    else:
        observation = ("Captures provide image IDs without pixels. Query the perception tools using these IDs "
                       "to obtain detections. You cannot inspect image appearance directly.")
    bindings = {"observation_mode": observation,
                "tool_instructions": protocol.substitute(tool_schemas=schemas).strip()}
    return role.substitute(bindings)
