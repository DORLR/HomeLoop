import inspect
from functools import wraps

from pydantic import ConfigDict, TypeAdapter, ValidationError, validate_call

from homeloop.contracts import Result, Skill
from homeloop.errors import SkillFailed


def granted_skills(services, costs, withheld=()):
    """The priced skills of every service an agent is granted; a withheld service keeps working in the home, unreachable."""
    if set(withheld) - set(services):
        raise ValueError(f"no service to withhold named {sorted(set(withheld) - set(services))}; the home runs {sorted(services)}")
    return {
        name: getattr(services[name.split(".")[0]], name.split(".")[1])
        for name in costs["skills"] if name.split(".")[0] not in withheld
    }


def describe_skills(skills, costs):
    return {name: Skill(documented(name, method),
                        TypeAdapter(inspect.unwrap(method)).json_schema(),
                        costs["skills"][name])
            for name, method in skills.items()}


def documented(name, method):
    doc = inspect.getdoc(method)
    if not doc:
        raise ValueError(f"skill {name} has no docstring to describe it to an agent")
    return doc


def call_skill(skills, costs, event_queue, skill_name, args, records=None):
    def event(kind, **data):
        if records:
            records.event(kind, **data)

    if skill_name not in skills:
        event("validation", status="rejected", reason="unknown_skill", executed=False)
        return Result({}, f"no skill {skill_name!r}", 0, event_queue.drain())
    skill_cost = costs["skills"][skill_name]
    entered = False

    @wraps(skills[skill_name])
    def invoke(*positional, **keywords):
        nonlocal entered
        entered = True
        event("validation", status="accepted")
        event("service_started", family=skill_name.split(".")[0], skill=skill_name,
              arguments=inspect.signature(skills[skill_name]).bind(*positional, **keywords).arguments)
        return skills[skill_name](*positional, **keywords)

    try:
        data = validate_call(config=ConfigDict(allow_inf_nan=False))(invoke)(**args)
    except ValidationError as error:
        event("validation", status="rejected", errors=error.errors(include_url=False, include_context=False, include_input=False),
              phase="service" if entered else "arguments", executed=entered)
        return Result({}, badly_typed(error), cost_of(skill_cost, {}), event_queue.drain())
    except SkillFailed as error:
        event("service_completed", success=False, error_type=type(error).__name__, error=str(error))
        return Result({}, str(error), cost_of(skill_cost, {}), event_queue.drain())
    event("service_completed", success=True,
          cost_inputs={key: data[key] for key in data if isinstance(skill_cost, dict) and key in skill_cost})
    event_queue.home.advance(costs["seconds"].get(skill_name, 0.0))
    return Result(reported(skill_cost, data), None, cost_of(skill_cost, data), event_queue.drain())


def badly_typed(error):
    """What the caller got wrong, in the caller's own terms: no validator class names, links, or tracebacks."""
    return "; ".join(f"{'.'.join(str(part) for part in item['loc']) or 'arguments'}={item['input']!r}: {item['msg']}"
                     for item in error.errors(include_url=False, include_context=False))


def quote(skills, costs, skill_name, args):
    """What a call will cost before it runs: a priced field is also a method of its service, answered from the arguments."""
    if skill_name not in skills:
        return 0
    skill_cost = costs["skills"][skill_name]
    if not isinstance(skill_cost, dict):
        return skill_cost
    service, priced = skills[skill_name].__self__, {}
    for field in skill_cost.keys() - {"cost"}:
        method = getattr(service, field)
        wanted = inspect.signature(method).parameters.keys() & args.keys()
        try:
            priced[field] = method(**{name: args[name] for name in wanted})
        except (SkillFailed, TypeError):
            continue
    return cost_of(skill_cost, priced)


def cost_of(skill_cost, data):
    if not isinstance(skill_cost, dict):
        return skill_cost
    extras = (extra(field, amounts, data.get(field)) for field, amounts in skill_cost.items() if field != "cost")
    return skill_cost["cost"] + sum(extras)


def extra(field, amounts, value):
    if value is None:
        return 0
    if value not in amounts:
        raise ValueError(f"no cost for {field} {value!r}")
    return amounts[value]


def reported(skill_cost, data):
    priced = skill_cost.keys() - {"cost"} if isinstance(skill_cost, dict) else set()
    return {field: value for field, value in data.items() if field not in priced}


def call_record(sim_s, skill, args, result):
    return {"sim_s": sim_s, "skill": skill, "args": args, "data": result.data,
            "error": result.error, "cost": result.cost, "events": result.events}
