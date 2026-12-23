import json
from dataclasses import replace

from homeloop.agents import prompts, providers
from homeloop.agents.interaction import BadReply, Finish, Interaction, Observation
from homeloop.records import Responses, fingerprint, images, public


class Model:
    def __init__(self, settings, profile, records):
        self.settings, self.profile, self.records = settings, profile, records
        self.role = prompts.load(settings.prompt, prompts.ROLE_BINDINGS)
        self.protocol = prompts.load(settings.tools.prompt, {"tool_schemas"})
        self.responses = Responses(records)
        self.records.write("model.json", {"settings": settings.model_dump(), "profile": profile.model_dump()})
        self.conversation = providers.build(settings, profile, self.responses)

    def offered(self, skill):
        if not self.settings.cost_aware:
            return skill
        return replace(skill, description=f"{skill.description} Skill cost: {json.dumps(skill.cost)}.")

    def run(self, home, wake_event, skills, act):
        catalogue = {name: self.offered(skill) for name, skill in skills.items()}
        interaction = Interaction(self.settings.tools, catalogue)
        system = prompts.render(self.role, self.protocol, self.settings.images.enabled, interaction.prompt_schemas())
        self.records.write("agent.json", {"settings": self.settings.model_dump(), "model": self.profile.model_dump(),
                                          "system_prompt": system, "skills": catalogue,
                                          "prompt_version": fingerprint({"role": self.role.template,
                                                                         "protocol": self.protocol.template}),
                                          "rendered_prompt_sha256": fingerprint(system),
                                          "tool_schema_version": fingerprint(interaction.catalogue),
                                          "tool_names": interaction.names})
        self.conversation.open(system, interaction)
        observations = [Observation(prompts.house_description(home)), Observation(json.dumps(wake_event))]
        bad_replies = 0
        for turn in range(1, self.settings.max_requests + 1):
            self.records.turn = turn
            self.records.append("observations.jsonl", {"observations": [
                {"text": observation.text, "images": observation.images, "call_id": observation.call_id,
                 "error": observation.error} for observation in observations]})
            reply = self.conversation.send(observations)
            if reply.stop != "completed":
                return reply.stop
            try:
                decision = interaction.decode(reply)
            except BadReply as error:
                bad_replies += 1
                self.records.append("decisions.jsonl", {"thought": reply.thought, "error": str(error),
                                                        "validation": "rejected", "executed": False})
                observations = [Observation(json.dumps({"error": str(error)}), call_id=call.id, error=True)
                                for call in reply.calls] or [Observation(json.dumps({"error": str(error)}), error=True)]
            else:
                if isinstance(decision, Finish):
                    self.records.write("final.json", {"turn": turn, "thought": reply.thought,
                                                      "text": decision.text})
                    return "completed"
                self.records.append("decisions.jsonl", {"thought": reply.thought, "skill": decision.name,
                                                        "args": decision.arguments})
                bad_replies = 0 if decision.name in skills else bad_replies + 1
                result = act(decision.name, **decision.arguments)
                observations = [self.observation(result, decision.id)]
            if bad_replies >= self.settings.max_bad_replies:
                return "bad_reply_limit"
        return "request_limit"

    def observation(self, result, call_id):
        metadata, pictures = {}, []
        for image in images(result):
            self.records.image(image)
            if self.settings.images.enabled:
                picture, description = self.records.model_image(image, self.settings.images.max_side, self.settings.images.encoding)
                pictures.append(picture)
                metadata[image.id] = description
            else:
                metadata[image.id] = {"id": image.id}
        data = public(result, image=lambda image: metadata[image.id])
        if not self.settings.cost_aware:
            del data["cost"]
        return Observation(json.dumps(data, allow_nan=False), tuple(pictures), call_id, result.error is not None)

    def close(self):
        self.conversation.close()
