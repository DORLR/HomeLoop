import base64
from typing import Literal

from homeloop.config import Settings
from homeloop.errors import ProviderError
from homeloop.records import public
from homeloop.agents.interaction import Call, Reply
from homeloop.agents.providers.transport import Client


class Options(Settings):
    thinking: Literal["adaptive", "disabled"] = "adaptive"
    effort: Literal["low", "medium", "high", "max"] = "medium"
    cache_ttl: Literal["5m", "1h"] = "5m"


STOPS = {"max_tokens": "truncated", "refusal": "refusal", "model_context_window_exceeded": "context_limit"}
THINKING = {"adaptive": {"type": "adaptive", "display": "summarized"}, "disabled": {"type": "disabled"}}


class Conversation:
    def __init__(self, settings, profile, responses, key):
        self.settings, self.profile, self.responses = settings, profile, responses
        self.options = Options.model_validate(settings.provider_options)
        self.client = Client("anthropic", key, profile.base_url or "https://api.anthropic.com",
                             settings.timeout_s, settings.max_retries)

    def open(self, system, interaction):
        self.history = []
        cache = {"type": "ephemeral", "ttl": self.options.cache_ttl}
        self.parameters = {"model": self.profile.model, "max_tokens": self.settings.max_output_tokens,
                           "system": [{"type": "text", "text": system, "cache_control": cache}],
                           "cache_control": cache}
        if interaction.native_tools:
            self.parameters["tools"] = [{"name": tool["name"], "description": tool["description"],
                                         "input_schema": tool["parameters"]}
                                        for tool in interaction.native_tools]
            self.parameters["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        self.parameters["thinking"] = THINKING[self.options.thinking]
        self.parameters["output_config"] = {"effort": self.options.effort}

    def send(self, observations):
        results, content = [], []
        for observation in observations:
            blocks = [{"type": "text", "text": observation.text}]
            for image in observation.images:
                blocks.extend([{"type": "text", "text": f"Pixels for {image.id.removesuffix('-input')}"},
                               {"type": "image", "source": {"type": "base64", "media_type": image.media_type, "data": image}}])
            if observation.call_id is not None:
                results.append({"type": "tool_result", "tool_use_id": observation.call_id,
                                "is_error": observation.error, "content": blocks})
            else:
                content.extend(blocks)
        if self.history and self.history[-1]["role"] == "user":
            self.history[-1]["content"].extend(results + content)
        else:
            self.history.append({"role": "user", "content": results + content})
        payload = dict(self.parameters, messages=self.history)
        try:
            response = self.responses.request(payload, lambda emit: self.client.create(
                public(payload, lambda image: base64.b64encode(image.data).decode("ascii")), emit))
        except ProviderError as error:
            if error.status_code == 400 and str(error).startswith("prompt is too long"):
                return Reply(stop="context_limit")
            raise
        if response["content"]:
            self.history.append({"role": "assistant", "content": response["content"]})
        if response["stop_reason"] not in ("end_turn", "tool_use"):
            return Reply(stop=STOPS.get(response["stop_reason"], response["stop_reason"] or "incomplete"))
        calls, text, thought = [], [], []
        for block in response["content"]:
            if block["type"] == "tool_use":
                calls.append(Call(block["id"], block["name"], block["input"]))
            elif block["type"] == "text":
                text.append(block["text"])
            elif block["type"] == "thinking":
                thought.append(block["thinking"])
        return Reply("\n".join(text), tuple(calls), thought="\n".join(thought))

    def close(self):
        self.client.close()
