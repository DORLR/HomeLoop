from homeloop.agents.interaction import Call, Reply
from typing import Literal

from pydantic import Field

from homeloop.config import Settings
from homeloop.errors import ProviderError
from homeloop.agents.providers.openai import data_url
from homeloop.agents.providers.transport import Client
from homeloop.records import public


class Options(Settings):
    image_detail: Literal["auto", "low", "high"] | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    reasoning_effort: str | None = None
    hosts: list[str] | None = None


STOPS = {"length": "truncated", "content_filter": "refusal"}


class Conversation:
    def __init__(self, settings, profile, responses, key):
        if not profile.base_url or not profile.api_key_env:
            raise ValueError("a compatible endpoint requires base_url and api_key_env in its model profile")
        self.settings, self.profile, self.responses = settings, profile, responses
        self.options = Options.model_validate(settings.provider_options)
        self.client = Client("openai_compatible", key, profile.base_url,
                             settings.timeout_s, settings.max_retries)

    def open(self, system, interaction):
        self.history = [{"role": "system", "content": system}]
        self.parameters = {"model": self.profile.model, "max_tokens": self.settings.max_output_tokens}
        if interaction.native_tools:
            self.parameters["tools"] = [{"type": "function", "function": tool} for tool in interaction.native_tools]
            self.parameters["parallel_tool_calls"] = False
        if self.options.temperature is not None:
            self.parameters["temperature"] = self.options.temperature
        if self.options.top_p is not None:
            self.parameters["top_p"] = self.options.top_p
        if self.options.reasoning_effort is not None:
            self.parameters["reasoning_effort"] = self.options.reasoning_effort
        if self.options.hosts is not None:
            # a router serves one model from several hosts, and they differ in how they type tool arguments
            self.parameters["provider"] = {"order": self.options.hosts, "allow_fallbacks": False}

    def send(self, observations):
        for observation in observations:
            if observation.call_id is not None:
                self.history.append({"role": "tool", "tool_call_id": observation.call_id, "content": observation.text})
                content = []
            else:
                content = [{"type": "text", "text": observation.text}]
            for image in observation.images:
                url = {"url": image}
                if self.options.image_detail is not None:
                    url["detail"] = self.options.image_detail
                content.extend([{"type": "text", "text": f"Pixels for {image.id.removesuffix('-input')}"},
                                {"type": "image_url", "image_url": url}])
            if content:
                self.history.append({"role": "user", "content": content})
        payload = dict(self.parameters, messages=self.history)
        try:
            response = self.responses.request(payload, lambda emit: self.client.create(public(payload, data_url), emit))
        except ProviderError as error:
            if error.code == "context_length_exceeded":
                return Reply(stop="context_limit")
            raise
        choice = response["choices"][0]
        if choice["finish_reason"] == "error":
            raise ProviderError("GenerationError", message=str(choice.get("error") or "the host ended the reply with an error"))
        message = choice["message"]
        self.history.append(message)
        if message.get("refusal"):
            return Reply(stop="refusal")
        if choice["finish_reason"] not in ("stop", "tool_calls"):
            return Reply(stop=STOPS.get(choice["finish_reason"], choice["finish_reason"] or "incomplete"))
        calls = tuple(Call(call["id"], call["function"]["name"], call["function"]["arguments"])
                      for call in message.get("tool_calls") or ())
        return Reply(message.get("content") or "", calls, thought=message.get("reasoning_content") or message.get("reasoning") or "")

    def close(self):
        self.client.close()
