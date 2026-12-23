import base64
from typing import Literal

from pydantic import Field

from homeloop.config import Settings
from homeloop.errors import ProviderError
from homeloop.records import public
from homeloop.agents.interaction import Call, Reply
from homeloop.agents.providers.transport import Client


class Options(Settings):
    image_detail: Literal["auto", "low", "high"] = "high"
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] | None = None
    reasoning_summary: Literal["auto", "concise", "detailed"] | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)


STOPS = {"max_output_tokens": "truncated", "content_filter": "refusal"}


class Conversation:
    def __init__(self, settings, profile, responses, key):
        self.settings, self.profile, self.responses = settings, profile, responses
        self.options = Options.model_validate(settings.provider_options)
        if self.options.temperature is not None and self.options.reasoning_effort not in (None, "none"):
            raise ValueError("temperature requires reasoning_effort: none")
        if profile.model == "gpt-6-astra" and self.options.reasoning_effort == "none":
            raise ValueError("gpt-6-astra does not support reasoning_effort: none")
        self.client = Client("openai", key, profile.base_url or "https://api.openai.com/v1",
                             settings.timeout_s, settings.max_retries)

    def open(self, system, interaction):
        instructions = {"type": "input_text", "text": system, "prompt_cache_breakpoint": {"mode": "explicit"}}
        self.history = [{"role": "developer", "content": [instructions]}]
        self.parameters = {"model": self.profile.model, "store": True,
                           "prompt_cache_options": {"mode": "implicit", "ttl": "30m"},
                           "max_output_tokens": self.settings.max_output_tokens,
                           "include": ["reasoning.encrypted_content"]}
        if interaction.native_tools:
            self.parameters.update(tools=[dict(tool, type="function", strict=False) for tool in interaction.native_tools],
                                   parallel_tool_calls=False)
        reasoning = {key: value for key, value in {"effort": self.options.reasoning_effort,
                                                    "summary": self.options.reasoning_summary}.items() if value is not None}
        if reasoning:
            self.parameters["reasoning"] = reasoning
        if self.options.temperature is not None:
            self.parameters["temperature"] = self.options.temperature

    def send(self, observations):
        for observation in observations:
            if observation.call_id is not None:
                self.history.append({"type": "function_call_output", "call_id": observation.call_id,
                                     "output": observation.text})
                content = []
            else:
                content = [{"type": "input_text", "text": observation.text}]
            for image in observation.images:
                content.extend([{"type": "input_text", "text": f"Pixels for {image.id.removesuffix('-input')}"},
                                {"type": "input_image", "image_url": image, "detail": self.options.image_detail}])
            if content:
                self.history.append({"role": "user", "content": content})
        payload = dict(self.parameters, input=self.history)
        try:
            response = self.responses.request(payload, lambda emit: self.client.create(public(payload, data_url), emit))
        except ProviderError as error:
            if error.code == "context_length_exceeded":
                return Reply(stop="context_limit")
            raise
        self.history.extend(response.get("output", []))
        if response["status"] != "completed":
            reason = (response.get("incomplete_details") or {}).get("reason", response["status"])
            return Reply(stop=STOPS.get(reason, reason))
        calls, text, thought = [], [], []
        for item in response["output"]:
            if item["type"] == "function_call":
                calls.append(Call(item["call_id"], item["name"], item["arguments"]))
            elif item["type"] == "reasoning":
                thought.extend(summary["text"] for summary in item["summary"])
            elif item["type"] == "message":
                for content in item["content"]:
                    if content["type"] == "refusal":
                        return Reply(stop="refusal")
                    if content["type"] == "output_text":
                        text.append(content["text"])
        return Reply("\n".join(text), tuple(calls), thought="\n\n".join(thought))

    def close(self):
        self.client.close()


def data_url(image):
    return f"data:{image.media_type};base64," + base64.b64encode(image.data).decode("ascii")
