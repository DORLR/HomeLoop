import base64
import json
from typing import Literal

from pydantic import Field

from homeloop.agents.interaction import Call, Reply
from homeloop.agents.providers.transport import Client
from homeloop.config import Settings
from homeloop.errors import ProviderError
from homeloop.records import public


class Options(Settings):
    temperature: float | None = Field(default=None, ge=0, le=2)
    thinking_level: Literal["low", "medium", "high"] | None = None
    include_thoughts: bool = True


STOPS = {"MAX_TOKENS": "truncated", "SAFETY": "refusal", "PROHIBITED_CONTENT": "refusal", "BLOCKLIST": "refusal",
         "SPII": "refusal", "RECITATION": "refusal"}
# A call the model botched is a bad reply it may retry, as unparseable arguments are on the other providers
MALFORMED = ("MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL")


class Conversation:
    def __init__(self, settings, profile, responses, key):
        self.settings, self.profile, self.responses = settings, profile, responses
        self.options = Options.model_validate(settings.provider_options)
        self.client = Client("gemini", key, profile.base_url or "https://generativelanguage.googleapis.com/v1beta",
                             settings.timeout_s, settings.max_retries)

    def open(self, system, interaction):
        self.history, self.pending = [], {}
        generation = {"maxOutputTokens": self.settings.max_output_tokens,
                      "thinkingConfig": {"includeThoughts": self.options.include_thoughts}}
        if self.options.thinking_level is not None:
            generation["thinkingConfig"]["thinkingLevel"] = self.options.thinking_level.upper()
        if self.options.temperature is not None:
            generation["temperature"] = self.options.temperature
        self.parameters = {"model": self.profile.model, "systemInstruction": {"parts": [{"text": system}]},
                           "generationConfig": generation}
        if interaction.native_tools:
            self.parameters["tools"] = [{"functionDeclarations": [
                {"name": tool["name"], "description": tool["description"], "parametersJsonSchema": tool["parameters"]}
                for tool in interaction.native_tools]}]
            self.parameters["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}

    def send(self, observations):
        parts = []
        for observation in observations:
            if observation.call_id is not None:
                call = self.pending.pop(observation.call_id)
                result = {"name": call["name"], "response": {
                    "error" if observation.error else "output": json.loads(observation.text)}}
                if call.get("id"):
                    result["id"] = call["id"]
                parts.append({"functionResponse": result})
            else:
                parts.append({"text": observation.text})
            for image in observation.images:
                parts.extend([{"text": f"Pixels for {image.id.removesuffix('-input')}"},
                              {"inlineData": {"mimeType": image.media_type, "data": image}}])
        if self.history and self.history[-1]["role"] == "user":
            self.history[-1]["parts"].extend(parts)
        else:
            self.history.append({"role": "user", "parts": parts})
        payload = dict(self.parameters, contents=self.history)
        try:
            response = self.responses.request(payload, lambda emit: self.client.create(
                public(payload, lambda image: base64.b64encode(image.data).decode("ascii")), emit))
        except ProviderError as error:
            if error.status_code == 400 and "exceeds the maximum number of tokens" in str(error):
                return Reply(stop="context_limit")
            raise
        candidates = response.get("candidates", [])
        if not candidates:
            return Reply(stop=response.get("promptFeedback", {}).get("blockReason", "empty_response"))
        candidate = candidates[0]
        if candidate.get("finishReason") in MALFORMED:
            return Reply()
        content = candidate.get("content", {"role": "model", "parts": []})
        if content.get("parts"):
            self.history.append(content)
        if candidate.get("finishReason") != "STOP":
            return Reply(stop=STOPS.get(candidate.get("finishReason"), candidate.get("finishReason", "incomplete")))
        calls, text, thought = [], [], []
        for index, part in enumerate(content.get("parts", [])):
            if "functionCall" in part:
                call = part["functionCall"]
                call_id = call.get("id") or f"turn{len(self.history)}-call{index}"
                self.pending[call_id] = call
                calls.append(Call(call_id, call["name"], call.get("args", {})))
            elif "text" in part:
                (thought if part.get("thought") else text).append(part["text"])
        return Reply("\n".join(text), tuple(calls), thought="\n".join(thought))

    def close(self):
        self.client.close()
