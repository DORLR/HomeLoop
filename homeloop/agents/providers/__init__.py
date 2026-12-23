import os
from importlib import import_module

from dotenv import load_dotenv

from homeloop import config

PROVIDERS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}


def build(settings, profile, responses):
    if settings.images.enabled and not profile.capabilities.image_input:
        raise ValueError("this model does not support image input")
    if not profile.capabilities.native_tools:
        raise ValueError("this model does not support native tools")
    load_dotenv(config.CONFIGS.parent / ".env", override=False)
    key_name = profile.api_key_env or PROVIDERS[profile.provider]
    key = os.environ.get(key_name, "").strip()
    if not key:
        raise ValueError(f"set {key_name} in the environment or repository-root .env")
    module = import_module(f"homeloop.agents.providers.{profile.provider}")
    conversation = module.Conversation(settings, profile, responses, key)
    responses.records.write("provider.json", conversation.client.metadata)
    return conversation
