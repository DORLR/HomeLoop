"""What a model response cost: its token counts under one spelling, and their price at the rates in configs/prices.yaml."""


def usage_of(response, provider):
    """The counters every provider is compared on; each keeps its own spelling in the trace."""
    usage = response.get("usageMetadata" if provider == "gemini" else "usage") or {}
    if not usage:
        return None
    if provider == "gemini":
        thoughts = usage.get("thoughtsTokenCount")
        counts = {"input": usage.get("promptTokenCount"), "cached": usage.get("cachedContentTokenCount"),
                  "output": (usage.get("candidatesTokenCount") or 0) + (thoughts or 0), "reasoning": thoughts}
    elif provider == "anthropic":
        cached, written = usage.get("cache_read_input_tokens"), usage.get("cache_creation_input_tokens")
        counts = {"input": (usage.get("input_tokens") or 0) + (cached or 0) + (written or 0),
                  "cached": cached, "cache_write": written, "output": usage.get("output_tokens")}
    elif provider in ("openai", "openai_compatible"):
        native = provider == "openai"
        inputs = usage.get("input_tokens_details" if native else "prompt_tokens_details") or {}
        outputs = usage.get("output_tokens_details" if native else "completion_tokens_details") or {}
        counts = {"input": usage.get("input_tokens" if native else "prompt_tokens"),
                  "output": usage.get("output_tokens" if native else "completion_tokens"),
                  "cached": inputs.get("cached_tokens"), "cache_write": inputs.get("cache_write_tokens"),
                  "reasoning": outputs.get("reasoning_tokens")}
    else:
        raise ValueError(f"no token counts known for provider {provider!r}")
    return {name: counts.get(name) or 0 for name in ("input", "cached", "cache_write", "output", "reasoning")}


def dollars(rates, usage):
    if rates is None or usage is None:
        return None
    inputs, outputs = 1.0, 1.0
    surcharge = rates.get("long_context")
    if surcharge and usage["input"] > surcharge["above_input_tokens"]:
        inputs, outputs = surcharge["input"], surcharge["output"]
    plain = usage["input"] - usage["cached"] - usage["cache_write"]
    return (inputs * (plain * rates["input"] + usage["cached"] * rates["cached_input"] + usage["cache_write"] * rates["cache_write"])
            + outputs * usage["output"] * rates["output"]) / 1e6
