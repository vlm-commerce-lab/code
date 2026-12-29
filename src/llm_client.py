"""Provider-independent client (any OpenAI-compatible API) and response helpers.

Settings come from environment variables:
    LLM_PROVIDER     openai (default), gemini, or custom
    LLM_MODEL        model ID (default depends on the provider)
    LLM_API_KEY      overrides OPENAI_API_KEY / GEMINI_API_KEY
    LLM_BASE_URL     required for "custom", optional otherwise
    LLM_TEMPERATURE  default 0; set to "none" for models that reject it
"""
import os
from pathlib import Path

PROVIDERS = {
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "model": "gpt-6.2-sol"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-3.8-flash"},
    "custom": {"base_url": None, "key_env": "LLM_API_KEY", "model": None},
}
PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(name):
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def settings():
    """Resolve provider, model, endpoint, and temperature (no secrets)."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {list(PROVIDERS)}")
    preset = PROVIDERS[provider]
    model = os.getenv("LLM_MODEL") or preset["model"]
    base_url = os.getenv("LLM_BASE_URL") or preset["base_url"]
    if not model:
        raise ValueError("Set LLM_MODEL for the custom provider.")
    if provider == "custom" and not base_url:
        raise ValueError("Set LLM_BASE_URL for the custom provider.")
    temperature = os.getenv("LLM_TEMPERATURE") or "0"
    return {"provider": provider, "model": model, "base_url": base_url,
            "temperature": None if temperature.lower() == "none" else float(temperature)}


def make_client():
    from openai import OpenAI
    config = settings()
    key_env = PROVIDERS[config["provider"]]["key_env"]
    api_key = os.getenv("LLM_API_KEY") or os.getenv(key_env)
    if not api_key:
        raise RuntimeError(f"Set the {key_env} environment variable.")
    return OpenAI(api_key=api_key, base_url=config["base_url"])


def chat(client, messages):
    """One chat completion with the configured model."""
    config = settings()
    options = {}
    if config["temperature"] is not None:
        options["temperature"] = config["temperature"]
    return client.chat.completions.create(
        model=config["model"], messages=messages, **options)


def usage_dict(response):
    usage = getattr(response, "usage", None)
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {k: getattr(usage, k, None) if usage else None for k in keys}
