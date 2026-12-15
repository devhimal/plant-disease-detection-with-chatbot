"""NVIDIA NIM API client for the PlantCare AI Assistant."""

import os

import requests
from dotenv import load_dotenv

from .prompts import WELCOME_MESSAGE

NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.7


class NVIDIAClientError(Exception):
    """Raised when the NVIDIA API client cannot complete a request."""


class NVIDIAClient:
    """Thin wrapper around the NVIDIA NIM chat/completions endpoint.

    Authentication is via the NVIDIA_API_KEY environment variable, loaded
    from a .env file when present. The key is never logged or returned.
    """

    def __init__(self, api_key=None, model=None,
                 max_tokens=DEFAULT_MAX_TOKENS, temperature=DEFAULT_TEMPERATURE):
        load_dotenv()  # loads NVIDIA_API_KEY from .env if present
        self.api_key = api_key or os.getenv("NVIDIA_API_KEY")
        if not self.api_key:
            raise NVIDIAClientError(
                "NVIDIA_API_KEY is not set. Create a .env file with NVIDIA_API_KEY=your_key "
                "(see .env.example).")
        self.model = model or DEFAULT_MODEL
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        })

    @property
    def is_configured(self):
        return bool(self.api_key)

    def stream_chat(self, messages, max_tokens=None, temperature=None):
        """Stream chat completions from the NVIDIA API.

        Yields assistant text chunks as they arrive. Raises NVIDIAClientError
        on HTTP or network failures.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "stream": True,
        }

        try:
            resp = self.session.post(NVIDIA_API_URL, json=payload, stream=True, timeout=120)
        except requests.RequestException as exc:
            raise NVIDIAClientError(f"Network error contacting NVIDIA API: {exc}") from exc

        if resp.status_code == 401:
            raise NVIDIAClientError("Invalid NVIDIA API key. Check your .env configuration.")
        if resp.status_code == 403:
            raise NVIDIAClientError("NVIDIA API access forbidden. Verify your API key and model access.")
        if resp.status_code == 429:
            raise NVIDIAClientError("NVIDIA API rate limit exceeded. Please try again shortly.")
        if resp.status_code >= 400:
            raise NVIDIAClientError(f"NVIDIA API error (HTTP {resp.status_code}): {resp.text[:300]}")

        # Force UTF-8 decoding so special characters (½, –, —, curly quotes) aren't mangled.
        resp.encoding = "utf-8"

        try:
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if line.startswith("data:"):
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        import json
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {}) or {}
                    content = delta.get("content")
                    if content:
                        yield content
        finally:
            resp.close()

    def chat(self, messages, max_tokens=None, temperature=None):
        """Non-streaming convenience wrapper. Returns the full assistant text."""
        collected = []
        for chunk in self.stream_chat(messages, max_tokens=max_tokens, temperature=temperature):
            collected.append(chunk)
        return "".join(collected)
