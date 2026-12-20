"""Minimal client for OpenAI-compatible chat completions APIs.

Works with OpenAI, Anthropic-compatible gateways, vLLM, Ollama and friends -
anything that speaks the /chat/completions format with tool calling.
Only the standard library is used, so the agent runs anywhere.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    """Raised when the language model endpoint cannot be reached or answered."""


class ChatClient:
    def __init__(self, model=None, base_url=None, api_key=None, timeout=120):
        self.model = model or os.environ.get("RNAMOD_AGENT_MODEL", "gpt-4o-mini")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def complete(self, messages, tools=None, tool_choice="auto"):
        """Send one chat completion request and return the assistant message."""
        payload = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise LLMError(f"API error {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"Cannot reach {self.base_url}: {exc.reason}") from exc

        try:
            return body["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Unexpected API response: {body}") from exc
