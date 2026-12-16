
"""
Ollama HTTP client for TestiLens.

Uses the local Ollama /api/chat endpoint.
No third-party HTTP dependency is required.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMClientError(RuntimeError):
    """Raised when communication with the LLM fails."""


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "llama3.2:latest"
    timeout: int = 120
    temperature: float = 0.2

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError("base_url must be a non-empty string.")

        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")

        if type(self.timeout) is not int or self.timeout <= 0:
            raise ValueError("timeout must be a positive integer.")

        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not 0.0 <= self.temperature <= 2.0
        ):
            raise ValueError("temperature must be between 0 and 2.")

    @property
    def chat_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/api/chat"


class OllamaClient:
    """Generate text through a local Ollama model."""

    def __init__(self, config: OllamaConfig | None = None) -> None:
        self.config = config or OllamaConfig()

        if not isinstance(self.config, OllamaConfig):
            raise TypeError("config must be an OllamaConfig.")

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        messages = []

        if system_prompt is not None:
            if not isinstance(system_prompt, str) or not system_prompt.strip():
                raise ValueError("system_prompt must be a non-empty string.")
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
            },
        }

        request = Request(
            self.config.chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.config.timeout) as response:
                raw_response = response.read().decode("utf-8")

        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(
                f"Ollama returned HTTP {exc.code}: {detail}"
            ) from exc

        except (URLError, TimeoutError, OSError) as exc:
            raise LLMClientError(
                f"Could not connect to Ollama at {self.config.base_url}."
            ) from exc

        try:
            result = json.loads(raw_response)
            content = result["message"]["content"]

        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise LLMClientError(
                "Ollama returned an invalid response."
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMClientError(
                "Ollama returned an empty generated response."
            )

        return content.strip()
