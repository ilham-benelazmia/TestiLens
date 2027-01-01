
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
    # Tokens the model can read and write in one call. Without it, Ollama may use
    # 4096 and silently drop part of a long context (ContextConfig.max_tokens).
    num_ctx: int = 8192
    # Longest answer, in tokens. None: no limit.
    num_predict: int | None = None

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

        if type(self.num_ctx) is not int or self.num_ctx <= 0:
            raise ValueError("num_ctx must be a positive integer.")

        if self.num_predict is not None and (
            type(self.num_predict) is not int or self.num_predict <= 0
        ):
            raise ValueError("num_predict must be a positive integer or None.")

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
        response_format: dict | None = None,
    ) -> str:
        """response_format: JSON schema the answer must follow (Ollama "format")."""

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
                "num_ctx": self.config.num_ctx,
            },
        }

        if self.config.num_predict is not None:
            payload["options"]["num_predict"] = self.config.num_predict

        if response_format is not None:
            payload["format"] = response_format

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
            if isinstance(getattr(exc, "reason", exc), TimeoutError):
                raise LLMClientError(
                    f"Ollama did not answer within {self.config.timeout:g} seconds. "
                    "Try again, or raise `timeout` in OllamaConfig."
                ) from exc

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
