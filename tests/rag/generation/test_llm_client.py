
import json
from unittest.mock import MagicMock, patch
from urllib.error import URLError

import pytest

from src.rag.generation.llm_client import (
    LLMClientError,
    OllamaClient,
    OllamaConfig,
)


def test_config_defaults():
    config = OllamaConfig()

    assert config.model == "llama3.2:latest"
    assert config.timeout == 120
    assert config.chat_url == "http://localhost:11434/api/chat"


def test_config_rejects_invalid_timeout():
    with pytest.raises(ValueError):
        OllamaConfig(timeout=0)


def test_config_rejects_invalid_temperature():
    with pytest.raises(ValueError):
        OllamaConfig(temperature=3)


@patch("src.rag.generation.llm_client.urlopen")
def test_generate_returns_model_answer(mock_urlopen):
    response = MagicMock()
    response.read.return_value = json.dumps({
        "message": {
            "content": "TestiLens connection successful."
        }
    }).encode("utf-8")

    mock_urlopen.return_value.__enter__.return_value = response

    client = OllamaClient()

    result = client.generate("Say hello.")

    assert result == "TestiLens connection successful."

    request = mock_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))

    assert payload["model"] == "llama3.2:latest"
    assert payload["stream"] is False
    assert payload["messages"][-1]["content"] == "Say hello."


@patch("src.rag.generation.llm_client.urlopen")
def test_generate_includes_system_prompt(mock_urlopen):
    response = MagicMock()
    response.read.return_value = json.dumps({
        "message": {"content": "Answer"}
    }).encode("utf-8")

    mock_urlopen.return_value.__enter__.return_value = response

    client = OllamaClient()

    client.generate(
        "Question?",
        system_prompt="Use evidence only.",
    )

    request = mock_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))

    assert payload["messages"][0] == {
        "role": "system",
        "content": "Use evidence only.",
    }


@patch("src.rag.generation.llm_client.urlopen")
def test_connection_error_is_wrapped(mock_urlopen):
    mock_urlopen.side_effect = URLError("Connection refused")

    with pytest.raises(LLMClientError, match="Could not connect"):
        OllamaClient().generate("Hello")


@patch("src.rag.generation.llm_client.urlopen")
def test_invalid_response_is_rejected(mock_urlopen):
    response = MagicMock()
    response.read.return_value = b"not valid json"

    mock_urlopen.return_value.__enter__.return_value = response

    with pytest.raises(LLMClientError, match="invalid response"):
        OllamaClient().generate("Hello")


@patch("src.rag.generation.llm_client.urlopen")
def test_empty_answer_is_rejected(mock_urlopen):
    response = MagicMock()
    response.read.return_value = json.dumps({
        "message": {"content": " "}
    }).encode("utf-8")

    mock_urlopen.return_value.__enter__.return_value = response

    with pytest.raises(LLMClientError, match="empty generated response"):
        OllamaClient().generate("Hello")


def test_rejects_empty_prompt():
    with pytest.raises(ValueError):
        OllamaClient().generate(" ")
