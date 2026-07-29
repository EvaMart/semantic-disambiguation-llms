"""
Tests for LLMClient. All model calls are mocked — no GPU required.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from src.llm_client import CallResult, LLMClient, ParseError
from src.schemas import DirectOutput

# 3 prompt tokens, 5 total → 2 completion tokens
_PROMPT_IDS = torch.tensor([[1, 2, 3]])
_OUTPUT_IDS = torch.tensor([[1, 2, 3, 4, 5]])

_VALID = DirectOutput(verdict="same", confidence="high", explanation="They match.")
_VALID_JSON = _VALID.model_dump_json()


class _FakeEncoding(dict):
    """dict with .to() so it behaves like transformers.BatchEncoding."""

    def to(self, device: Any) -> "_FakeEncoding":
        return self


def _make_client(decode_return: str) -> LLMClient:
    """Return an LLMClient backed entirely by mocks."""
    encoding = _FakeEncoding({"input_ids": _PROMPT_IDS})

    mock_tokenizer = MagicMock()
    mock_tokenizer.return_value = encoding
    mock_tokenizer.decode.return_value = decode_return

    mock_model = MagicMock()
    mock_model.generate.return_value = _OUTPUT_IDS

    with (
        patch(
            "src.llm_client.AutoTokenizer.from_pretrained",
            return_value=mock_tokenizer,
        ),
        patch(
            "src.llm_client.AutoModelForCausalLM.from_pretrained",
            return_value=mock_model,
        ),
    ):
        return LLMClient("fake-model", {})


class TestCallReturnsCallResult:
    def test_parses_bare_json(self) -> None:
        result = _make_client(_VALID_JSON).call("prompt", DirectOutput)
        assert isinstance(result, CallResult)
        assert result.output == _VALID

    def test_parses_markdown_fenced_json(self) -> None:
        fenced = f"```json\n{_VALID_JSON}\n```"
        result = _make_client(fenced).call("prompt", DirectOutput)
        assert result.output == _VALID

    def test_token_counts_and_latency(self) -> None:
        result = _make_client(_VALID_JSON).call("prompt", DirectOutput)
        assert result.prompt_tokens == 3
        assert result.completion_tokens == 2
        assert result.latency_sec >= 0.0
        assert result.raw_response == _VALID_JSON


class TestCallRaisesParseError:
    def test_on_non_json_response(self) -> None:
        with pytest.raises(ParseError):
            _make_client("Sorry, I cannot help.").call("prompt", DirectOutput)

    def test_on_schema_mismatch(self) -> None:
        bad = json.dumps({"wrong_field": "foo"})
        with pytest.raises(ParseError):
            _make_client(bad).call("prompt", DirectOutput)

    def test_carries_raw_response(self) -> None:
        raw = "not json at all"
        with pytest.raises(ParseError) as exc_info:
            _make_client(raw).call("prompt", DirectOutput)
        assert exc_info.value.raw_response == raw
