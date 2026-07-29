"""
Integration tests for LLMClient — load Qwen2.5-0.5B-Instruct from disk.

Run with:  pytest tests/test_llm_client_integration.py -m integration -v
Skip with: pytest tests/ -m "not integration"

The model must be present at models/Qwen2.5-0.5B-Instruct/ relative to the
project root; tests are skipped automatically if it is not found.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.llm_client import CallResult, LLMClient, ParseError
from src.schemas import DirectOutput

MODEL_PATH = Path(__file__).parent.parent / "models" / "Qwen2.5-0.5B-Instruct"

# Clear prompt that reliably gets a small instruct model to emit valid JSON.
_USER_MSG = """\
Classify whether the two software records below refer to the same tool.

Record A: NumPy — fundamental package for numerical computing in Python.
Record B: NumPy — provides N-dimensional array objects and math functions for Python.

Reply with ONLY a JSON object containing exactly these fields:
  "verdict":     one of "same", "different", "unclear"
  "confidence":  one of "high", "medium", "low"
  "explanation": a short string

Example: {"verdict": "same", "confidence": "high", "explanation": "Both describe NumPy."}

JSON:"""


@pytest.fixture(scope="session")
def client() -> LLMClient:
    if not MODEL_PATH.exists():
        pytest.skip(f"model not found at {MODEL_PATH}")
    return LLMClient(str(MODEL_PATH), {})


def _prompt(client: LLMClient, user_msg: str) -> str:
    """Apply the model's chat template to a user message."""
    messages = [{"role": "user", "content": user_msg}]
    return client._tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


@pytest.mark.integration
def test_call_returns_valid_direct_output(client: LLMClient) -> None:
    result = client.call(_prompt(client, _USER_MSG), DirectOutput, max_new_tokens=256)
    assert isinstance(result, CallResult)
    assert isinstance(result.output, DirectOutput)
    assert result.output.verdict in ("same", "different", "unclear")
    assert result.output.confidence in ("high", "medium", "low")
    assert len(result.output.explanation) > 0


@pytest.mark.integration
def test_call_result_metadata(client: LLMClient) -> None:
    result = client.call(_prompt(client, _USER_MSG), DirectOutput, max_new_tokens=256)
    assert result.prompt_tokens > 0
    assert result.completion_tokens > 0
    assert result.latency_sec > 0
    assert len(result.raw_response) > 0


@pytest.mark.integration
def test_call_raises_parse_error_on_unparseable_response(
    client: LLMClient,
) -> None:
    """Force a ParseError by requesting a schema the model output cannot satisfy."""

    class _ImpossibleSchema(DirectOutput):
        required_magic_token: str  # field the model will never emit

    with pytest.raises(ParseError):
        client.call(_prompt(client, _USER_MSG), _ImpossibleSchema, max_new_tokens=256)
