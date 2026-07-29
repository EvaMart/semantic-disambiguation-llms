"""
Tests for the direct strategy. LLMClient is fully mocked — no GPU required.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.llm_client import CallResult, ParseError
from src.schemas import DirectOutput, DirectRecord
from src.strategies import direct

# ── Fixtures ──────────────────────────────────────────────────────────────────

_VALID_OUTPUT = DirectOutput(verdict="same", confidence="high", explanation="They are the same tool.")

_RECORD_A: dict = {
    "case_id": "test_case__all",
    "record": "a",
    "original_metadata": {
        "data": {
            "name": "ToolAlpha",
            "description": ["A tool for sequence alignment."],
            "authors": [{"name": "Alice Smith"}],
            "webpage": ["https://github.com/example/toolalpha"],
            "repository": [],
            "topics": [{"term": "Sequence alignment"}],
        }
    },
    "evidence": [
        {
            "url": "https://github.com/example/toolalpha",
            "url_type": "github",
            "retrieved_at": "2026-01-01T00:00:00Z",
            "repo_metadata": {"description": "Sequence aligner", "language": "Python"},
            "readme_content": "ToolAlpha aligns sequences efficiently.",
        }
    ],
}

_RECORD_B: dict = {
    "case_id": "test_case__all",
    "record": "b",
    "original_metadata": {
        "data": {
            "name": "ToolAlpha",
            "description": ["Sequence alignment utility."],
            "authors": [{"name": "Alice Smith"}],
            "webpage": ["https://github.com/example/toolalpha"],
            "repository": [],
            "topics": [{"term": "Sequence alignment"}],
        }
    },
    "evidence": [],
}


def _make_mock_client(result: CallResult | None = None, raises: Exception | None = None) -> MagicMock:
    client = MagicMock()
    client.model_id = "fake-model"
    if raises is not None:
        client.call.side_effect = raises
    else:
        client.call.return_value = result or CallResult(
            output=_VALID_OUTPUT,
            raw_response=_VALID_OUTPUT.model_dump_json(),
            prompt_tokens=100,
            completion_tokens=30,
            latency_sec=1.5,
        )
    return client


@pytest.fixture
def prompt_path(tmp_path: Path) -> Path:
    p = tmp_path / "direct_v1.txt"
    p.write_text("Classify this pair.\n\n{record_a}\n\n{record_b}\n\nRespond in JSON.", encoding="utf-8")
    return p


# ── Happy path ────────────────────────────────────────────────────────────────


class TestRunReturnsDirectRecord:
    def test_returns_direct_record(self, prompt_path: Path) -> None:
        record = direct.run(_make_mock_client(), _RECORD_A, _RECORD_B, prompt_path)
        assert isinstance(record, DirectRecord)

    def test_verdict_and_confidence(self, prompt_path: Path) -> None:
        record = direct.run(_make_mock_client(), _RECORD_A, _RECORD_B, prompt_path)
        assert record.verdict == "same"
        assert record.confidence == "high"
        assert record.explanation == "They are the same tool."

    def test_case_id_from_record_a(self, prompt_path: Path) -> None:
        record = direct.run(_make_mock_client(), _RECORD_A, _RECORD_B, prompt_path)
        assert record.case_id == "test_case__all"

    def test_model_id_from_client(self, prompt_path: Path) -> None:
        record = direct.run(_make_mock_client(), _RECORD_A, _RECORD_B, prompt_path)
        assert record.model_id == "fake-model"

    def test_strategy_is_direct(self, prompt_path: Path) -> None:
        record = direct.run(_make_mock_client(), _RECORD_A, _RECORD_B, prompt_path)
        assert record.strategy == "direct"

    def test_parsed_ok_is_true(self, prompt_path: Path) -> None:
        record = direct.run(_make_mock_client(), _RECORD_A, _RECORD_B, prompt_path)
        assert record.parsed_ok is True

    def test_token_counts_and_latency(self, prompt_path: Path) -> None:
        record = direct.run(_make_mock_client(), _RECORD_A, _RECORD_B, prompt_path)
        assert record.prompt_tokens == 100
        assert record.completion_tokens == 30
        assert record.latency_sec == pytest.approx(1.5)

    def test_replicate_default_zero(self, prompt_path: Path) -> None:
        record = direct.run(_make_mock_client(), _RECORD_A, _RECORD_B, prompt_path)
        assert record.replicate == 0

    def test_replicate_custom(self, prompt_path: Path) -> None:
        record = direct.run(_make_mock_client(), _RECORD_A, _RECORD_B, prompt_path, replicate=3)
        assert record.replicate == 3


# ── Prompt construction ───────────────────────────────────────────────────────


class TestPromptConstruction:
    def test_placeholders_are_filled(self, prompt_path: Path) -> None:
        client = _make_mock_client()
        direct.run(client, _RECORD_A, _RECORD_B, prompt_path)
        prompt_used: str = client.call.call_args[0][0]
        assert "{record_a}" not in prompt_used
        assert "{record_b}" not in prompt_used

    def test_record_a_name_in_prompt(self, prompt_path: Path) -> None:
        client = _make_mock_client()
        direct.run(client, _RECORD_A, _RECORD_B, prompt_path)
        prompt_used: str = client.call.call_args[0][0]
        assert "ToolAlpha" in prompt_used

    def test_schema_passed_to_client(self, prompt_path: Path) -> None:
        client = _make_mock_client()
        direct.run(client, _RECORD_A, _RECORD_B, prompt_path)
        assert client.call.call_args[0][1] is DirectOutput

    def test_temperature_forwarded(self, prompt_path: Path) -> None:
        client = _make_mock_client()
        direct.run(client, _RECORD_A, _RECORD_B, prompt_path, temperature=0.7)
        assert client.call.call_args[1]["temperature"] == pytest.approx(0.7)


# ── Error propagation ─────────────────────────────────────────────────────────


class TestParseErrorPropagates:
    def test_parse_error_is_not_swallowed(self, prompt_path: Path) -> None:
        err = ParseError("bad json", "raw text")
        with pytest.raises(ParseError):
            direct.run(_make_mock_client(raises=err), _RECORD_A, _RECORD_B, prompt_path)


# ── Record formatting ─────────────────────────────────────────────────────────


class TestFormatRecord:
    def test_metadata_fields_present(self) -> None:
        text = direct._format_record(_RECORD_A)
        assert "ToolAlpha" in text
        assert "Alice Smith" in text
        assert "Sequence alignment" in text

    def test_evidence_url_present(self) -> None:
        text = direct._format_record(_RECORD_A)
        assert "github.com/example/toolalpha" in text

    def test_readme_excerpt_present(self) -> None:
        text = direct._format_record(_RECORD_A)
        assert "ToolAlpha aligns sequences" in text

    def test_empty_evidence_graceful(self) -> None:
        text = direct._format_record(_RECORD_B)
        assert "(no evidence)" in text

    def test_no_unfilled_placeholders(self) -> None:
        text = direct._format_record(_RECORD_A)
        assert "{" not in text
