"""
LLM inference client.

Loads a HuggingFace CausalLM once and exposes a single call() method that
tokenises a prompt, runs generation, extracts JSON from the response, validates
it against a Pydantic schema, and returns a CallResult.  ParseError is raised
(and automatically retried by tenacity) on any extraction or validation failure.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from typing import Any

import torch
from pydantic import BaseModel, ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_none,
)
from transformers import AutoModelForCausalLM, AutoTokenizer


class ParseError(Exception):
    """Raised when the model response cannot be parsed into the requested schema."""

    def __init__(self, message: str, raw_response: str) -> None:
        super().__init__(message)
        self.raw_response = raw_response


@dataclasses.dataclass(frozen=True)
class CallResult:
    """Parsed output plus per-call metrics needed by strategy code."""

    output: BaseModel
    raw_response: str
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float


def _extract_json(raw_response: str) -> dict[str, Any]:
    """Pull the first JSON object out of model output, handling markdown fences."""
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_response, re.DOTALL)
    if fence:
        candidate = fence.group(1)
    else:
        bare = re.search(r"\{.*\}", raw_response, re.DOTALL)
        if not bare:
            raise ParseError("no JSON object found in model response", raw_response)
        candidate = bare.group(0)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ParseError(f"JSON decode error: {exc}", raw_response) from exc


class LLMClient:
    def __init__(self, model_id: str, config: dict) -> None:
        self._model_id = model_id
        self._config = config
        self._tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True, use_fast=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map="auto" if torch.cuda.is_available() else None
        )
        self._model.eval()

    @property
    def model_id(self) -> str:
        return self._model_id

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_none(),
        retry=retry_if_exception_type(ParseError),
    )
    def call(
        self,
        prompt: str,
        schema: type[BaseModel],
        temperature: float = 0.0,
        max_new_tokens: int = 512,
    ) -> CallResult:
        t0 = time.perf_counter()

        device = next(self._model.parameters()).device
        inputs = self._tokenizer(prompt, return_tensors="pt").to(device)
        prompt_tokens: int = inputs["input_ids"].shape[-1]

        generate_kwargs: dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
        )
        if temperature > 0.0:
            generate_kwargs["temperature"] = temperature

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **generate_kwargs)

        new_ids = output_ids[0][prompt_tokens:]
        completion_tokens: int = len(new_ids)
        raw_response = self._tokenizer.decode(new_ids, skip_special_tokens=True)
        latency_sec = time.perf_counter() - t0

        data = _extract_json(raw_response)
        try:
            output = schema.model_validate(data)
        except ValidationError as exc:
            raise ParseError(str(exc), raw_response) from exc

        return CallResult(
            output=output,
            raw_response=raw_response,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_sec=latency_sec,
        )
