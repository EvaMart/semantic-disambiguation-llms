"""
Direct strategy: single LLM call with full metadata and evidence for both records.

Returns a DirectRecord on success. ParseError (from LLMClient.call after retries)
propagates to the caller, which writes to errors.jsonl.
"""

from __future__ import annotations

from pathlib import Path

from src.llm_client import LLMClient
from src.schemas import DirectOutput, DirectRecord


def _format_metadata(data: dict) -> str:
    parts: list[str] = []

    if name := data.get("name"):
        parts.append(f"Name: {name}")

    desc = data.get("description", [])
    if isinstance(desc, list):
        desc = " ".join(str(d) for d in desc)
    if desc:
        parts.append(f"Description: {desc}")

    authors = [
        a.get("name")
        for a in data.get("authors", [])
        if isinstance(a, dict) and a.get("name")
    ]
    if authors:
        parts.append(f"Authors: {', '.join(authors)}")

    links = list(data.get("webpage", [])) + list(data.get("repository", []))
    if links:
        parts.append(f"Links: {', '.join(str(l) for l in links)}")

    topics = [t.get("term") for t in data.get("topics", []) if isinstance(t, dict) and t.get("term")]
    if topics:
        parts.append(f"Topics: {', '.join(topics)}")

    return "\n".join(parts) if parts else "(no metadata)"


def _format_evidence(evidence_list: list) -> str:
    if not evidence_list:
        return "(no evidence)"

    parts: list[str] = []
    for item in evidence_list:
        url = item.get("url", "unknown URL")
        parts.append(f"Source: {url}")

        repo_meta = item.get("repo_metadata")
        if repo_meta and isinstance(repo_meta, dict):
            for key in ("description", "language", "topics", "stargazers_count"):
                val = repo_meta.get(key)
                if val:
                    parts.append(f"  {key}: {val}")

        readme = (item.get("readme_content") or "").strip()
        if readme:
            parts.append(f"  README (first 1500 chars):\n{readme[:1500]}")

    return "\n".join(parts)


def _format_record(record: dict) -> str:
    meta_data = record.get("original_metadata", {}).get("data", {})
    evidence = record.get("evidence", [])
    return (
        f"### Metadata\n{_format_metadata(meta_data)}"
        f"\n\n### Evidence\n{_format_evidence(evidence)}"
    )


def run(
    client: LLMClient,
    record_a: dict,
    record_b: dict,
    prompt_path: Path,
    *,
    temperature: float = 0.0,
    max_new_tokens: int = 512,
    replicate: int = 0,
) -> DirectRecord:
    template = prompt_path.read_text(encoding="utf-8")
    prompt = template.replace("{record_a}", _format_record(record_a)).replace(
        "{record_b}", _format_record(record_b)
    )

    result = client.call(prompt, DirectOutput, temperature=temperature, max_new_tokens=max_new_tokens)
    output: DirectOutput = result.output  # type: ignore[assignment]

    return DirectRecord(
        case_id=record_a["case_id"],
        model_id=client.model_id,
        strategy="direct",
        replicate=replicate,
        verdict=output.verdict,
        confidence=output.confidence,
        explanation=output.explanation,
        raw_response=result.raw_response,
        parsed_ok=True,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        latency_sec=result.latency_sec,
    )
