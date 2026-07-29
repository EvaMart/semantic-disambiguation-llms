# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Entries are added when a change affects reproducibility or the run matrix.

---

## [Unreleased]

### Added
- `src/schemas.py`: all Pydantic v2 I/O models — strategy outputs (`DirectOutput`,
  `SelfConsistencyOutput`), agentic step schemas (`EvidenceSummary`, `Diagnosis`,
  `TargetedEvidence`, `Decision`, `Verification`), and run record schemas
  (`DirectRecord`, `AgenticRecord`, `ErrorRecord`, `RunManifest`).
- `pyproject.toml`: project metadata; pinned dependency floor
  (pydantic≥2.0, transformers≥4.40, accelerate≥0.29, tenacity≥8.0).
- `.gitignore`: excludes `runs/`, `analysis/figures/`, `analysis/tables/`,
  `data/evidence/raw_contents/`, model weights, and standard Python artefacts.
- `tests/test_schemas.py`: import smoke tests and round-trip validation for all
  schemas; no GPU required.
- Project directory skeleton: `src/`, `src/strategies/`, `src/strategies/agentic/`,
  `tests/`, `configs/`, `prompts/`, `data/`, `analysis/`, `mn5/`.
