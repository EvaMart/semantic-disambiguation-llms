# Semantic entity resolution of software metadata using open LLMs

## Overview

This repository contains the code, configurations, and analysis for a study on
LLM-based identity resolution of research software metadata. The study evaluates
whether open, locally-deployed large language models can reliably determine
whether two metadata records refer to the same software tool — and whether
structured inference strategies improve both performance and trustworthiness
over single-pass prompting.

The work builds on a prior feasibility study (see [Reference](#reference)) that
benchmarked instruction-tuned LLMs against a 100-case gold standard using
inference APIs. This study extends that work by:

- Constructing a larger, multi-annotator benchmark (~1,000 cases) with
  measured inter-annotator agreement
- Deploying models locally on HPC infrastructure (no API dependency)
- Comparing multiple inference strategies: direct prompting, self-consistency,
  and a multi-step agentic approach
- Evaluating uncertainty-aware automation via agreement-based proxies
- Analysing the cost-accuracy tradeoff across strategies and model sizes

The task is framed as a three-way classification problem: given a pair of
software metadata records, determine whether they refer to the **same**
software, **different** software, or whether the evidence is **unclear**.

---

## Repository structure

```
identity-resolution-llm/
├── data/
│   ├── raw/
│   │   └── conflicts.jsonl          # input conflict pairs (immutable)
│   ├── evidence/
│   │   ├── raw_contents/            # downloaded webpage and repo content
│   │   └── evidence_manifest.jsonl  # retrieval timestamps per record
│   └── gold/
│       ├── annotations.jsonl        # adjudicated gold standard labels
│       └── balanced_subset.json     # frozen balanced resample (set before inference)
│
├── configs/
│   ├── models/                      # one yaml per model (id, dtype, parallelism)
│   ├── strategies/                  # one yaml per strategy (params, prompt version)
│   └── runs/                        # one yaml per run (model + strategy + subset)
│
├── prompts/
│   ├── direct/                      # direct_v1.txt, direct_v2.txt, ...
│   ├── agentic/                     # one versioned file per step
│   └── self_consistency/
│
├── src/
│   ├── llm_client.py                # single entry point to the model (loads once)
│   ├── schemas.py                   # all Pydantic I/O models (single source of truth)
│   ├── inference.py                 # entry point: reads run config, dispatches strategy
│   ├── build_dataset.py             # constructs conflicts.jsonl from pipeline output
│   ├── evidence_download.py         # downloads and stores URL content
│   ├── evaluate.py                  # metrics, bootstrap CIs, calibration analysis
│   ├── aggregate.py                 # merges run outputs into one analysis table
│   └── strategies/
│       ├── direct.py
│       ├── self_consistency.py
│       └── agentic/
│           ├── orchestrator.py      # sequence and branching logic
│           ├── extract.py           # step 1 & 2: per-record evidence extraction
│           ├── diagnose.py          # step 3: comparison and sufficiency judgment
│           ├── targeted.py          # step 4: conditional targeted retrieval
│           ├── decide.py            # step 5: final verdict
│           └── verify.py            # step 6: self-consistency check
│
├── mn5/
│   ├── sbatch_templates/            # job templates per model size
│   ├── submit_run.sh                # submits a run config as an MN5 job
│   └── env_check.sh                 # validates environment before a run
│
├── runs/                            # one directory per completed run (never edited)
│   └── <run_id>/
│       ├── config.yaml              # exact run configuration used
│       ├── input_manifest.jsonl     # cases included in this run
│       ├── outputs.jsonl            # one record per inference
│       ├── errors.jsonl             # failed cases with reason and raw response
│       ├── timings.jsonl            # per-case latency and token counts
│       ├── logs/                    # sbatch stdout and stderr
│       └── manifest.json            # git commit, date, host, GPU info, package versions
│
├── analysis/
│   ├── scripts/                     # reproducible scripts for all paper figures
│   ├── notebooks/                   # exploratory analysis (not used for paper figures)
│   ├── figures/                     # output figures (generated, not committed)
│   └── tables/                      # output tables (generated, not committed)
│
├── tests/                           # unit tests (no GPU required)
├── CHANGELOG.md                     # human-readable log of changes between runs
├── pyproject.toml
└── README.md
```

**Key design principle:** `data/` is immutable after construction. Model outputs
are never written there. All inference outputs live under `runs/`. The `src/`
directory is environment-agnostic — it does not know about MN5 or sbatch and
can be run locally for testing.

---

## Inference strategies

| Strategy | LLM calls per case | Description |
|---|---|---|
| `direct` | 1 | Single-pass prompt with full metadata and evidence |
| `self_consistency` | N (configurable) | Replicated direct inference; majority verdict reported |
| `agentic` | 5–6 | Multi-step: extract → diagnose → (targeted retrieval) → decide → verify |

The agentic strategy uses a conditional branch: if the diagnosis step judges
the available evidence insufficient, a targeted retrieval step re-reads specific
sections of the already-downloaded evidence before the decision step.

---

## Reproducibility

Every run is fully specified by a configuration file in `configs/runs/`. Given
the same config and the same model weights, a run can be reproduced exactly.
Each completed run directory includes a `manifest.json` recording:

- git commit hash
- date and host
- GPU model and driver version
- Python and key package versions (transformers, accelerate, pydantic)
- random seed (where applicable)

Prompt versions are tracked by filename (e.g. `direct_v2.txt`). The run config
references the prompt filename directly, so the prompt used in any run is
unambiguously identified.

---

## Data

The gold standard was constructed from real conflict pairs produced by the
OpenEBench Software Observatory integration pipeline. Cases were annotated by
multiple independent annotators; inter-annotator agreement is reported using
Cohen's kappa. A balanced resample (`data/gold/balanced_subset.json`) was fixed
before any inference was run and is used for secondary evaluation alongside the
full imbalanced set.

Evidence for each record (scraped webpage content, repository API responses) was
downloaded once and stored in `data/evidence/` with a retrieval timestamp. No
inference code performs network requests; all strategies operate on this fixed
evidence snapshot.

---

## Evaluation

```bash
# Evaluate a completed run against the gold standard
python -m src.evaluate \
    --run-dir runs/<run_id> \
    --gold data/gold/annotations.jsonl \
    --balanced data/gold/balanced_subset.json

# Aggregate all runs into a single analysis table
python -m src.aggregate --runs-dir runs/ --output analysis/tables/all_runs.csv
```

Reported metrics: accuracy, macro-F1, per-class precision and recall, all with
95% bootstrap confidence intervals (1,000 iterations). Strategy comparisons use
paired bootstrap tests. Confidence calibration (model self-reported confidence
vs. actual accuracy) is reported as an additional analysis.

---

## Environments

Two environments, `dev` and `mn5`, strictly separated. Development, evidence download and all tests run
locally; inference runs exclusively on MN5.

### Local development

- Python 3.12.1 (same as `mn5`). 
- Tests mock the model or load
`Qwen2.5-0.5B-Instruct` from `models/` via MPS (Mac) or CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # pins match MN5 inference stack
pip install -e .                  # editable install of src/
```

`requirements.txt` includes the full inference stack (torch, transformers,
accelerate, pydantic, tenacity) at the same versions as MN5, minus CUDA/NVIDIA/
vLLM packages that are MN5-only. It also includes local-only extras
(playwright, readability-lxml, beautifulsoup4) for evidence download, and dev
tools (pytest, ruff).

Model weights (for testing) live in `models/` (gitignored).

```
models/
└── Qwen2.5-0.5B-Instruct/   # used by integration tests; safe to run locally
```

Run the test suite:

```bash
pytest tests/                  # unit tests — no model needed (all mocked)
pytest tests/ -m integration   # integration tests — loads model from models/
```

### MN5 (Mare Nostrum 5)

- Python 3.12.1.
- Full dependency list in `mn5-requirements.txt` (generated by `pip freeze` on MN5 after environment setup).
- Inference uses 4× NVIDIA H100 64 GB per node via `device_map="auto"`.

Activate the environment. The two exports are required to prevent MN5's
system-wide Python packages from leaking into the venv:

```bash
source /gpfs/home/bsc/bsc619075/envs/llm/bin/activate
export PYTHONNOUSERSITE=1
unset PYTHONPATH
```

Upload evidence and model weights before submitting jobs. Transfer nodes must
be used — compute nodes have no internet access:

```bash
# Models
scp -r models/<model-name> bsc619075@transfer1.bsc.es:/gpfs/home/bsc/bsc619075/models/<model-name>

# Evidence snapshot
scp -r data/evidence/ bsc619075@transfer1.bsc.es:/gpfs/home/bsc/bsc619075/<project>/data/evidence/
```

Validate environment and submit a run:

```bash
bash mn5/env_check.sh
bash mn5/submit_run.sh configs/runs/run_qwen27_direct_full.yaml
# outputs appear in runs/<run_id>/
```

Model weights are loaded from `/gpfs/home/bsc/bsc619075/models/` at runtime.

---

## Reference

This study extends:

> Martín del Pico, E., Gelpi, J. L., & Capella-Gutiérrez, S. (2024).
> *Identity resolution of software metadata using Large Language Models.*
> Barcelona Supercomputing Center.

---

## License

[To be decided]

---

## Citation

[To be added upon publication]