# Pilot code

This directory contains code from a prior feasibility study that evaluated
LLM-based identity resolution of software metadata using inference APIs.

The pilot established that the approach is viable and informed the design
of the current study. It is kept here for reference and traceability.

## Reference

> Martín del Pico, E., Gelpi, J. L., & Capella-Gutiérrez, S. (2024).
> *Identity resolution of software metadata using Large Language Models.*
> Barcelona Supercomputing Center.

## Contents

`enrich_links.py` — evidence downloading and URL content extraction.
Ported and improved into `src/evidence_download.py` for this study.
Key changes: fixed `headless=False` Playwright bug, removed hardcoded
debug file write, added retrieval timestamps, added idempotency, replaced
bare `except Exception` with specific error logging, removed dependency
on BSC-internal GitHub metadata API.

## Note

This code is not used by any script in `src/` and is not run on MN5.
It is reference material only.