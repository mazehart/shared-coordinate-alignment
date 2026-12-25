# Shared Coordinate Alignment (SCA)

Research implementation for **Shared Coordinates Between Names and Attribute Concepts in Language Models**. This repository contains only the research code, fixed experiment parameters and aggregate results.

## Structure

- `src/sca/methods/` — identification-space and attribute-basis estimation, carrier writing and deletion.
- `src/sca/data/` — name sampling, factual answers, reference and held-out preparation, frozen matched trials.
- `src/sca/baselines/` — LRE, RAVEL/MDAS and GFR adapters.
- `src/sca/experiments/` — reading, writing, coordinate controls, ablation, position, interference, indirect QA and role composition.
- `src/sca/config/` — immutable experiment settings and selected widths.
- `tests/` — lightweight CPU regression tests.
- `results/` — reviewed numerical results; unfinished results remain blank.

## Install

Use Python 3.9+ for lightweight tests; GPU dependencies are recorded in requirements.txt (original training environment: Python 3.13.5).

```sh
pip install -e .
sca --list
bash scripts/check.sh
```

For GPU reproduction, install the relevant dependencies in requirements.txt and the pinned upstream baseline dependencies described in docs/upstream.md. Use the official checkpoints listed in `src/sca/models.py`. For already downloaded models, set SCA_MODEL_ROOT or individual SCA_*_PATH environment variables. The loader uses local snapshots; it does not automatically download weights.

## Run

The source is independent of the original research workspace. All data and run artifacts are kept outside the source package, in a configurable data directory (see docs/data.md). The cache format is retained for compatibility with the frozen trials and verified scores.

```sh
sca --data-root ./data coordinate-controls --check
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data --seed 1 interference llama-8b
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data --seed 2 compose-roles qwen3-8b
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data --seed 0 indirect-qa glm4-9b
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data judge-indirect-qa judge
```

The three draws share code; seed 0 retains the original cached own-attribute and provider selection conventions. Generation and 27B assessment are separate. New generation records use a fingerprint of the packaged implementation. Do not mix new and old generation checkpoints; score the existing frozen paired CSVs directly with the judge instead.

The full GPU and upstream-baseline pipeline requires checkpoints and experiment artifacts; tests do not imply that a complete retraining was executed.
