# Shared Coordinate Alignment (SCA)

Research code and aggregate experimental results for **Shared Coordinates Between Names and Attribute Concepts in Language Models**. This private development repository contains the experiment implementations only; the manuscript and its typesetting/figure-production files are intentionally excluded.

## Organization

- `src/sca/`: reusable coordinate operations, metrics, frozen-model scoring and model/prompt utilities.
- `tests/`: CPU unit tests for core coordinate operations and metrics.
- `scripts/`: reproducibility checks.
- `parameters/`: fixed experimental settings and selected coordinate dimensions.
- `runs/preprocessing/`: name inventory, factual answers and identifying-space layer scan.
- `runs/subspace_even_llama-8b_20261119_01/`: reference sampling and attribute-gradient basis implementation.
- `runs/lre_six_20261223/`: matched reading, LRE and RAVEL/MDAS baselines, and the industry extension.
- `runs/gfr_matched/read/`: GFR reading baseline.
- `runs/industry_7/`: industry attribute preparation, basis and reading.
- `runs/explore7/`: direct replacement, attribute removal, rotation, position, interference, indirect QA and role construction. Repeated draws share implementations; separate small launchers preserve each draw's output directory.
- `results/`: aggregate, per-draw or model/attribute-level results. Empty RAVEL cells are unfinished as of the snapshot; no missing scores have been filled in.
- `docs/upstream.md`: upstream source versions.

## Models and configuration

Use the official checkpoints listed in `src/sca/models.py`:
```sh
export PYTHONPATH="$PWD/src"
export SCA_MODEL_ROOT=/path/to/model-snapshots
# Optional overrides: SCA_LLAMA_8B_PATH, SCA_QWEN3_8B_PATH, SCA_GLM4_9B_PATH,
# SCA_OLMO_7B_PATH, SCA_QWEN27B_PATH
# Set CUDA_VISIBLE_DEVICES to a single GPU UUID assigned to this experiment.
```

The loader uses local snapshots and does not download weights automatically. Obtain checkpoints from the official Hugging Face repositories and comply with their respective access terms. The optional SCA_PROJECT_ROOT points selected evaluation scripts to an existing research data root; it is not a remote server address.

## Reproduction

The implementation preserves the logical cache layout used for the experiments (including `runs/lre_six_20261223` and `runs/explore7`). To run the existing cached-data pipeline, populate that layout with the authorized inventory, reference and held-out lists, full score caches, basis tensors, matched writing trials, and frozen QA responses. These raw artifacts and model weights are intentionally not included here. Several preparation and baseline entry points rely on the original cache layout; this repository is a curated development snapshot, not yet a turnkey independent replication package. Read `docs/upstream.md` before setting up the third-party baselines. requirements.txt records the verified core server versions and remaining package dependencies; baseline-specific upstream versions are listed separately. Python 3.13.5 was used on the training server.

Example CPU verification when the matching inputs are present:
```sh
bash scripts/check.sh
python runs/explore7/selected_controls_20261225/reading_controls.py --check
```

Example GPU interference run (after supplying the matching inputs and setting CUDA_VISIBLE_DEVICES):
```sh
python runs/explore7/interference_rep1/run.py llama-8b
```

The first seed uses its original verified implementation. Indirect QA generation and final Qwen3.6-27B judging are separated; the latter reads frozen paired answers. See results/README.md for result definitions. No full training rerun is performed during repository cleanup.
