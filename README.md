# Shared Coordinates Between Names and Attribute Concepts in Language Models

[English](README.md) · [中文](README_zh.md)

![Figure 1. Shared attribute coordinates for a name and an isolated word.](assets/figure1.png)

## Method

Shared Coordinate Alignment (SCA) identifies attribute directions using gradients of answer scores. It reads attributes by comparing name coordinates with isolated attribute words, and writes attributes by replacing the corresponding coordinates with those of the target word.

## Results

**Reading** — mean balanced accuracy (%) over seven attributes and three draws.

| Model | RAVEL | LRE | GFR | SCA |
|---|---:|---:|---:|---:|
| Llama 3.1 8B | 51.39 | 48.61 | 53.22 | **61.69** |
| Qwen3 8B | 44.73 | 44.19 | 50.24 | **58.86** |
| GLM-4 9B | 48.95 | 39.22 | 47.99 | **58.91** |

**Writing** — mean target recovery (%) over the same seven attributes and three matched draws. RAVEL writing runs are still in progress.

| Model | LRE | SCA |
|---|---:|---:|
| Llama 3.1 8B | 45.69 | **83.94** |
| Qwen3 8B | 47.08 | **85.35** |
| GLM-4 9B | 44.19 | **72.50** |

## Usage

```bash
pip install -r requirements.txt
bash scripts/check.sh          # CPU unit tests
python run.py --list           # all experiments
CUDA_VISIBLE_DEVICES=0 python run.py --data-root ./data --seed 1 interference llama-8b
```

Run commands from the repository root. Experiments need local model checkpoints and prepared data, which are not included; see the [data guide](docs/data.md) and [reproduction guide](docs/reproduction.md).

## Repository structure

```text
run.py            entry point for every experiment
method/           coordinates, attribute bases, reading and writing
baselines/        LRE, RAVEL/MDAS and GFR
preprocessing/    names, reference sets, answers and matched trials
experiments/      controls, ablations and evaluations
common/           model loading, scoring, metrics and paths
tools/            audits and one-off checks
configs/          experiment settings and selected widths
results/          aggregate results
```

## Results and commands

| Result | Commands |
|---|---|
| [reading_baselines.csv](results/reading_baselines.csv) | `select-width`, `read-attributes`, `industry-read`, `ravel-probe`, `lre-read`, `lre-read-industry`, `gfr-read` |
| [writing_sca.csv](results/writing_sca.csv) | `write-matched` |
| [writing_baselines.csv](results/writing_baselines.csv) | `lre-write`, `lre-write-industry`, `ravel-mdas`, `ravel-mdas-industry` |
| [reading_coordinate_controls.csv](results/reading_coordinate_controls.csv) | `coordinate-controls` |
| [attribute_removal.csv](results/attribute_removal.csv) | `attribute-ablation` |
| [factual_layer_scan.csv](results/factual_layer_scan.csv) | `layer-scan` |
| [interference.csv](results/interference.csv) | `interference` |
| [indirect_qa.csv](results/indirect_qa.csv) | `indirect-qa`, `judge-indirect-qa` |
| [role_composition.csv](results/role_composition.csv) | `compose-roles` |
| [position_agreement.csv](results/position_agreement.csv) | `name-position`, `position-summary` |

## Paper

*Shared Coordinates Between Names and Attribute Concepts in Language Models.*

Manuscript in preparation. [Reproduction guide](docs/reproduction.md) · [Detailed results](results/README.md)
