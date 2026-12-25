# Shared Coordinates Between Names and Attribute Concepts in Language Models

English | [中文](README_zh.md)

A language model can tell you that Marie Curie was a physicist. It also has a representation of the word *Physicist* on its own. This repository contains the code for Shared Coordinate Alignment (SCA), which tests whether the name and the word share coordinates inside the model.

![Marie Curie and Physicist projected onto a shared occupation basis](assets/figure1.png)

## How it works

For each attribute, such as occupation or birth city, SCA takes gradients of the model's answer scores with respect to the name's hidden state. The leading directions of those gradients form a basis for that attribute. Names and isolated words are projected onto the same basis, with no learned map between them.

- **Reading:** rank candidate words by how well their coordinates match the name's.
- **Writing:** replace the name's coordinates with those of a target word, leave the rest of the state unchanged, and ask the question again.

The replacement step is `replace` in [method/coordinates.py](method/coordinates.py).

## Results

We test Llama-3.1-8B-Instruct, Qwen3-8B and GLM-4-9B-0414 on seven attributes: birth city, country and continent, occupation, industry, occupational domain, and gender. Correct answers are the model's own answers, not external facts. Scores average the seven attributes over three draws of 100 test names.

Reading, balanced accuracy (%):

| Model | RAVEL | LRE | GFR | SCA |
|---|---:|---:|---:|---:|
| Llama | 51.39 | 48.61 | 53.22 | **61.69** |
| Qwen | 44.73 | 44.19 | 50.24 | **58.86** |
| GLM | 48.95 | 39.22 | 47.99 | **58.91** |

SCA is strongest on birth city, birth country and occupation. The RAVEL probe reads gender and occupational domain better in all three models.

Writing, how often the target ranks first among the candidate answers after the edit (%):

| Model | LRE | SCA |
|---|---:|---:|
| Llama | 45.69 | **83.94** |
| Qwen | 47.08 | **85.35** |
| GLM | 44.19 | **72.50** |

RAVEL writing runs are not finished, so they are left out here. Per-attribute numbers are in [results/](results/README.md).

## Getting started

Run everything from the repository root; there is no package to install. The unit tests only need NumPy and run on a CPU:

```bash
pip install numpy
bash scripts/check.sh
```

The experiments also need a GPU, the packages in `requirements.txt`, model weights, and prepared data:

```bash
pip install -r requirements.txt
export SCA_MODEL_ROOT=/path/to/models

python run.py --list
CUDA_VISIBLE_DEVICES=0 python run.py --data-root ./data --seed 1 interference llama-8b
```

Model weights, name lists and cached hidden states are not in this repository, so the experiments will not run from a fresh clone alone. [docs/data.md](docs/data.md) describes the expected files, and [docs/reproduction.md](docs/reproduction.md) lists the command behind each result.

## Code layout

| Directory | Contents |
|---|---|
| `method/` | attribute bases, reading and writing |
| `baselines/` | LRE, RAVEL and GFR |
| `preprocessing/` | name sampling, model answers and test pairs |
| `experiments/` | controls, ablations, indirect questions and role construction |
| `common/` | model loading, scoring, metrics and paths |
| `tools/` | audits and one-off checks |
| `configs/`, `results/` | fixed settings and aggregate results |

## Paper

The manuscript is in preparation. A citation will be added when it is available.

## License

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). Academic research, teaching and other noncommercial uses are allowed; commercial use is not. Upstream baseline code vendored in [third_party/](third_party/README.md) and the file adapted from RAVEL keep their own licenses, as noted in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
