# Shared Coordinates Between Names and Attribute Concepts in Language Models

[Results by figure and table](results/README.md) · [Reproduction](docs/reproduction.md) · [Data layout](docs/data.md)

English | [中文](README_zh.md)

A language model can tell you that Marie Curie was a physicist. It also has a representation of the word *Physicist* on its own. This repository contains the code for Shared Coordinate Alignment (SCA), which tests whether the name and the word share coordinates inside the model.

![Marie Curie and Physicist projected onto a shared occupation basis](assets/figure1.png)

## How it works

For each attribute, such as occupation or birth city, SCA takes gradients of the model's answer scores with respect to the name's hidden state. The leading directions of those gradients form a basis for that attribute. Names and isolated words are projected onto the same basis, with no learned map between them.

- **Reading:** rank candidate words by how well their coordinates match the name's.
- **Writing:** write the target word’s coordinates into the corresponding attribute subspace of the name’s hidden state. Leave the rest of the state unchanged and ask the question again.

The `replace` function in [method/coordinates.py](method/coordinates.py) implements this writing step.

## Results

We test Llama-3.1-8B-Instruct, Qwen3-8B and GLM-4-9B-0414 on seven attributes: birth city, country and continent, occupation, industry, occupational domain, and gender. Correct answers are the model's own answers, not external facts. Scores average the seven attributes over three draws of 100 test names.

Reading, balanced accuracy (%):

| Model | RAVEL | LRE | GFR | SCA |
|---|---:|---:|---:|---:|
| Llama 3.1 8B | 51.39 | 48.61 | 53.22 | **61.69** |
| Qwen3 8B | 44.73 | 44.19 | 50.24 | **58.86** |
| GLM-4 9B | 48.95 | 39.22 | 47.99 | **58.91** |

SCA is strongest on birth city, birth country and occupation. The RAVEL probe reads gender and occupational domain better in all three models.

Writing, how often the target ranks first among the candidate answers after the edit (%):

| Model | RAVEL | LRE | SCA |
|---|---:|---:|---:|
| Llama 3.1 8B | 17.14 | 45.69 | **83.94** |
| Qwen3 8B | 22.62 | 47.08 | **85.35** |
| GLM-4 9B | 18.74 | 44.19 | **72.50** |

Per-attribute numbers are in [results/](results/README.md).

## Getting started

Run the CPU tests and list the available experiments from the repository root.

```bash
python3 -m pip install numpy
bash scripts/check.sh
python3 run.py --list
```

The [result tables](results/README.md) are included. For model runs, see the
[experiment instructions](docs/reproduction.md) and [GFR dependency](third_party/README.md#gfr).
Raw records and model weights are stored separately.

## Code layout

| Directory | Contents |
|---|---|
| `method/` | attribute bases, reading and writing |
| `baselines/` | LRE, RAVEL and GFR |
| `preprocessing/` | name sampling, model answers and test pairs |
| `experiments/` | controls, ablations, indirect questions and role construction |
| `common/` | model loading, scoring, metrics and paths |
| `tools/` | result aggregation and vocabulary splits |
| `configs/`, `results/` | fixed settings and aggregate results |

## License

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). Academic research, teaching and other noncommercial uses are allowed; commercial use is not. Upstream baseline code vendored in [third_party/](third_party/README.md) and the file adapted from RAVEL keep their own licenses, as noted in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
