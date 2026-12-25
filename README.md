<h1 align="center">Shared Coordinates Between Names and Attribute Concepts in Language Models</h1>

<p align="center"><strong>Shared Coordinate Alignment (SCA)</strong></p>

<p align="center"><a href="README.md">English</a> · <a href="README_zh.md">中文</a></p>

How does the representation of a name relate to the representation of an isolated attribute word, such as *physicist*? Shared Coordinate Alignment (SCA) identifies attribute-specific directions in language model representations using gradients of answer scores. It then reads an attribute by comparing name and word coordinates, and writes an attribute by replacing the corresponding coordinates of a name with those of the target word.

SCA is evaluated on three language models and seven attributes. The experiments examine attribute reading and writing, coordinate correspondence, attribute independence, generalization to indirect questions, and composition of attribute words into a role.

## Models

| Model | Checkpoint | Representation layer |
|---|---|---:|
| Llama 3.1 8B | [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 8 |
| Qwen3 8B | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 13 |
| GLM-4 9B | [GLM-4-9B-0414](https://huggingface.co/zai-org/GLM-4-9B-0414) | 15 |

Indirect answers are evaluated using Qwen3.6-27B. The experiment configurations also retain the initial Olmo-3-7B-Instruct judge.

## Main Results

**Attribute reading (balanced accuracy, %).** SCA achieves the highest scores among the four evaluated readers for the following attributes in all three models.

| Attribute | Llama | Qwen | GLM |
|---|---:|---:|---:|
| Birth country | 75.18 | 69.15 | 69.51 |
| Birth city | 39.25 | 51.09 | 39.70 |
| Occupation | 51.98 | 61.03 | 58.96 |

**Indirect questions (target agreement, %).** Replacing attribute coordinates changes answers beyond direct attribute labels.

| Model | Before | After |
|---|---:|---:|
| Llama | 3.89 | 69.30 |
| Qwen | 3.00 | 58.59 |
| GLM | 3.67 | 70.19 |

See [experimental results](results/README.md) for the full set of aggregate measurements, including matched writing trials, coordinate controls, ablation, interference, and role composition.

## Repository Structure

- [sca/](sca/): Core coordinate operations, model utilities and attribute basis estimation.
- [baselines/](baselines/): RAVEL/MDAS, LRE and GFR comparison methods.
- [preprocessing/](preprocessing/): Name sampling, reference sets, factual answers and matched trial construction.
- [experiments/](experiments/): Reading, writing, coordinate correspondence, ablation, indirect evaluation and role composition.
- [configs/](configs/): Experimental parameters and selected attribute dimensions.
- [results/](results/): Aggregate results.
- [scripts/](scripts/) and [tests/](tests/): Reproduction checks and unit tests.

## Installation

For the core coordinate operations and CPU tests:

```bash
pip install -e .
```

For model-based experiments, install the dependencies in [requirements.txt](requirements.txt) in a compatible GPU environment. See [baseline dependencies](docs/upstream.md) for the pinned upstream versions.

The model loader accepts local Hugging Face checkpoints via `SCA_MODEL_ROOT` or individual model path overrides. It can also use existing Hugging Face snapshots; weights are not bundled.

## Quick Start

The core coordinate replacement operation can be used independently of model loading. Given a representation, the reference mean, an orthonormal attribute basis, and target coordinates:

```python
import numpy as np
from sca.coordinates import replace

state = np.array([1.0, 2.0, 3.0])
mean = np.zeros(3)
basis = np.array([[1.0], [0.0], [0.0]])
target = np.array([4.0])

edited = replace(state, mean, basis, target)
print(edited)  # [4. 2. 3.]
```

The selected attribute coordinate changes; the orthogonal component remains unchanged.

## Experiment Reproduction

The full experiments require model checkpoints and the reference/held-out data and artifacts described in [Data and Reproducibility](docs/data.md). The aggregate results are included; raw inputs, activation caches and model weights are not distributed in this repository.

```bash
# List experiment commands
sca --list

# Verify the core implementation
bash scripts/check.sh

# Validate reading from a prepared data root
sca --data-root ./data coordinate-controls --check

# Attribute writing and role composition
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data --seed 1 interference llama-8b
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data --seed 2 compose-roles qwen3-8b

# Generate indirect answers, then evaluate frozen answers
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data --seed 0 indirect-qa glm4-9b
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data judge-indirect-qa judge
```

The experimental settings, including selected widths, are fixed in [configs/](configs/). See the data guide before running against existing checkpoints or generating new ones.
