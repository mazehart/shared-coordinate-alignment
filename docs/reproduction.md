# Reproduction Guide

## Installation

The repository is run in place; no package installation is needed. The core coordinate operations and CPU tests only require NumPy:

```bash
pip install numpy
```

For model-based experiments, install the dependencies in [requirements.txt](../requirements.txt) in a compatible GPU environment. See [baseline dependencies](upstream.md) for the pinned upstream versions.

The model loader accepts local Hugging Face checkpoints via `SCA_MODEL_ROOT` or individual model path overrides. It can also use existing Hugging Face snapshots; weights are not bundled.

## Quick Start

The core coordinate replacement operation can be used independently of model loading. Given a representation, the reference mean, an orthonormal attribute basis, and target coordinates:

```python
import numpy as np
from method.coordinates import replace

state = np.array([1.0, 2.0, 3.0])
mean = np.zeros(3)
basis = np.array([[1.0], [0.0], [0.0]])
target = np.array([4.0])

edited = replace(state, mean, basis, target)
print(edited)  # [4. 2. 3.]
```

The selected attribute coordinate changes; the orthogonal component remains unchanged.

## Experiment Reproduction

The full experiments require model checkpoints and the reference/held-out data and artifacts described in [Data and Reproducibility](data.md). The aggregate results are included; raw inputs, activation caches and model weights are not distributed in this repository.

```bash
# List experiment commands
python run.py --list

# Verify the core implementation
bash scripts/check.sh

# Validate reading from a prepared data root
python run.py --data-root ./data coordinate-controls --check

# Attribute writing and role composition
CUDA_VISIBLE_DEVICES=0 python run.py --data-root ./data --seed 1 interference llama-8b
CUDA_VISIBLE_DEVICES=0 python run.py --data-root ./data --seed 2 compose-roles qwen3-8b

# A single generation run (one model and one seed)
CUDA_VISIBLE_DEVICES=0 python run.py --data-root ./data --seed 0 indirect-qa glm4-9b

# Full 27B evaluation requires all three frozen pairs.csv files
# (three models × three seeds, 8,100 pairs in total).
# Check the prepared data before scoring.
python run.py --data-root ./data judge-indirect-qa data
CUDA_VISIBLE_DEVICES=0 python run.py --data-root ./data judge-indirect-qa judge
```

The experimental settings, including selected widths, are fixed in [configs/](../configs/). See the data guide before running against existing checkpoints or generating new ones.

## Results and Commands

Preprocessing commands are listed by `python run.py --list`.

| Result | Commands |
|---|---|
| [reading_baselines.csv](../results/reading_baselines.csv) | `select-width`, `read-attributes`, `industry-read`, `ravel-probe`, `lre-read`, `lre-read-industry`, `gfr-read` |
| [writing_sca.csv](../results/writing_sca.csv) | `write-matched` |
| [writing_baselines.csv](../results/writing_baselines.csv) | `lre-write`, `lre-write-industry`, `ravel-mdas`, `ravel-mdas-industry` |
| [reading_coordinate_controls.csv](../results/reading_coordinate_controls.csv) | `coordinate-controls` |
| [attribute_removal.csv](../results/attribute_removal.csv) | `attribute-ablation` |
| [factual_layer_scan.csv](../results/factual_layer_scan.csv) | `layer-scan` |
| [interference.csv](../results/interference.csv) | `interference` |
| [indirect_qa.csv](../results/indirect_qa.csv) | `indirect-qa`, `judge-indirect-qa` |
| [role_composition.csv](../results/role_composition.csv) | `compose-roles` |
| [position_agreement.csv](../results/position_agreement.csv) | `name-position`, `position-summary` |
