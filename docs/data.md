# Data and reproducibility

Set `SCA_DATA_ROOT` or pass `python run.py --data-root PATH`. The directory is local, excluded from Git and separate from the source code. It may be placed on any machine. The original cache keys remain inside `data/runs` to preserve compatibility with historical metadata; no source code is executed from those paths except the upstream baseline dependencies.

- `configs/pantheon_unique_names.json`: authorized name inventory.
- `runs/subspace_even_*`: reference lists and six attribute basis tensors.
- `runs/name_single_20261223_s012`: frozen test plans and per-draw carrier/deletion scores.
- `runs/name_write_six_20261223`: supplementary fixed-width carrier scores.
- `runs/lre_six_20261223`: fixed trial manifests, held-out states, word states, LRE/RAVEL test pairs and baseline artifacts.
- `runs/industry_7`: industry extension inputs and cached scores.
- `runs/explore7`: frozen experiment records (including provider profiles and indirect-answer pairs).

Large upstream training checkpoints and Jacobian caches can be regenerated using the corresponding baseline commands; they are not included in the Git repository. Raw names, model responses and tensors are not published in Git. The independent local data snapshot is for the owner's research use only.

The selected-width and role protocols are fixed by the files in `configs/`. Use fresh output data for reruns where existing historical checkpoints use a different fingerprint. No model weights are bundled.

The local snapshot includes the exact adapted upstream Python files, frozen pairs and basis tensors. The LRE Jacobian caches and RAVEL weights are not part of this lightweight snapshot. Use a separate output directory for clean training; this snapshot is sufficient for CPU coordinate validation and frozen answer audit.
