# Shared Coordinate Alignment (SCA)

Private research-code snapshot for **Shared Coordinates Between Names and Attribute Concepts in Language Models**.

This repository is intentionally separated from the multi-paper name_structure workspace. It includes the SCA experiment implementations, selected-width runtime parameters, and paper figure/table generation scripts. The original research workspace is unchanged. Manuscript, raw answer/name records, model weights, hidden-state tensors, logs, checkpoints, old manuscript versions, third-party checkouts and credentials are not tracked.

## Entry points
| Paper component | Source |
| --- | --- |
| Attribute basis and gradient construction | runs/subspace_even_llama-8b_20261119_01/ |
| Matched reading and selected widths | runs/lre_six_20261223/full_read_v1/, reference_selection/, probe/ |
| GFR reading baseline | runs/gfr_matched/read/ |
| LRE and RAVEL/MDAS writing baselines | runs/lre_six_20261223/read5/, mdas512.py, industry_ext/ |
| Industry attribute | runs/industry_7/ |
| Direct SCA replacement and matched writing | runs/explore7/selected_direct/, paired_direct/ |
| Direction removal, rotations, prompt position | runs/explore7/selected_controls_20261225/ |
| Interference (three draws) | runs/explore7/optimal_interference/, interference_rep1/, interference_rep2/ |
| Indirect QA (three draws) and judging | runs/explore7/semantic_selected/, semantic_rep1/, semantic_rep2/, semantic_qwen27b/ |
| Role composition (three draws) | runs/explore7/profile_reference_selected/, role_rep1/, role_rep2/ |
| Manuscript table and figure generation | paper-tools/ |

## Runtime and data
This is a code-only snapshot of experiments developed on a Linux GPU server. It is **not** an out-of-the-box reproducibility release: several entry points still expect the original run/cache layout, including the frozen inputs, reference-name lists, hidden-state caches, matched writing trials, and paper tables. Those files must be supplied separately by the authorized research team. For the selected-controls and paper-tools entry points, the full experimental sca_k.csv also includes previously measured reading scores and is therefore not included here; use the original full file locally. Other experiment directories include only the selected widths. Never fabricate the missing results.

Set PYTHONPATH to the repository's tools directory. Model locations use SCA_MODEL_ROOT (default ~/models), and individual Llama/judge paths can be overridden with PERSONA_MODEL/PERSONA_JUDGE. Some scripts retain the original workspace logical layout under ~/projects/persona_check. Use your own authorized local data paths. Set CUDA_VISIBLE_DEVICES to an available GPU UUID; do not run old scripts on an occupied GPU. Legacy RAVEL queue protection can be enabled by setting SCA_LEGACY_QUEUE_GPU to the relevant local UUID.

Primary dependencies are Python, PyTorch, Transformers, NumPy, SciPy, scikit-learn, datasets, pyvene and Matplotlib. See docs/upstream.md for the recorded upstream commits. Do not execute training until the inputs and GPU allocation have been checked.

Snapshot: 2026-12-25. Experiment sources are preserved; only machine-specific model and card selectors were generalized in this copy. Validation here is syntax-level, not a complete training rerun.
