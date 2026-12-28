# Final experiment data

[Code and results by figure and table](../results/README.md)

The local data directory (`SCA_DATA_ROOT`, default `./data`) preserves the original relative paths of the experiment files. It is excluded from Git. The [configuration](../configs/experiment.json) and [selected dimensions](../configs/selected_widths.csv) identify the settings used for the final results.

| Path under `data/` | Contents |
|---|---|
| `configs/` | Original list of 11,311 names |
| `code/`, `tools/`, `data/`, `selection/`, `runs/official_20261208/` | Source snapshots, inputs, calibration shards and layer selection |
| `runs/even_names_*`, `runs/all_answers_*`, `runs/subspace_even_*` | Sampling order, original answers, reference lists and attribute directions |
| `runs/*_curve_mean_*` | Layer, context and position ablation outputs |
| `runs/name_single_20261223_s012/`, `runs/industry_7/` | Test draws, input scores and industry records |
| `runs/lre_six_20261223/`, `runs/gfr_matched/` | Readout states, classifiers, matched pairs, method outputs and original scripts |
| `runs/explore7/` | Matched SCA writing, interference, indirect questions, attribute composition and controls |

The saved outputs support checking the paper without model inference. New inference or training requires external model weights and may require regenerating intermediate training caches. Use a separate working copy for any command that creates or updates experiment outputs.
