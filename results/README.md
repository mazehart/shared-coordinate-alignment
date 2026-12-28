# Shared Coordinate Alignment results

These CSVs contain aggregate results for Llama-3.1-8B-Instruct, Qwen3-8B and GLM-4-9B-0414. The raw names, responses and hidden states are stored separately. The model's own answers define the labels.

[Experiment settings](../configs/experiment.json) · [Selected dimensions](../configs/selected_widths.csv) · [Reproduction guide](../docs/reproduction.md)

## Main results

Each model uses three draws of 100 names. Rates average seven attributes. Qwen3.6-27B scores the indirect answers.

| Measure (%) | Llama 3.1 8B | Qwen3 8B | GLM-4 9B |
|---|---:|---:|---:|
| Balanced reading accuracy | 61.69 | 58.86 | 58.91 |
| Permuted / rotated / random | 13.52 / 12.60 / 12.75 | 12.40 / 12.09 / 11.78 | 14.46 / 13.71 / 13.57 |
| Writing target hit rate | 83.94 | 85.35 | 72.50 |
| Indirect agreement with original, before → after | 65.30 → 25.62 | 53.59 → 23.89 | 56.92 → 26.06 |
| Indirect agreement with target, before → after | 5.70 → 63.14 | 6.49 → 53.21 | 6.79 → 55.13 |
| Attribute match, blank → composed | 22.3 → 77.0 | 26.5 → 72.7 | 34.4 → 70.7 |
| Top-10 name recall, blank → composed | 10.0 → 51.3 | 10.0 → 28.3 | 10.0 → 53.7 |

## Figures and tables

| Paper | Analysis | Code | Data |
|---|---|---|---|
| Figures 1–2, Table 1 | Shared coordinates | [Projection and writing](../method/coordinates.py) | Conceptual diagrams and method comparison |
| Tables 7–8 | Sampling and layer selection | [Sampling](../preprocessing/sample_names.py) · [Reference set](../preprocessing/build_reference.py) | [Settings](../configs/experiment.json) |
| Figure 3, Table 10 | Ablation across layers and prompts | [Layers](../experiments/layer_scan.py) · [Positions](../preprocessing/position_prompts.py) | [Probability ratios](factual_layer_scan.csv) · [Drops by prompt](identifying_stability.csv) |
| Table 9 | Attribute directions and dimension selection | [Basis](../method/attribute_basis.py) · [Industry basis](../method/industry_basis.py) · [Selection](../experiments/select_width.py) · [Industry](../experiments/industry_read.py) | [Dimensions and reading scores](../configs/selected_widths.csv) |
| Tables 2, 11 | Reading accuracy and variation across draws | [SCA](../experiments/reading_data.py) · [RAVEL](../baselines/ravel/probe.py) · [LRE](../baselines/lre/read.py) · [GFR](../baselines/gfr/read.py) | [Means and SDs](reading_baselines.csv) · [SCA, GFR and RAVEL by draw](reading_vocab_split_by_seed.csv) |
| Table 3 | Coordinate alignment | [Permutations and rotations](../experiments/coordinate_controls.py) | [Accuracy by draw](reading_coordinate_controls.csv) |
| Table 13 | Reading inside and outside the fitting vocabulary | [Group scores](../tools/reading_vocab_split.py) | [Summary](reading_vocab_split.csv) · [By draw](reading_vocab_split_by_seed.csv) |
| Table 14 | Agreement across name positions | [Predictions](../experiments/name_position.py) · [Agreement](../experiments/position_summary.py) | [Point estimates](position_agreement.csv) |
| Tables 4, 12 | Matched writing | [SCA](../experiments/write_matched.py) · [RAVEL](../baselines/ravel/mdas.py) · [LRE](../baselines/lre/write.py) | [SCA](writing_sca.csv) · [RAVEL and LRE](writing_baselines.csv) |
| Tables 5, 15–16 | Indirect questions | [Open questions](../experiments/indirect_qa.py) · [Additional attributes](../experiments/indirect_plan.py) · [Birth country](../experiments/indirect_country.py) · [Scoring](../tools/indirect_seven_report.py) | [Both judges by draw](indirect_seven.csv) |
| Figure 4 | Attribute interference | [Write and query](../experiments/interference.py) | [All attribute pairs](interference.csv) |
| Tables 6, 17–18 | Profile composition and name recall | [Profiles](../experiments/provider_profiles.py) · [Composition](../experiments/compose_roles.py) | [Blank and composed states](role_composition.csv) |

## Reading the results

- Reading accuracy averages recall over distinct nonempty answers. The vocabulary split omits a group from its mean when that draw has no eligible classes. Attribute means in `reading_baselines.csv` are rounded after aggregation.
- Writing uses 30,458 matched ordered pairs. Compute `100 × hits / n` within each draw. For Figure 4, off-diagonal `pct` gives retention, so the change rate is `100 − pct`.
- Both judges score the same 18,900 pairs of indirect answers. The gender questions use pronouns.
- Composition uses 100 candidate names per draw. Attribute match is `100 × mean_attributes / 7`. Top-10 recall is `100 × R@10 / n`.
