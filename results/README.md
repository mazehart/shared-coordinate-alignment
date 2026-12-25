# Aggregate experimental results

These CSVs are the verified snapshot from the research run on 2026-12-25. No personal names, raw responses, donor profiles, model weights or activation tensors are included.

- reading_baselines: balanced accuracy mean and sample SD over three draws, as reported in the verified result table.
- writing_sca / writing_baselines: target recovery on matched trials; N and hits are per draw. LRE hits are averaged across three fits. Unfinished RAVEL rows have blank scores, not zeros.
- reading_coordinate_controls: selected-width correspondence, permutations, rotations and chance; 100 transformations each.
- attribute_removal: retention slope for selected attribute and matched random directions.
- factual_layer_scan: per-layer probability-ratio aggregation.
- interference: diagonal hits, off-diagonal retained answers (change = 100 - pct), three draws. Original-answer trials are excluded from hits/trials.
- indirect_qa: paired before/after scores from the 27B judge and initial Olmo judge; the primary judge is Qwen3.6-27B. Entries are grouped by generator, seed and attribute.
- role_composition: recovered attribute counts and provider-name ranking on the fixed reference-mean blank versus constructed role; all-seven and recall counts are percentages because each draw contains 100 providers.
- position_agreement: same predicted candidate across two name positions, draw 0 only.
