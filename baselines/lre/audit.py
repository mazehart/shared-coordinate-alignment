"""Read-only protocol audit. Run from any directory after syncing read5 results."""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from pathlib import Path
from itertools import product
import json
import math

base = artifact('lre_six_20261223/read5')
read = selected = 0
for model, attr, trial in product(
    ['llama-8b', 'qwen3-8b', 'glm4-9b'],
    ['occupation', 'country', 'city', 'continent', 'domain', 'gender'],
    range(3),
):
    task = base / 'official_results' / model / attr / str(trial)
    output = task / 'reading.json'
    metrics = base / 'reference_selection' / f'lre_ref_{model}_{attr}_{trial}.json'
    if not output.exists():
        assert not metrics.exists(), metrics
        continue
    data = json.loads(output.read_text())
    assert (data['model'], data['attribute'], data['trial']) == (model, attr, trial)
    assert data['n_train_samples'] == 5 and 'held' not in data
    assert data['layer'] == {'llama-8b': 8, 'qwen3-8b': 13, 'glm4-9b': 15}[model]
    grid = [i * (0.5 if model == 'llama-8b' else 0.25) for i in range(21)]
    assert sorted(map(float, data['read'])) == grid
    assert all(len(predictions) == 300 for predictions in data['read'].values())
    read += 1
    if metrics.exists():
        row = json.loads(metrics.read_text())
        assert (row['model'], row['attribute'], row['trial']) == (model, attr, trial)
        assert row['reference_names'] == 2995 and len(set(row['excluded'])) == 5
        assert row['grid'] == grid and len(row['selection_BA']) == 21
        assert row['beta'] == grid[row['selection_BA'].index(max(row['selection_BA']))]
        assert len(row['test_BA']) == 3 and all(math.isfinite(x) for x in row['test_BA'])
        assert row['parity'] >= 299
        selected += 1
print(f'5-shot reads {read}/54, reference selections {selected}/54')
