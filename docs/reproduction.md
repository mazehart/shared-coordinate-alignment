# Running the experiments

[Results by figure and table](../results/README.md) · [Data layout](data.md) · [Baseline sources](../third_party/README.md)

## From a clean checkout

Run these commands at the repository root. The tests use NumPy on CPU.

```bash
python3 -m pip install numpy
bash scripts/check.sh
python3 run.py --list
```

## With saved experiment records

Set `SCA_DATA_ROOT` to the directory containing `runs/` and `configs/`.
The original model outputs and hidden states are separate from the [aggregate results](../results/).
Use a working copy for commands that write experiment outputs.

```bash
export SCA_DATA_ROOT=/path/to/data
python3 run.py indirect-seven-report --check
```

The [seven-attribute report](../tools/indirect_seven_report.py) compares the saved
judgments in `runs/explore7/indirect_seven_olmo_v4/` with [the published rates](../results/indirect_seven.csv).
The [alignment check](../experiments/coordinate_controls.py) also needs PyTorch and the cached states.

```bash
python3 -m pip install -r requirements.txt
python3 run.py coordinate-controls --check
```

## Model runs

Set `SCA_MODEL_ROOT` to the directory containing the [model checkpoints](../common/models.py).
Model inference requires a GPU and the relevant [prepared inputs](data.md).
For GFR, also prepare the [external probe](../third_party/README.md#gfr).

The [command list](../configs/commands.json) maps each experiment to its module and working directory.
The [experiment settings](../configs/experiment.json) and [selected dimensions](../configs/selected_widths.csv)
specify the configuration used for the reported results.
