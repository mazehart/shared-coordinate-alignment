# Upstream dependencies

RAVEL, relations (LRE), pyvene and baukit are vendored unmodified under [third_party/](../third_party/README.md),
with their commits and licenses. The copies used for the paper's runs match those commits file for file.

- GFR: https://github.com/shauli-ravfogel/geometric-recall-neurips.git — 7011b785877e855ed9d1b63c0ce10be1b7ae2038

Its `probe/` package is expected under `data/runs/gfr_matched/read/`. The four modules used
(`__init__.py`, `data.py`, `metrics.py`, `probes.py`) match that commit.
