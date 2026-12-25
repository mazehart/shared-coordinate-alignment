# Vendored upstream code

These directories are unmodified copies of the upstream baselines at the commits below.
Each copy was checked file by file against a fresh clone of that commit. Only the parts the
baselines import are included. Each keeps its own license; the noncommercial terms in
[../LICENSE.md](../LICENSE.md) do not apply to them.

| Directory | Upstream | Commit | Included | License |
|---|---|---|---|---|
| `ravel/` | [explanare/ravel](https://github.com/explanare/ravel) | `e421fc9e132b3613b1d0020f856d539217fb30ca` | `src/`, `scripts/` (without `demos/`) | MIT, [ravel/LICENSE](ravel/LICENSE) |
| `relations/` | [evandez/relations](https://github.com/evandez/relations) | `1b9ec3cf2b8368e42bde7e80fcef384312a6ec07` | `src/` | MIT, [relations/LICENSE](relations/LICENSE) |
| `pyvene/` | [stanfordnlp/pyvene](https://github.com/stanfordnlp/pyvene) | `d29f9591ca61753d66ba25f6cc3a4c05bab48480` | `pyvene/` | Apache 2.0, [pyvene/LICENSE](pyvene/LICENSE) |
| `baukit/` | [davidbau/baukit](https://github.com/davidbau/baukit) | `9d51abd51ebf29769aecc38c4cbef459b731a36e` | `baukit/nethook.py` | MIT, declared in [baukit/setup.cfg](baukit/setup.cfg); the repository has no license file |

The GFR probe comes from [shauli-ravfogel/geometric-recall-neurips](https://github.com/shauli-ravfogel/geometric-recall-neurips)
at `7011b785877e855ed9d1b63c0ce10be1b7ae2038`. Place its `probe/` package under `data/runs/gfr_matched/read/`
before running `baselines/gfr/read.py`.
