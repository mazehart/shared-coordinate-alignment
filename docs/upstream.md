# Upstream dependencies

The following upstream versions were recorded in the original local checkouts. Clone them locally if needed; they are not vendored here, except for one adapted RAVEL file listed in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

- RAVEL: https://github.com/explanare/ravel.git — e421fc9e132b3613b1d0020f856d539217fb30ca
- LRE / relations: https://github.com/evandez/relations.git — 1b9ec3cf2b8368e42bde7e80fcef384312a6ec07
- pyvene: https://github.com/stanfordnlp/pyvene — d29f9591ca61753d66ba25f6cc3a4c05bab48480
- baukit: https://github.com/davidbau/baukit — 9d51abd51ebf29769aecc38c4cbef459b731a36e
- GFR: https://github.com/shauli-ravfogel/geometric-recall-neurips.git — 7011b785877e855ed9d1b63c0ce10be1b7ae2038

RAVEL, relations, pyvene and baukit are expected under data/runs/lre_six_20261223/upstream; GFR’s probe package is expected under data/runs/gfr_matched/read. The original server may contain locally adapted copies, so these commits are upstream provenance rather than proof that every upstream server file matches them.
