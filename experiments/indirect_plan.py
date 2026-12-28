"""Freeze the three additional semantic tasks on the original name draws."""
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter

from common.paths import RUNS, WIDTHS, artifact
from experiments.indirect_six import ATTRS, FIELDS, LAYERS, ROOT, publish


QUESTIONS = {
    "continent": (
        "What is a major river on the continent where this person was born?",
        "What is a well-known mountain peak on the continent where this person was born?",
        "What is a famous natural landmark on the continent where this person was born?",
    ),
    "industry": (
        "What is one specialized activity typical of this person's industry?",
        "What is one concrete product or outcome typical of this person's industry?",
        "What is one well-known organization associated with this person's industry?",
    ),
    "domain": (
        "What is one typical occupation in this person's broader field of work?",
        "What is one specialized branch of this person's broader field of work?",
        "What is one example of a notable achievement in this person's broader field of work?",
    ),
}
SEMANTIC = "Give one specific example in a short phrase."
SOURCES = ("selected_direct", "interference_rep1", "interference_rep2")


def targets(original, values, seed, attr):
    """Same seeded bipartite matching as the three original tasks."""
    rng = random.Random(seed)
    labels = list(values)
    assert len(labels) == len(set(x.casefold() for x in labels)) and "St" not in labels
    rng.shuffle(labels)
    slots = [labels[i % len(labels)] for i in range(len(original))]
    choices = [[j for j, t in enumerate(slots) if t != old] for old in original]
    for possible in choices:
        rng.shuffle(possible)
    owner = {}

    def put(i, seen):
        for j in choices[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or put(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(original)):
        if not put(i, set()):
            raise ValueError(f"Cannot balance eligible targets for {attr}, seed {seed}")
    result = {i: slots[j] for j, i in owner.items()}
    assert Counter(result.values()) == Counter(slots)
    return [result[i] for i in range(len(original))]


def plan():
    import torch
    with WIDTHS.open() as f:
        widths = {(r["model"], r["attribute"], int(r["seed"])): int(r["k_selected"])
                  for r in csv.DictReader(f)}
    assert len(widths) == 63 and tuple(QUESTIONS) == ATTRS
    prior = artifact("explore7/semantic_qwen27b/pairs.csv")
    with prior.open(newline="") as f:
        old = list(csv.DictReader(f))
    assert len(old) == 8100
    rows = []
    for model, layer in LAYERS.items():
        meta = json.loads((RUNS / "lre_six_20261223/industry_ext/inputs" / f"{model}.json").read_text())
        for seed, subdir in enumerate(SOURCES):
            src = artifact(f"explore7/{subdir}/{model}.pt")
            z = torch.load(src, map_location="cpu", weights_only=True)
            names = z["names"]
            assert z["ended"] and (model, layer, seed) == (z["model"], z["layer"], z["seed"])
            assert len(set(names)) == len(names) == 100
            assert set(names) == {r["name"] for r in old if r["model"] == model and int(r["seed"]) == seed}
            for a, questions in QUESTIONS.items():
                k = widths[model, a, seed]
                values = z["values"][a]
                spec = meta["attrs"][a]
                assert names == spec["test"][100*seed:100*(seed+1)] and spec["values"] == values
                assert k in z["k"][a] and 20 <= k <= 100
                col = z["rows"][a].index(("none", 0, -1))
                scores = z["logp"][a][:, col]
                assert scores.shape == (100, len(values)) and torch.isfinite(scores).all()
                original = [values[i] for i in scores.argmax(-1).tolist()]
                dest = targets(original, values, seed, a)
                assert all(t != x for x, t in zip(original, dest))
                counts = Counter(dest)
                print(model, seed, a, k, "targets", len(counts), min(counts.values()), max(counts.values()))
                for i, (name, base, target) in enumerate(zip(names, original, dest)):
                    for qid, question in enumerate(questions):
                        assert not re.search(r"\b" + re.escape(target) + r"\b", question, re.I)
                        key = f"s{seed}-{model}-{a}-{i}-{qid}"
                        rows.append((key, model, seed, layer, k, name, base, target, a, qid, question, SEMANTIC))
    assert len(rows) == len({row[0] for row in rows}) == 8100
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(FIELDS)
    writer.writerows(rows)
    return buf.getvalue().encode()


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    dest = ROOT / "plan.csv"
    data = plan()
    if dest.exists():
        assert dest.read_bytes() == data, "A different plan is already frozen"
    else:
        publish(dest, data)
    print("plan verified", len(data), hashlib.sha256(data).hexdigest())
