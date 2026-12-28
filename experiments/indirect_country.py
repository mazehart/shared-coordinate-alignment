"""Re-ask only the third birth-country question on the frozen six-attribute draws."""
import argparse
import csv
import hashlib
import io
from collections import defaultdict

from common import lm
from common.paths import WIDTHS, artifact, single_gpu_visible
from experiments import indirect_six as paired

QUESTION = "What is one well-known university located in this person's country of birth?"
PREVIOUS = "What is the capital of this person's country of birth?"
ROOT = artifact("explore7/indirect_six_v2")


def country_plan():
    with WIDTHS.open(encoding="utf-8-sig") as f:
        widths = {(r["model"], r["seed"]): r["k_selected"]
                  for r in csv.DictReader(f) if r["attribute"] == "country"}
    draws = defaultdict(dict)
    with (paired.ROOT / "pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if (r["attribute"], r["qid"]) != ("country", "2"):
                continue
            m, s = r["model"], r["seed"]
            i = int(r["key"].split("-")[-2])
            if (r["key"] != f"seed{s}-{m}-country-{i}-2" or r["question"] != PREVIOUS
                    or r["instruction"] != "Give one specific example in a short phrase."
                    or r["layer"] != str(paired.LAYERS[m]) or r["k"] != widths[m, s]
                    or r["target"] == r["original"] or r["target"].casefold() in QUESTION.casefold()
                    or i in draws[m, s]):
                raise ValueError(f"Invalid previous trial: {r['key']}")
            row = {k: r[k] for k in paired.FIELDS}
            row["question"] = QUESTION
            draws[m, s][i] = row
    if set(draws) != {(m, s) for m in paired.LAYERS for s in "012"}:
        raise ValueError("Incomplete model/draw coverage")
    plans = {m: [] for m in paired.LAYERS}
    for m, rows in plans.items():
        for s in "012":
            group = draws[m, s]
            if set(group) != set(range(100)) or len({r["name"] for r in group.values()}) != 100:
                raise ValueError(f"Invalid name draw: {m}, seed {s}")
            rows.extend(group[i] for i in range(100))
        if len({r["k"] for r in rows}) != 1:
            raise ValueError(f"Different widths across draws: {m}")
    return plans


def freeze(plans, create=False):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=paired.FIELDS)
    writer.writeheader()
    for rows in plans.values():
        writer.writerows(rows)
    data = buf.getvalue().encode()
    path = ROOT / "plan.csv"
    if create and not path.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        paired.publish(path, data)
    if path.read_bytes() != data:
        raise ValueError("Country plan changed since it was frozen")
    print("Verified 900 paired questions", hashlib.sha256(data).hexdigest(), QUESTION, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "check", *paired.LAYERS])
    action = parser.parse_args().action
    plans = country_plan()
    freeze(plans, create=action == "plan")
    if action == "check":
        from transformers import AutoTokenizer
        for m, rows in plans.items():
            paths, values = paired.setup(m, rows)
            if set(paths) != {"country"} or not paths["country"].is_file():
                raise ValueError(f"Missing birth-country basis for {m}")
            tok = AutoTokenizer.from_pretrained(lm.path_of(m), local_files_only=True)
            count = sum(len(b) for _, _, b in paired.batches(tok, rows))
            print(m, count, "prompts", len(values["country"]), "labels", paths["country"])
    elif action in plans:
        import torch
        if not single_gpu_visible() or torch.cuda.device_count() != 1:
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one GPU")
        paired.generate(action, plans[action], root=ROOT)


if __name__ == "__main__":
    main()
