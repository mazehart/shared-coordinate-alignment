"""Paired indirect decoding shared by the six-attribute run and the country update."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from common import lm
from common.paths import RUNS, WIDTHS, artifact

ROOT = artifact("explore7/indirect_six_v1")
ATTRS = ("continent", "industry", "domain")
LAYERS = {"llama-8b": 8, "qwen3-8b": 13, "glm4-9b": 15}
FIELDS = "key model seed layer k name original target attribute qid question instruction".split()
BATCH = 20


def read_plan():
    with (ROOT / "plan.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == FIELDS, reader.fieldnames
        rows = list(reader)
    assert len(rows) == len({r["key"] for r in rows}) == 8100
    with WIDTHS.open(encoding="utf-8-sig") as f:
        widths = {(r["model"], r["attribute"], r["seed"]): int(r["k_selected"])
                  for r in csv.DictReader(f)}
    cells = defaultdict(dict)
    plans = {m: [] for m in LAYERS}
    for r in rows:
        m, a, seed = r["model"], r["attribute"], r["seed"]
        assert set(r) == set(FIELDS) and all(r.values()), r["key"]
        assert int(r["layer"]) == LAYERS[m] and a in ATTRS and seed in ("0", "1", "2")
        assert int(r["k"]) == widths[m, a, seed] and r["target"] != r["original"]
        assert r["qid"] in ("0", "1", "2")
        cell = cells[m, a, seed, r["name"]]
        assert r["qid"] not in cell, r["key"]
        cell[r["qid"]] = (r["original"], r["target"])
        plans[m].append(r)
    assert all(len(c) == 3 and len(set(c.values())) == 1 for c in cells.values())
    for m, rs in plans.items():
        assert len(rs) == 2700
        for a in ATTRS:
            assert len({r["k"] for r in rs if r["attribute"] == a}) == 1
            for seed in ("0", "1", "2"):
                assert sum(r["attribute"] == a and r["seed"] == seed for r in rs) == 300
    return plans


def prompt(tok, r):
    start = lm.start(tok)
    pre = start + " " + r["name"]
    text = pre + "\nQ: " + r["question"] + " " + r["instruction"] + "\nA:"
    ids = tok.encode(text, add_special_tokens=False)
    prefix = tok.encode(pre, add_special_tokens=False)
    assert ids[:len(prefix)] == prefix and len(prefix) > len(tok.encode(start, add_special_tokens=False)), r["key"]
    return ids, len(prefix)


def batches(tok, rows):
    groups = defaultdict(list)
    for r in rows:
        ids, end = prompt(tok, r)
        # The original country questions were decoded one draw at a time.
        draw = r["seed"] if r["attribute"] == "country" else ""
        groups[draw, r["attribute"], len(ids), end].append((r, ids))
    for (_, a, _, end), group in sorted(groups.items()):
        for i in range(0, len(group), BATCH):
            yield a, end, group[i:i+BATCH]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def setup(m, rows):
    meta = load(RUNS / "lre_six_20261223/inputs" / (m + ".json"))
    ref = RUNS / meta["reference_file"]
    ind = RUNS / "industry_7/basis" / m
    attrs = dict.fromkeys(r["attribute"] for r in rows)
    paths = {a: (ind if a == "industry" else ref.parent) / (a + ".pt") for a in attrs}
    values = {a: meta["attrs"][a]["values"] for a in attrs if a != "industry"}
    if "industry" in attrs:
        values["industry"] = load(ind / "list.json")["attrs"]["industry"]["values"]
    for r in rows:
        v = values[r["attribute"]]
        assert r["target"] in v and r["original"] in v, r["key"]
    return paths, values


def coordinates(tok, model, layer, paths, values, widths):
    import torch
    dev = model.device

    def states(texts):
        result = []
        for i in range(0, len(texts), 64):
            seq = [tok.encode(lm.start(tok) + " " + n, add_special_tokens=False)
                   for n in texts[i:i + 64]]
            width = max(map(len, seq))
            ids = torch.tensor([x + [0] * (width - len(x)) for x in seq], device=dev)
            h = model.model(ids, output_hidden_states=True).hidden_states[layer]
            pos = torch.tensor([len(x) - 1 for x in seq], device=dev)
            result.append(h[torch.arange(len(seq), device=dev), pos].double())
            del h
        return torch.cat(result)

    names = [r["name"] for r in load(RUNS.parent / "configs/pantheon_unique_names.json")]
    lookup = {n: i for i, n in enumerate(names)}
    X = states(names)
    basis, coords = {}, {}
    for a in paths:
        k = widths[a]
        saved = torch.load(paths[a], map_location="cpu", weights_only=True)
        U = saved["dirs"][layer][:, :k].double().to(dev)
        assert U.shape[1] == k
        pp = saved["place"][layer][:, :k].double().to(dev)
        if pp.shape[1] < k:
            raw = X[[lookup[n] for n in saved["names"]]] @ U
            assert (raw[:, :pp.shape[1]] - pp).norm() / pp.norm() < .01
            pp = raw.half().double()
        pp = pp - pp.mean(0)
        h = states(values[a])
        cv = (h - h.mean(0)) @ U
        scale = pp.square().sum(1).mean().sqrt() / cv.square().sum(1).mean().sqrt()
        assert torch.isfinite(scale) and scale > 0
        basis[a], coords[a] = U, scale * cv
        print(a, "scale", float(scale), flush=True)
        del saved
    return basis, X.mean(0).float(), coords


def publish(path, data):
    # Publish immutable batches only after their full contents are on disk.
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    try:
        os.link(f.name, path)
    finally:
        os.unlink(f.name)


def fingerprint(m, rows, paths, values):
    h = hashlib.sha256(json.dumps([m, rows, values, lm.path_of(m)], sort_keys=True).encode())
    for p in (Path(__file__), Path(__file__).with_name("indirect_qa.py"), Path(lm.__file__),
              Path(__file__).resolve().parents[1] / "method/coordinates.py", WIDTHS,
              RUNS.parent / "configs/pantheon_unique_names.json", *paths.values()):
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def generate(m, rows, *, root=ROOT):
    import torch
    from experiments.indirect_qa import decode
    folder = root / (m + ".raw")
    folder.mkdir(exist_ok=True)
    with (folder / ".lock").open("a") as lock, torch.no_grad():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths, values = setup(m, rows)
        protocol = fingerprint(m, rows, paths, values)
        dest = root / (m + ".csv")
        manifest = folder / "protocol.json"
        if manifest.exists():
            assert load(manifest)["protocol"] == protocol, "Different plan or protocol"
        else:
            assert not dest.exists() and not list(folder.glob("*.json"))
            publish(manifest, json.dumps(dict(protocol=protocol, model=m, dtype="float32",
                                             limit=32, batch=BATCH)).encode())
        tok, model = lm.load(m, "float32")
        stops = set(lm.stops(tok, model)) | {i for i in range(len(tok)) if "\n" in tok.decode([i])}
        ks = {r["attribute"]: int(r["k"]) for r in rows}
        results = {}
        basis = None
        for index, (a, end, batch) in enumerate(batches(tok, rows)):
            file = folder / f"{index:04d}.json"
            if file.exists():
                payload = load(file)
            else:
                if basis is None:
                    basis, mu, coords = coordinates(tok, model, LAYERS[m], paths, values, ks)
                ids = torch.tensor([x for _, x in batch], device=model.device).repeat(2, 1)
                add = torch.stack([coords[a][values[a].index(r["target"])] for r, _ in batch])
                out = decode(model, ids, LAYERS[m], end, basis[a], mu, add, stops, limit=32)
                records = []
                for j, (r, x) in enumerate(batch):
                    item = dict(r, prompt_ids=x, name_end=end)
                    for cond, idx in (("before", j), ("after", j+len(batch))):
                        item[cond] = dict(ids=out[idx], text=tok.decode(out[idx], skip_special_tokens=True).strip())
                    records.append(item)
                payload = dict(protocol=protocol, rows=records)
                publish(file, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode())
            assert payload["protocol"] == protocol and len(payload["rows"]) == len(batch)
            for (r, ids), rec in zip(batch, payload["rows"]):
                assert all(rec[k] == v for k, v in r.items())
                assert ids == rec["prompt_ids"] and end == rec["name_end"]
                for cond in ("before", "after"):
                    answer = rec[cond]
                    assert len(answer["ids"]) <= 32 and stops.isdisjoint(answer["ids"])
                    assert tok.decode(answer["ids"], skip_special_tokens=True).strip() == answer["text"]
                results[r["key"]] = (rec["before"]["text"], rec["after"]["text"])
            print(m, len(results), "/", len(rows), flush=True)
        assert len(results) == len(rows)
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        writer.writerow(FIELDS + ["before_answer", "after_answer"])
        for r in rows:
            writer.writerow([r[k] for k in FIELDS] + list(results[r["key"]]))
        data = buf.getvalue().encode()
        if dest.exists():
            assert dest.read_bytes() == data, "Refusing to overwrite existing results"
        else:
            publish(dest, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", *LAYERS])
    action = parser.parse_args().action
    plans = read_plan()
    if action == "check":
        from transformers import AutoTokenizer
        for m, rows in plans.items():
            tok = AutoTokenizer.from_pretrained(lm.path_of(m), local_files_only=True)
            count = sum(len(b) for _, _, b in batches(tok, rows))
            print(m, count, "prompts verified", flush=True)
    else:
        generate(action, plans[action])


if __name__ == "__main__":
    main()
