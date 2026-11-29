"""Paired IFEval comparison: per-prompt scores of each model (strict and loose prompt-level accuracy, and the number of
instructions followed) from the evaluation harness's sample files, and a paired bootstrap over the 541 prompts of the
difference from a reference model.

  python scripts/ifeval_paired.py --ref orig_e4b --out results/ifeval/paired_e4b.json \
      orig_e4b=PATH/samples_ifeval_*.jsonl qat_e4b=PATH/samples_ifeval_*.jsonl
  python scripts/ifeval_paired.py --ref orig1b --items results/ifeval/paired.json   (recompute from stored items)
"""
import argparse
import json
import random


def items_from_samples(path: str) -> dict:
    out = {}
    for line in open(path):
        d = json.loads(line)
        s, l = d["prompt_level_strict_acc"], d["prompt_level_loose_acc"]
        out[str(d["doc_id"])] = [int(s), int(l), int(sum(d["inst_level_strict_acc"])), int(sum(d["inst_level_loose_acc"]))]
    return out


def paired(items: dict, ref: str, b: int = 2000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    res = {}
    for name in items:
        if name == ref:
            continue
        docs = sorted(set(items[name]) & set(items[ref]), key=int)
        for col, label in ((0, "prompt_strict"), (1, "prompt_loose")):
            d = [items[name][k][col] - items[ref][k][col] for k in docs]
            boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(b))
            res[f"{name}_vs_{ref}_{label}"] = {
                "diff": sum(d) / len(d), "ci": [boots[int(0.025 * b)], boots[int(0.975 * b) - 1]], "n": len(d)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--items", help="a paired file whose stored per-prompt items are recomputed")
    ap.add_argument("--out")
    ap.add_argument("samples", nargs="*", help="name=path of a samples_ifeval jsonl")
    a = ap.parse_args()
    items = json.load(open(a.items))["items"] if a.items else {}
    for spec in a.samples:
        name, path = spec.split("=", 1)
        items[name] = items_from_samples(path)
    res = paired(items, a.ref)
    acc = {n: {"prompt_strict": sum(v[0] for v in it.values()) / len(it), "prompt_loose": sum(v[1] for v in it.values()) / len(it)}
           for n, it in items.items()}
    print(json.dumps({"acc": acc, "paired": res}, indent=1))
    if a.out:
        json.dump({"items": items, "acc": acc} | res, open(a.out, "w"))


if __name__ == "__main__":
    main()
