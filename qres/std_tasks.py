"""Standard-protocol multiple-choice evaluation with lm-evaluation-harness, for an unquantized checkpoint or for the
weights of a llama.cpp export (dequantized from the GGUF file by transformers).

Settings follow the Open LLM Leaderboard (v1): MMLU 5-shot (accuracy), ARC-Challenge 25-shot (normalized accuracy)
and HellaSwag 10-shot (normalized accuracy). Per-item correctness is kept, ordered by document, so that paired
differences between two checkpoints can be bootstrapped over the same questions.

  python -m qres.std_tasks --model DIR_OR_GGUF --name NAME --fmt BF16 --tokenizer Qwen/Qwen3-8B-Base --tag std/r6
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .common import dump

OUT = os.environ.get("QRES_OUT", "results")
TASKS = {"mmlu": (5, "acc"), "arc_challenge": (25, "acc_norm"), "hellaswag": (10, "acc_norm")}


def items_of(samples: dict, metric: str) -> dict:
    """Per-item correctness for every (sub)task in lm-eval's logged samples, as a 0/1 string ordered by doc_id."""
    out = {}
    for sub, rows in samples.items():
        rows = sorted(rows, key=lambda r: r["doc_id"])
        out[sub] = "".join("1" if float(r[metric]) > 0.5 else "0" for r in rows)
    return out


def run(a):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    path = Path(a.model)
    kw = dict(tokenizer=a.tokenizer, dtype="bfloat16", batch_size=a.batch_size, max_length=a.max_length)
    if path.suffix == ".gguf":
        kw.update(pretrained=str(path.parent), gguf_file=path.name)
    else:
        kw.update(pretrained=str(path))
    out_path = Path(f"{OUT}/{a.tag}.json")
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    key = f"{a.name}/{a.fmt}"
    todo = [t for t in a.tasks if t not in res.get(key, {})]
    if not todo:
        return
    lm = HFLM(**kw)
    for task in todo:
        shots, metric = TASKS[task]
        r = lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=shots, log_samples=True,
                                    random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                                    fewshot_random_seed=1234)
        items = items_of(r["samples"], metric)
        n = sum(len(v) for v in items.values())
        correct = sum(v.count("1") for v in items.values())
        res.setdefault(key, {})[task] = {
            "acc": 100.0 * correct / n, "n": n, "metric": metric, "shots": shots, "items": items,
            "lm_eval_version": lm_eval.__version__ if hasattr(lm_eval, "__version__") else "0.4.9",
            "model": str(path), "dtype": "bfloat16"}
        print(key, task, round(res[key][task]["acc"], 2), n, flush=True)
        dump(str(out_path), res)
    print("DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint directory, or a .gguf file to dequantize")
    ap.add_argument("--name", required=True)
    ap.add_argument("--fmt", default="BF16")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--batch_size", default="auto")
    ap.add_argument("--max_length", type=int, default=4096)
    ap.add_argument("--tag", required=True)
    run(ap.parse_args())
