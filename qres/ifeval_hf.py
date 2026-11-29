"""IFEval of unquantized checkpoints through transformers (lm-evaluation-harness, chat template applied, bf16), with
the per-prompt scores stored next to the harness output for paired comparisons (scripts/ifeval_paired.py)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .common import dump
from .ifeval_gguf import items_from_samples, results_of
from .llama_eval import PY, sh

OUT = os.environ.get("QRES_OUT", "results")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    a = ap.parse_args()
    for name, model in zip(a.names, a.models):
        out_dir = Path(f"{OUT}/ifeval/{name}_bf16")
        sh(f"{PY} -m lm_eval --model hf --model_args pretrained={model},dtype=bfloat16 --tasks ifeval "
           f"--apply_chat_template --batch_size {a.batch_size} --output_path {out_dir} --log_samples",
           Path(f"{OUT}/ifeval/{name}_bf16.log"))
        samples = sorted(out_dir.rglob("samples_ifeval_*.jsonl"))[-1]
        r = results_of(out_dir) | {"model": model, "items": items_from_samples(samples)}
        dump(f"{OUT}/ifeval/{name}_bf16_items.json", r)
        print(name, {k: v for k, v in r.items() if k != "items"}, flush=True)
    print("DONE")
