"""KL divergence from the original model on conversations in its own chat template, for unquantized checkpoints and for
llama.cpp exports (dequantized from the GGUF file by transformers), with per-sequence values for paired intervals.

llama-perplexity tokenizes its text without parsing special tokens, so a chat-formatted text file would not reach the
model as it does in use; this script tokenizes with the chat template's special tokens intact.

  python -m qres.chat_kl --base google/gemma-3-1b-it --models DIR_OR_GGUF ... --names A ... --tag chatkl/r10c
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import AMP, DEV, auto_class, chat_text, dump

OUT = os.environ.get("QRES_OUT", "results")


def load(path: str):
    p = Path(path)
    kw = dict(dtype=torch.bfloat16, device_map=DEV)
    if p.suffix == ".gguf":
        return auto_class().from_pretrained(str(p.parent), gguf_file=p.name, **kw)
    return auto_class().from_pretrained(path, **kw)


@torch.no_grad()
def logps(model, xs, bs):
    out = []
    for b in range(0, xs.shape[0], bs):
        with torch.autocast(DEV, dtype=AMP):
            out.append(F.log_softmax(model(input_ids=xs[b:b + bs].to(DEV)).logits.float(), -1).to(torch.bfloat16).cpu())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base)
    xs = chat_text(tok, a.n, a.seq, "test")
    base = load(a.base)
    ref = logps(base, xs, a.bs)
    del base
    torch.cuda.empty_cache()
    out_path = f"{OUT}/{a.tag}.json"
    res = json.loads(open(out_path).read()) if os.path.exists(out_path) else {}
    for name, path in zip(a.names, a.models):
        m = load(path)
        seq = []
        for i, lp in enumerate(logps(m, xs, a.bs)):
            t = ref[i].float()
            seq += (t.exp() * (t - lp.float())).sum(-1).mean(-1).tolist()
        res[name] = {"kl": sum(seq) / len(seq), "kl_seq": [round(v, 7) for v in seq], "model": path,
                     "n": a.n, "seq": a.seq, "text": "ultrachat_200k test_sft, chat template"}
        print(name, round(res[name]["kl"], 5), flush=True)
        dump(out_path, res)
        del m
        torch.cuda.empty_cache()
    print("DONE")


if __name__ == "__main__":
    main()
