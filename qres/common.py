"""Model loading, evaluation text and output helpers shared by the evaluation harnesses."""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = torch.bfloat16 if DEV == "cuda" else torch.float32
MODEL = os.environ.get("QRES_MODEL", "Qwen/Qwen3-0.6B-Base")


def auto_class():
    """The transformers class models are loaded with: causal LM, or, for natively multimodal checkpoints used on text
    alone (Qwen3.5, Gemma 4), image-text-to-text."""
    if os.environ.get("QRES_AUTO_CLASS") == "image-text-to-text":
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM


def load_model(path: str = MODEL, dtype=torch.float32):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    Auto = auto_class()
    # device_map loads the weights straight onto the GPU: a full fp32 copy of a 7B model in CPU memory first would
    # not fit on the 32 GB single-GPU machines
    try:
        model = Auto.from_pretrained(path, dtype=dtype, attn_implementation="sdpa", device_map=DEV)
    except TypeError:
        model = Auto.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa").to(DEV)
    except ValueError as e:
        # a sub-model without SDPA (Gemma 4's audio tower): let transformers choose per sub-model, which still gives
        # the language model SDPA
        if "sdpa" not in str(e).lower() and "attn_implementation" not in str(e):
            raise
        model = Auto.from_pretrained(path, dtype=dtype, device_map=DEV)
    model.config.use_cache = False
    attn = getattr(model.config.get_text_config(), "_attn_implementation", None)
    if attn != "sdpa":
        print(f"language model attention: {attn}", flush=True)
    return model, tok


def seed_all(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------- batching


# ------------------------------------------------------------ fine-tuning


# -------------------------------------------------------------- general text
def general_text(tok, n_seqs, seq_len, split="train", seed=0):
    """Packed FineWeb-Edu sequences (train/calibration) or WikiText-2 test (eval)."""
    from datasets import load_dataset
    if split == "wikitext":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
        ids = tok(text, add_special_tokens=False)["input_ids"]
    else:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        skip = {"train": 0, "calib": 200_000, "heldout": 400_000}[split] + seed * 50_000
        ids = []
        need = n_seqs * seq_len
        for i, r in enumerate(ds.skip(skip)):
            ids.extend(tok(r["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
            if len(ids) >= need:
                break
    bos = tok.bos_token_id
    if bos is None:
        n = min(n_seqs, len(ids) // seq_len)
        return torch.tensor(ids[:n * seq_len]).view(n, seq_len)
    # Models such as Gemma expect a BOS token at the start of every window.
    body = seq_len - 1
    n = min(n_seqs, len(ids) // body)
    x = torch.tensor(ids[:n * body]).view(n, body)
    return torch.cat([torch.full((n, 1), bos, dtype=x.dtype), x], 1)


def chat_text(tok, n_seqs, seq_len, split="train", seed=0):
    """Packed conversations in the model's own chat template (UltraChat 200k: train_sft for training, test_sft for
    evaluation), so that the special tokens and turn structure an instruction-tuned model sees in use are present."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft" if split == "train" else "test_sft",
                      streaming=True)
    ids, need = [], n_seqs * seq_len
    for r in ds.skip(seed * 20_000 if split == "train" else 0):
        text = tok.apply_chat_template(r["messages"], tokenize=False)
        ids.extend(tok(text, add_special_tokens=False)["input_ids"])
        if len(ids) >= need:
            break
    bos = tok.bos_token_id
    if bos is None:
        n = min(n_seqs, len(ids) // seq_len)
        return torch.tensor(ids[:n * seq_len]).view(n, seq_len)
    body = seq_len - 1
    n = min(n_seqs, len(ids) // body)
    x = torch.tensor(ids[:n * body]).view(n, body)
    return torch.cat([torch.full((n, 1), bos, dtype=x.dtype), x], 1)


@torch.no_grad()
def perplexity(model, seqs, bs=8, cache=True):
    model.eval()
    tot, cnt = 0.0, 0
    for b in range(0, seqs.shape[0], bs):
        x = seqs[b:b + bs].to(DEV)
        with torch.autocast(DEV, dtype=AMP, enabled=DEV == "cuda", cache_enabled=cache):
            logits = model(input_ids=x).logits[:, :-1].float()
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")
        tot += nll.item()
        cnt += x[:, 1:].numel()
    return math.exp(tot / cnt)


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


class Timer:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return round(time.time() - self.t, 1)
