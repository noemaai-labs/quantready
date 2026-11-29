"""Score checkpoints after quantization by the real libraries people load models with.

  bitsandbytes  transformers' BitsAndBytesConfig, NF4 and FP4 (blocks of 64), with and without
                double quantization of the block scales; lm_head stays in 16 bits, as in transformers
  HQQ           half-quadratic quantization (data-free, optimised scales and zeros), 4 and 3 bits,
                groups of 64, with the hqq library's own quantizer on every linear layer but the head
  MLX           mlx.core.quantize / dequantize (affine, groups of 64) on every linear layer and the
                embedding, as mlx_lm.convert does, at 4 and 3 bits; the dequantized weights are loaded
                back into PyTorch for evaluation (MLX itself runs on CPU here)

Each result is token KL to the original model on held-out FineWeb-Edu plus WikiText-2 perplexity,
the same metrics as p2_formats.
"""
from __future__ import annotations

import argparse
import gc
import json
import os

import torch
import torch.nn.functional as F

from .common import AMP, DEV, Timer, auto_class, dump, general_text, load_model, perplexity

OUT = os.environ.get("QRES_OUT", "results")


def mlx_dequant(W: torch.Tensor, bits: int, g: int) -> torch.Tensor:
    import mlx.core as mx
    import numpy as np
    w = mx.array(W.float().cpu().numpy()).astype(mx.bfloat16)  # mlx_lm quantizes a bf16 checkpoint in bf16
    q, s, b = mx.quantize(w, group_size=g, bits=bits)
    d = mx.dequantize(q, s, b, group_size=g, bits=bits).astype(mx.float32)
    return torch.from_numpy(np.array(d)).to(W.dtype)


@torch.no_grad()
def mlx_quantize_model(model, bits: int, g: int = 64):
    """mlx_lm.convert's default predicate: every Linear and Embedding whose input dim divides the group size."""
    n = 0
    for name, m in model.named_modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)) and m.weight.shape[-1] % g == 0:
            if getattr(model.config, "tie_word_embeddings", False) and name.endswith("lm_head"):
                continue  # tied to the embedding, which is quantized once
            m.weight.copy_(mlx_dequant(m.weight.data, bits, g).to(m.weight.device))
            n += 1
    return n


@torch.no_grad()
def hqq_quantize_model(model, bits: int, g: int = 64):
    """HQQ's own quantizer (hqq.core.quantize) with its default settings for every linear layer except the
    output head, as transformers' HqqConfig applied it; weights are quantized in fp16 and dequantized back.
    (transformers 5 no longer exposes HqqConfig, so the library is called directly.)"""
    import inspect
    from hqq.core.quantize import BaseQuantizeConfig, Quantizer
    params = BaseQuantizeConfig(nbits=bits, group_size=g)["weight_quant_params"]
    allowed = inspect.signature(Quantizer.quantize).parameters
    params = {k: v for k, v in params.items() if k in allowed}
    n = 0
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and not name.endswith("lm_head"):
            W = m.weight.data.to(DEV, torch.float16)
            Wq, meta = Quantizer.quantize(W, device=DEV, compute_dtype=torch.float16, bitpack=False, **params)
            m.weight.copy_(Quantizer.dequantize(Wq, meta).reshape(W.shape).to(m.weight.dtype))
            n += 1
    return n


def run(a):
    timer = Timer()
    ref, tok = load_model(a.base, dtype=torch.bfloat16)
    wiki = general_text(tok, 40, 512, "wikitext")
    held = general_text(tok, 24, 512, "heldout")
    bs = a.bs
    with torch.no_grad(), torch.autocast(DEV, dtype=AMP):
        t_logp = [F.log_softmax(ref(input_ids=held[b:b + bs].to(DEV)).logits.float(), -1).to(torch.bfloat16).cpu()
                  for b in range(0, held.shape[0], bs)]
    del ref
    gc.collect()
    torch.cuda.empty_cache()

    s_logp = None  # the unquantized checkpoint's own log-probabilities, for the self error S_f

    @torch.no_grad()
    def ev(model):
        """KL to the original (E_f) and to the checkpoint's own unquantized model (S_f), with per-sequence values
        so that paired bootstrap intervals can be computed over the 24 held-out sequences."""
        model.eval()
        seq, seq_self, seq_ear = [], [], []
        for i, b in enumerate(range(0, held.shape[0], bs)):
            # no autocast weight cache: an fp32 8B model plus a cached bf16 copy of every weight exceeds a 48 GB GPU;
            # the numbers are identical, each weight is cast the same way, just not kept
            with torch.autocast(DEV, dtype=AMP, cache_enabled=False):
                lp = F.log_softmax(model(input_ids=held[b:b + bs].to(DEV)).logits.float(), -1)
            lt = t_logp[i].to(DEV).float()
            seq += (lt.exp() * (lt - lp)).sum(-1).mean(-1).tolist()
            # expected acceptance rate over the full vocabulary, sum_v min(p, q) = 1 - TV(p, q)
            seq_ear += torch.minimum(lt.exp(), lp.exp()).sum(-1).mean(-1).tolist()
            if s_logp is not None:
                ls = s_logp[i].to(DEV).float()
                seq_self += (ls.exp() * (ls - lp)).sum(-1).mean(-1).tolist()
                del ls
            del lp, lt
        r = {"wiki_ppl": perplexity(model, wiki, bs=bs, cache=False), "kl": sum(seq) / len(seq), "kl_seq": [round(x, 7) for x in seq],
             "ear": sum(seq_ear) / len(seq_ear), "ear_seq": [round(x, 7) for x in seq_ear]}
        if seq_self:
            r |= {"kl_self": sum(seq_self) / len(seq_self), "kl_self_seq": [round(x, 7) for x in seq_self]}
        return r

    for name, path in zip(a.names, a.ckpts):
        out = f"{OUT}/{a.tag}/{name}.json"
        res = json.loads(open(out).read()) if os.path.exists(out) else {}
        s_logp = None
        own, _ = load_model(path, dtype=torch.bfloat16)
        with torch.no_grad(), torch.autocast(DEV, dtype=AMP):
            s_logp = [F.log_softmax(own(input_ids=held[b:b + bs].to(DEV)).logits.float(), -1).to(torch.bfloat16).cpu()
                      for b in range(0, held.shape[0], bs)]
        del own
        gc.collect()
        torch.cuda.empty_cache()
        if "bnb" in a.libs:
            from transformers import BitsAndBytesConfig
            for qt in ("nf4", "fp4"):
                for dq in (False, True):
                    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=qt, bnb_4bit_use_double_quant=dq,
                                             bnb_4bit_compute_dtype=torch.bfloat16)
                    m = auto_class().from_pretrained(path, quantization_config=cfg, dtype=torch.bfloat16,
                                                     device_map={"": 0})
                    key = f"bitsandbytes {qt}{' double-quant' if dq else ''}"
                    res[key] = ev(m)
                    print(name, key, res[key], timer(), flush=True)
                    del m
                    gc.collect()
                    torch.cuda.empty_cache()
        if "hqq" in a.libs:  # data-free, optimisation-based (half-quadratic) quantizer from the hqq library
            for bits in (4, 3):
                m, _ = load_model(path, dtype=torch.float32)
                n = hqq_quantize_model(m, bits)
                key = f"hqq {bits}-bit g64"
                res[key] = ev(m) | {"layers": n}
                print(name, key, res[key], timer(), flush=True)
                del m
                gc.collect()
                torch.cuda.empty_cache()
        if "mlx" in a.libs:
            for bits in (4, 3):
                m, _ = load_model(path, dtype=torch.float32)
                if bits == 4:
                    res["fp"] = ev(m)
                n = mlx_quantize_model(m, bits)
                key = f"mlx affine {bits}-bit g64"
                res[key] = ev(m) | {"layers": n}
                print(name, key, res[key], timer(), flush=True)
                del m
                gc.collect()
                torch.cuda.empty_cache()
        dump(out, res)
    print("DONE", timer())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="reference model: the original, unprepared checkpoint")
    ap.add_argument("--ckpts", nargs="+", required=True, help="hub ids or paths (use the base id for the original)")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--libs", nargs="+", default=["bnb", "mlx", "hqq"], choices=["bnb", "mlx", "hqq"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=4)
    run(ap.parse_args())
