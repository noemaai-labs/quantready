"""Why does bitsandbytes double quantization fail on a checkpoint whose plain 4-bit quantization works?

bitsandbytes stores one fp32 scale (the absolute maximum) per block of 64 weights. With double quantization the
scales of a whole tensor are compressed: their mean is subtracted (one scalar per tensor), and the centred scales are
quantized to 8 bits with the signed dynamic map in blocks of 256, each block with its own fp32 maximum. A scale far
below the tensor's mean is then stored as a small difference between two large numbers, with an absolute error set
by the block's largest centred value, and can come back with a large relative error, or even negative.

For each checkpoint this script
  1. verifies that the 4-bit codes are identical with and without double quantization (only the scales differ),
     and that a direct re-implementation of the documented scale compression reproduces the library's scales;
  2. measures, tensor by tensor, how far the double-quantized scales are from the plain ones and how much weight
     error that adds, together with the spread of the plain scales that the mechanism above depends on;
  3. scores the model against the original (KL on the held-out text used for every library result) under: the
     library path through transformers (as in real_exporters), the same weights dequantized directly (which
     separates the algorithm from the integration), plain scales, and two variants of the compression that differ
     only in the offset (none, or one per block of 256 instead of one per tensor), plus double quantization with
     only the worst tensors given their plain scales.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os

import torch
import torch.nn.functional as Fn

from .common import AMP, DEV, Timer, auto_class, dump, general_text, load_model

OUT = os.environ.get("QRES_OUT", "results")


def linears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not n.endswith("lm_head")]


def compress(absmax: torch.Tensor, code: torch.Tensor, offset: str, block: int = 256) -> torch.Tensor:
    """Re-implementation of bitsandbytes' scale compression: subtract an offset, quantize blockwise to the nearest
    value of the 8-bit dynamic map scaled by each block's absolute maximum, and add the offset back."""
    a = absmax.float().flatten()
    n = a.numel()
    pad = (-n) % block
    if offset == "tensor":
        off = a.mean()
        c = a - off
    elif offset == "none":
        off = torch.zeros((), device=a.device)
        c = a
    elif offset == "block":
        ab = Fn.pad(a, (0, pad), value=float("nan")).view(-1, block)
        off = torch.nanmean(ab, 1, keepdim=True)
        c = (ab - off).flatten()[:n]
        off = off.expand(-1, block).flatten()[:n]
    else:
        raise ValueError(offset)
    cb = Fn.pad(c, (0, pad)).view(-1, block)
    m = cb.abs().amax(1, keepdim=True).clamp_min(1e-30)
    x = (cb / m).flatten()[:n]
    cs, _ = torch.sort(code.float().to(a.device))
    i = torch.searchsorted(cs, x.contiguous()).clamp(1, cs.numel() - 1)
    lo, hi = cs[i - 1], cs[i]
    q = torch.where((x - lo).abs() <= (hi - x).abs(), lo, hi)
    rec = (q.view(-1)[:n] * Fn.pad(m.expand(-1, block).flatten(), (0, 0))[:n])
    return (rec + off).view(absmax.shape)


def dequant_with_scales(codes, state, absmax: torch.Tensor):
    """Dequantize 4-bit codes with the given fp32 block scales (all else from the library's quant state)."""
    import bitsandbytes.functional as F
    s = F.QuantState(absmax=absmax.float().contiguous(), shape=state.shape, code=state.code, blocksize=state.blocksize,
                     quant_type=state.quant_type, dtype=state.dtype)
    return F.dequantize_4bit(codes, s)


def scale_stats(a0: torch.Tensor, a1: torch.Tensor) -> dict:
    r = a1.float() / a0.float()
    a0f = a0.float()
    q = torch.quantile(a0f.flatten()[:: max(1, a0f.numel() // 1_000_000)], torch.tensor([0.001, 0.5, 0.999],
                                                                                         device=a0f.device))
    return {"blocks": a0.numel(), "absmax_min": a0f.min().item(), "absmax_p001": q[0].item(),
            "absmax_median": q[1].item(), "absmax_p999": q[2].item(), "absmax_max": a0f.max().item(),
            "absmax_mean": a0f.mean().item(),
            "frac_rel_err_gt_10pct": ((r - 1).abs() > 0.1).float().mean().item(),
            "frac_rel_err_gt_50pct": ((r - 1).abs() > 0.5).float().mean().item(),
            "frac_nonpositive": (a1 <= 0).float().mean().item(),
            "median_abs_rel_err": (r - 1).abs().median().item(), "max_abs_rel_err": (r - 1).abs().max().item()}


@torch.no_grad()
def run(a):
    import bitsandbytes.functional as F
    timer = Timer()
    ref, tok = load_model(a.base, dtype=torch.bfloat16)
    held = general_text(tok, 24, 512, "heldout")
    bs = 4
    with torch.autocast(DEV, dtype=AMP):
        t_logp = [Fn.log_softmax(ref(input_ids=held[b:b + bs].to(DEV)).logits.float(), -1).to(torch.bfloat16).cpu()
                  for b in range(0, held.shape[0], bs)]
    del ref
    gc.collect()
    torch.cuda.empty_cache()

    def kl(model):
        model.eval()
        seq = []
        for i, b in enumerate(range(0, held.shape[0], bs)):
            with torch.autocast(DEV, dtype=AMP):
                lp = Fn.log_softmax(model(input_ids=held[b:b + bs].to(DEV)).logits.float(), -1)
            lt = t_logp[i].to(DEV).float()
            seq += (lt.exp() * (lt - lp)).sum(-1).mean(-1).tolist()
        return {"kl": sum(seq) / len(seq), "kl_seq": [round(x, 7) for x in seq]}

    code = F.create_dynamic_map(signed=True).to(DEV)
    for name, path in zip(a.names, a.ckpts):
        out = f"{OUT}/{a.tag}/{name}.json"
        res = {"ckpt": path}
        # 1. the library path, as in real_exporters
        from transformers import BitsAndBytesConfig
        for qt in a.types:
            for dq in (False, True):
                cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=qt, bnb_4bit_use_double_quant=dq,
                                         bnb_4bit_compute_dtype=torch.bfloat16)
                m = auto_class().from_pretrained(path, quantization_config=cfg, dtype=torch.bfloat16, device_map={"": 0})
                res[f"library {qt}{' double-quant' if dq else ''}"] = kl(m)
                print(name, qt, dq, res[f"library {qt}{' double-quant' if dq else ''}"]["kl"], timer(), flush=True)
                del m
                gc.collect()
                torch.cuda.empty_cache()
        model, _ = load_model(path, dtype=torch.bfloat16)
        res["dtype_on_disk"] = str(getattr(model.config, "torch_dtype", None))
        res["unquantized"] = kl(model)
        lin = linears(model)
        orig = {n: m.weight.data.clone().cpu() for n, m in lin}
        for qt in a.types:
            per_tensor, variants = {}, {k: {} for k in ("direct double-quant", "plain scales", "offset none",
                                                         "offset per block")}
            codes_equal, lib_vs_reimpl = True, 0.0
            for n, m in lin:
                W = orig[n].to(DEV)
                c0, s0 = F.quantize_4bit(W, blocksize=64, quant_type=qt, compress_statistics=False)
                c1, s1 = F.quantize_4bit(W, blocksize=64, quant_type=qt, compress_statistics=True)
                codes_equal &= bool(torch.equal(c0, c1))
                a0 = s0.absmax.float()
                a1 = (F.dequantize_blockwise(s1.absmax, s1.state2) + s1.offset).float()
                re_t = compress(a0, code, "tensor")
                lib_vs_reimpl = max(lib_vs_reimpl, ((re_t - a1).abs() / a0.clamp_min(1e-30)).max().item())
                W0 = F.dequantize_4bit(c0, s0)
                W1 = F.dequantize_4bit(c1, s1)
                Wn = dequant_with_scales(c0, s0, compress(a0, code, "none"))
                Wb = dequant_with_scales(c0, s0, compress(a0, code, "block"))
                nw = W.float().norm().item()
                st = scale_stats(a0, a1) | {
                    "offset": float(s1.offset), "offset_over_min": float(s1.offset) / max(a0.min().item(), 1e-30),
                    "rel_err_plain": (W0.float() - W.float()).norm().item() / nw,
                    "rel_err_dq": (W1.float() - W.float()).norm().item() / nw,
                    "rel_err_offset_none": (Wn.float() - W.float()).norm().item() / nw,
                    "rel_err_offset_block": (Wb.float() - W.float()).norm().item() / nw}
                per_tensor[n] = st
                variants["direct double-quant"][n] = W1.cpu()
                variants["plain scales"][n] = W0.cpu()
                variants["offset none"][n] = Wn.cpu()
                variants["offset per block"][n] = Wb.cpu()
                del W, W0, W1, Wn, Wb, c0, c1, s0, s1, a0, a1, re_t
            torch.cuda.empty_cache()
            worst = sorted(per_tensor, key=lambda n: per_tensor[n]["rel_err_dq"] / max(per_tensor[n]["rel_err_plain"],
                                                                                        1e-12), reverse=True)
            block = {"codes_identical_with_and_without_dq": codes_equal,
                     "max_rel_diff_library_vs_reimplementation": lib_vs_reimpl, "tensors": per_tensor,
                     "worst": worst[:20]}
            # 3. model-level KL for each set of weights
            for vname, ws in variants.items():
                for n, m in lin:
                    m.weight.data.copy_(ws[n].to(DEV))
                block[vname] = kl(model)
                print(name, qt, vname, block[vname]["kl"], timer(), flush=True)
            for k in a.fix_counts:  # double quantization except for the k worst tensors, which keep plain scales
                fixed = set(worst[:k])
                for n, m in lin:
                    m.weight.data.copy_((variants["plain scales"] if n in fixed else variants["direct double-quant"])[n]
                                        .to(DEV))
                block[f"double-quant, {k} worst tensors with plain scales"] = kl(model)
                print(name, qt, "fix", k, block[f"double-quant, {k} worst tensors with plain scales"]["kl"], flush=True)
            for n, m in lin:
                m.weight.data.copy_(orig[n].to(DEV))
            res[qt] = block
            del variants
            gc.collect()
            dump(out, res)
        del model, orig
        gc.collect()
        torch.cuda.empty_cache()
        dump(out, res)
    print("DONE", timer())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--types", nargs="+", default=["nf4", "fp4"])
    ap.add_argument("--fix_counts", nargs="*", type=int, default=[1, 5, 20])
    ap.add_argument("--tag", required=True)
    run(ap.parse_args())
