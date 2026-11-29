"""Rebuild a Noema QuantReady checkpoint from its original model and its per-channel scales, and check it.

A QuantReady checkpoint is its original model with per-channel rescalings folded into the weights. Each rescaling
multiplies some weight rows or columns by a factor s and divides whatever reads them, or the normalization in front
of them, by the same s, so the network computes the original function in exact arithmetic. A factor file in
factors/ holds, for every decoder layer, the scales of each rescaling family:

  mlp/<layer>        the hidden channels of the gated MLP: rows of up_proj times s, columns of down_proj divided by s
  norm_mlp/<layer>   the norm in front of the MLP: columns of gate_proj and up_proj times s, the norm's scale over s
  norm_attn/<layer>  the norm in front of attention: columns of every projection that reads it times s, the norm's
                     scale over s (q, k and v, or the input projections of a linear-attention layer)
  vo/<layer>         the value channels: rows of v_proj times s, columns of o_proj divided by s (query heads that
                     share a value head share its scales)

Norms that multiply by (1 + weight), as Gemma's do, are rescaled as (1 + weight) / s - 1. The fold runs in fp32 on the
original weights in the order the evaluated checkpoint was folded (rows, then columns, then divided columns), and the
result is cast to bf16 as the released weights were.

  python -m qres.rebuild --factors factors/Qwen3.5-2B-Base-QuantReady.npz --out DIR
      writes the rebuilt checkpoint (bf16 safetensors, tokenizer) to DIR
  ... --compare
      also downloads the published release named in the factor file and compares every tensor with the rebuilt one
  ... --check
      also reports the KL divergence of the rebuilt model from the original on held-out FineWeb-Edu text in fp32,
      which should sit at the level of floating-point noise (this holds two fp32 copies of the model in memory)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

FAMILIES = ("mlp", "norm_mlp", "norm_attn", "vo")


def load_factors(path: str) -> dict:
    """{"meta": {...}, "scales": {family: {layer: float32 tensor}}} from a factor file."""
    import numpy as np
    z = np.load(path)
    meta = json.loads(str(z["__meta__"]))
    scales: dict = {}
    for k in z.files:
        if k == "__meta__":
            continue
        fam, layer = k.split("/")
        scales.setdefault(fam, {})[int(layer)] = torch.from_numpy(z[k].astype(np.float32))
    return {"meta": meta, "scales": scales}


def decoder_layers(model):
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    return model.get_decoder().layers


@torch.no_grad()
def offset_norm(norm) -> bool:
    """Whether a norm multiplies by (1 + weight) rather than by weight: with the weight set to zero, a plain RMSNorm
    outputs zeros and an offset one does not."""
    w = norm.weight
    saved = w.detach().clone()
    try:
        w.zero_()
        x = torch.randn(2, w.shape[0], device=w.device, dtype=w.dtype)
        return bool(norm(x).abs().max() > 0)
    except Exception:
        return "gemma" in type(norm).__name__.lower()
    finally:
        w.copy_(saved)


def _gated_mlp(layer):
    mlp = getattr(layer, "mlp", None)
    ok = mlp is not None and all(hasattr(mlp, n) for n in ("gate_proj", "up_proj", "down_proj"))
    return mlp if ok else None


@torch.no_grad()
def fold(model, scales: dict) -> dict:
    """Fold the scales into the model's weights in place. Returns the number of layers each family touched."""
    cfg = model.config.get_text_config()
    plan: dict = {}  # module -> {"row": s, "col": s, "col_inv": s, "index": idx}
    norms = []       # (norm module, s)
    used = {f: 0 for f in FAMILIES}

    def want(mod, **kw):
        plan.setdefault(mod, {}).update(kw)

    for li, layer in enumerate(decoder_layers(model)):
        mlp = _gated_mlp(layer)
        s = scales.get("norm_mlp", {}).get(li)
        if s is not None:
            pre = getattr(layer, "pre_feedforward_layernorm", None) or getattr(layer, "post_attention_layernorm", None)
            if mlp is None or pre is None or getattr(pre, "weight", None) is None:
                raise SystemExit(f"layer {li}: norm_mlp scales but no gated MLP with a norm in front of it")
            want(mlp.gate_proj, col=s)
            want(mlp.up_proj, col=s)
            norms.append((pre, s))
            used["norm_mlp"] += 1
        s = scales.get("mlp", {}).get(li)
        if s is not None:
            if mlp is None:
                raise SystemExit(f"layer {li}: mlp scales but no gated MLP")
            want(mlp.up_proj, row=s)
            want(mlp.down_proj, col_inv=s)
            used["mlp"] += 1
        att = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None)
        s = scales.get("norm_attn", {}).get(li)
        if s is not None:
            readers = [getattr(att, n) for n in ("q_proj", "k_proj", "v_proj") if hasattr(att, n)] or \
                      [m for n, m in att.named_children() if n.startswith("in_proj") and isinstance(m, torch.nn.Linear)]
            pre = getattr(layer, "input_layernorm", None)
            if not readers or pre is None or getattr(pre, "weight", None) is None:
                raise SystemExit(f"layer {li}: norm_attn scales but no attention input norm and projections")
            for lin in readers:
                want(lin, col=s)
            norms.append((pre, s))
            used["norm_attn"] += 1
        s = scales.get("vo", {}).get(li)
        if s is not None:
            hd = getattr(att, "head_dim", None) or getattr(cfg, "head_dim", None) or \
                cfg.hidden_size // cfg.num_attention_heads
            q_in = att.o_proj.weight.shape[1]
            group = (q_in // hd) // (att.v_proj.weight.shape[0] // hd)
            c = torch.arange(q_in)
            want(att.v_proj, row=s)
            want(att.o_proj, col_inv=s, index=((c // hd) // group) * hd + c % hd)
            used["vo"] += 1
    for fam, per_layer in scales.items():
        if len(per_layer) != used.get(fam, 0):
            raise SystemExit(f"{fam}: {len(per_layer)} scale vectors in the file, {used.get(fam, 0)} layers on this model")

    for mod, kw in plan.items():
        W = mod.weight.data
        dev = W.device
        if "row" in kw:
            W = W * kw["row"].to(dev)[:, None].to(W.dtype)
            if getattr(mod, "bias", None) is not None:
                mod.bias.data.copy_(mod.bias.data * kw["row"].to(dev).to(mod.bias.dtype))
        if "col" in kw:
            W = W * kw["col"].to(dev)[None, :].to(W.dtype)
        if "col_inv" in kw:
            f = kw["col_inv"].to(dev)
            if kw.get("index") is not None:
                f = f[kw["index"].to(dev)]
            W = W / f[None, :].to(W.dtype)
        mod.weight.data.copy_(W)
    for norm, s in norms:
        g = norm.weight.data
        inv = (1.0 / s.to(g.device)).to(g.dtype)
        norm.weight.data.copy_((1 + g) * inv - 1 if offset_norm(norm) else g * inv)
    return used


def load_original(meta: dict, dtype=torch.float32):
    """The original model and tokenizer, loaded as the evaluated checkpoint's original was."""
    from transformers import AutoTokenizer
    if meta.get("auto_class") == "image-text-to-text":
        from transformers import AutoModelForImageTextToText as Auto
    else:
        from transformers import AutoModelForCausalLM as Auto
    src, rev = meta["original"], meta.get("original_revision")
    tok = AutoTokenizer.from_pretrained(src, revision=rev)
    try:
        model = Auto.from_pretrained(src, revision=rev, dtype=dtype, attn_implementation="sdpa")
    except ValueError as e:  # a sub-model without SDPA (Gemma 4's audio tower)
        if "sdpa" not in str(e).lower() and "attn_implementation" not in str(e):
            raise
        model = Auto.from_pretrained(src, revision=rev, dtype=dtype)
    model.config.use_cache = False
    return model, tok


def compare(out: Path, repo: str) -> dict:
    """Every tensor of the rebuilt checkpoint against the published release, by name."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    pub = Path(snapshot_download(repo, allow_patterns=["*.safetensors", "*.safetensors.index.json"]))

    def tensors(folder: Path) -> dict:
        where = {}
        for f in sorted(folder.glob("*.safetensors")):
            with safe_open(f, "pt") as fh:
                for k in fh.keys():
                    where[k] = f
        return where

    a, b = tensors(out), tensors(pub)
    same, diff, worst = 0, [], 0.0
    for k in sorted(set(a) & set(b)):
        with safe_open(a[k], "pt") as fa, safe_open(b[k], "pt") as fb:
            x, y = fa.get_tensor(k), fb.get_tensor(k)
        if x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y):
            same += 1
        else:
            diff.append(k)
            if x.shape == y.shape:
                worst = max(worst, (x.float() - y.float()).abs().max().item())
    return {"release": repo, "tensors_compared": len(set(a) & set(b)), "identical": same, "different": diff[:20],
            "n_different": len(diff), "max_abs_difference": worst, "only_rebuilt": sorted(set(a) - set(b))[:20],
            "only_published": sorted(set(b) - set(a))[:20]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--factors", required=True, help="a factor file from factors/")
    ap.add_argument("--out", required=True, help="where to write the rebuilt checkpoint")
    ap.add_argument("--compare", action="store_true", help="compare every tensor with the published release")
    ap.add_argument("--check", action="store_true", help="KL of the rebuilt model from the original (fp32)")
    a = ap.parse_args()
    fac = load_factors(a.factors)
    meta = fac["meta"]
    print(f"original: {meta['original']}  release: {meta.get('release', '-')}", flush=True)
    model, tok = load_original(meta)
    used = fold(model, fac["scales"])
    print("folded:", ", ".join(f"{f} in {n} layers" for f, n in used.items() if n), flush=True)
    report = {"factors": a.factors, "original": meta["original"], "folded": used}
    if a.check:
        import torch.nn.functional as F
        from .common import general_text
        ref, _ = load_original(meta)
        x = general_text(tok, 4, 512, "heldout")
        with torch.no_grad():
            lp = F.log_softmax(ref(input_ids=x).logits.float(), -1)
            lq = F.log_softmax(model(input_ids=x).logits.float(), -1)
        kl = (lp.exp() * (lp - lq)).sum(-1).mean().item()
        del ref
        print(f"KL of the rebuilt model from the original (fp32): {kl:.2e} nats per token", flush=True)
        report["kl_fp32"] = kl
    model = model.to(torch.bfloat16)
    out = Path(a.out)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(out)
    del model
    print("saved", out, flush=True)
    if a.compare:
        if not meta.get("release"):
            raise SystemExit("the factor file names no published release to compare with")
        c = compare(out, meta["release"])
        report["compare"] = c
        verdict = "identical" if c["n_different"] == 0 and c["tensors_compared"] else "DIFFERENT"
        print(f"{c['identical']} of {c['tensors_compared']} tensors identical to {c['release']} ({verdict})", flush=True)
    (out / "rebuild_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
