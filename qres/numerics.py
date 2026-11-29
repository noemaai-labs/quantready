"""Numerical controls for the evaluation harnesses, a crossed test of exporter family against evaluation text, and the
precision of post-training interpolation.

Modes (--mode):
  controls  The original model scored against itself under each execution configuration the paper uses, against three
            references: the library harness's published reference (bf16 weights under bf16 autocast, log-probabilities
            stored in bf16), the same reference with log-probabilities kept in fp32, and a full fp32 forward pass.
  drift     Drift of prepared checkpoints under the published library-harness path (fp32 weights under bf16 autocast,
            against the bf16-stored reference) and under two consistent paths: the weights rounded to bf16 as a bf16
            release stores them, against the bf16 reference; and fp32 weights with fp32 arithmetic, against the fp32
            reference.
  libs      bitsandbytes, HQQ and MLX exports of the original and of prepared checkpoints, every model loaded in bf16 and
            run under bf16 autocast against the bf16 reference, on the held-out FineWeb-Edu windows of the library
            harness and on WikiText-2 chunks and positions that match llama-perplexity's, so that exporter family and
            evaluation text can be told apart.
  interp    theta_alpha = theta_0 + alpha (theta - theta_0): the trained displacement in units of the bf16 spacing of
            each original weight, and drift along alpha with the interpolated weights rounded to bf16 (as a bf16 release
            stores them), in fp32 throughout, and on the published path; optionally saves fp32 interpolated checkpoints
            for llama.cpp.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import tempfile

import torch
import torch.nn.functional as F

from .common import Timer, dump, general_text, load_model

OUT = os.environ.get("QRES_OUT", "results")
DEV = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False  # fp32 means fp32 here
torch.backends.cudnn.allow_tf32 = False


def contexts(tok, which: str):
    """Token windows and the positions scored in each. web: the 24 held-out FineWeb-Edu windows of the library
    harness, every position scored, as that harness does. wiki: WikiText-2 test as llama_eval writes it, tokenized
    whole and cut into the 512-token chunks llama-perplexity uses, scoring the positions it scores (the second half
    of each chunk)."""
    if which == "web":
        return general_text(tok, 24, 512, "heldout"), slice(0, 512)
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("".join(ds["text"]), add_special_tokens=False)["input_ids"]
    n = 100
    return torch.tensor(ids[:n * 512]).view(n, 512), slice(256, 511)


@torch.no_grad()
def logps(model, x, sl, autocast: bool, bs: int = 4):
    """Log-probabilities at the scored positions, in fp32, one tensor per window (kept on the CPU)."""
    model.eval()
    out = []
    for b in range(0, x.shape[0], bs):
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=autocast):
            lg = model(input_ids=x[b:b + bs].to(DEV)).logits[:, sl].float()
        out += list(F.log_softmax(lg, -1).cpu().unbind(0))
        del lg
    return out


@torch.no_grad()
def score(model, x, sl, autocast: bool, refs: dict, bs: int = 4) -> dict:
    """Per-window KL(reference || model) for every reference. A reference marked bf16 is rounded to bf16 first and,
    like the library harness, used without renormalization."""
    model.eval()
    res = {k: [] for k in refs}
    ear = {k: [] for k in refs}
    for b in range(0, x.shape[0], bs):
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=autocast):
            lp = F.log_softmax(model(input_ids=x[b:b + bs].to(DEV)).logits[:, sl].float(), -1)
        for k, (ref, as_bf16) in refs.items():
            lt = torch.stack(ref[b:b + bs]).to(DEV)
            if as_bf16:
                lt = lt.to(torch.bfloat16).float()
            res[k] += (lt.exp() * (lt - lp)).sum(-1).mean(-1).tolist()
            ear[k] += torch.minimum(lt.exp(), lp.exp()).sum(-1).mean(-1).tolist()
            del lt
        del lp
    return {k: {"kl": sum(v) / len(v), "kl_seq": [round(t, 8) for t in v],
                "ear": sum(ear[k]) / len(ear[k]), "ear_seq": [round(t, 7) for t in ear[k]]} for k, v in res.items()}


def free():
    gc.collect()
    torch.cuda.empty_cache()


def references(base: str, tok, ctxs: dict) -> dict:
    """R: bf16 weights under bf16 autocast (fp32 log-probabilities); F: fp32 weights and arithmetic."""
    refs = {}
    m, _ = load_model(base, dtype=torch.bfloat16)
    for c, (x, sl) in ctxs.items():
        refs[(c, "R")] = logps(m, x, sl, True)
    del m
    free()
    m, _ = load_model(base, dtype=torch.float32)
    for c, (x, sl) in ctxs.items():
        refs[(c, "F")] = logps(m, x, sl, False)
    del m
    free()
    return refs


def ref_set(refs, c):
    return {"Rpub": (refs[(c, "R")], True), "R": (refs[(c, "R")], False), "F": (refs[(c, "F")], False)}


def run_controls(a, tok, ctxs, refs, res, timer):
    out = res.setdefault("controls", {})
    configs = [("bf16 weights, bf16 autocast", torch.bfloat16, True, 4),
               ("bf16 weights, bf16 autocast, batch 1", torch.bfloat16, True, 1),
               ("fp32 weights, bf16 autocast", torch.float32, True, 4),
               ("fp32 weights, fp32", torch.float32, False, 4),
               ("bf16 weights, bf16 arithmetic", torch.bfloat16, False, 4)]
    for label, dt, ac, bs in configs:
        m, _ = load_model(a.base, dtype=dt)
        for c, (x, sl) in ctxs.items():
            out.setdefault(c, {})[label] = score(m, x, sl, ac, ref_set(refs, c), bs=bs)
            print("controls", c, label, {k: round(v["kl"], 7) for k, v in out[c][label].items()}, timer(), flush=True)
        del m
        free()
    # a bf16 save and reload, the way every checkpoint reaches the exporters
    m, _ = load_model(a.base, dtype=torch.bfloat16)
    d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    m.save_pretrained(d, safe_serialization=True)
    tok.save_pretrained(d)
    del m
    free()
    m, _ = load_model(d, dtype=torch.bfloat16)
    for c, (x, sl) in ctxs.items():
        out[c]["bf16 weights saved and reloaded, bf16 autocast"] = score(m, x, sl, True, ref_set(refs, c))
    del m
    free()
    shutil.rmtree(d, ignore_errors=True)


def run_drift(a, tok, ctxs, refs, res, timer):
    out = res.setdefault("drift", {})
    for name, path in zip(a.names, a.ckpts):
        r = out.setdefault(name, {})
        for label, dt, ac in (("fp32 weights, bf16 autocast", torch.float32, True),
                              ("bf16 weights, bf16 autocast", torch.bfloat16, True),
                              ("fp32 weights, fp32", torch.float32, False)):
            m, _ = load_model(path, dtype=dt)
            for c, (x, sl) in ctxs.items():
                r.setdefault(c, {})[label] = score(m, x, sl, ac, ref_set(refs, c))
                print("drift", name, c, label, {k: round(v["kl"], 6) for k, v in r[c][label].items()}, timer(), flush=True)
            del m
            free()
        r["stored_dtype"] = stored_dtype(path)


def stored_dtype(path: str) -> str:
    from safetensors import safe_open
    from pathlib import Path
    files = sorted(Path(path).glob("*.safetensors")) if os.path.isdir(path) else []
    if not files:
        return "hub"
    with safe_open(str(files[0]), "pt") as f:
        k = next(iter(f.keys()))
        return str(f.get_slice(k).get_dtype())


def run_libs(a, tok, ctxs, refs, res, timer):
    from transformers import BitsAndBytesConfig
    from .common import auto_class
    from .real_exporters import hqq_quantize_model, mlx_quantize_model
    out = res.setdefault("libs", {})
    models = [("original", a.base)] + list(zip(a.names, a.ckpts))
    for name, path in models:
        r = out.setdefault(name, {})

        def put(key, m):
            for c, (x, sl) in ctxs.items():
                s = score(m, x, sl, True, {"R": (refs[(c, "R")], False)})["R"]
                r.setdefault(c, {})[key] = s
                print("libs", name, c, key, round(s["kl"], 5), timer(), flush=True)

        m, _ = load_model(path, dtype=torch.bfloat16)
        put("unquantized", m)
        del m
        free()
        for qt in ("nf4", "fp4"):
            for dq in (False, True):
                cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=qt, bnb_4bit_use_double_quant=dq,
                                         bnb_4bit_compute_dtype=torch.bfloat16)
                m = auto_class().from_pretrained(path, quantization_config=cfg, dtype=torch.bfloat16, device_map={"": 0})
                put(f"bitsandbytes {qt}{' double-quant' if dq else ''}", m)
                del m
                free()
        for bits in (4, 3):
            m, _ = load_model(path, dtype=torch.bfloat16)
            hqq_quantize_model(m, bits)
            put(f"hqq {bits}-bit g64", m)
            del m
            free()
            m, _ = load_model(path, dtype=torch.bfloat16)
            mlx_quantize_model(m, bits)
            put(f"mlx affine {bits}-bit g64", m)
            del m
            free()


def bf16_spacing(w: torch.Tensor) -> torch.Tensor:
    """Distance between adjacent bf16 values at each weight's magnitude (8 significant bits)."""
    _, e = torch.frexp(w.float())
    return torch.ldexp(torch.ones_like(w, dtype=torch.float32), e - 8)


@torch.no_grad()
def run_interp(a, tok, ctxs, refs, res, timer):
    out = res.setdefault("interp", {})
    base, _ = load_model(a.base, dtype=torch.float32)
    prep, _ = load_model(a.ckpts[0], dtype=torch.float32)
    out["stored_dtype"] = stored_dtype(a.ckpts[0])
    P0 = {n: p.detach().clone() for n, p in base.named_parameters()}
    P1 = {n: p.detach().clone() for n, p in prep.named_parameters()}
    del base
    free()
    # 1. the displacement in units of the bf16 spacing of each original weight
    edges = [0.0, 0.5, 1.5, 2.5, 4.5, 8.5, float("inf")]
    cnt = [0] * (len(edges) - 1)
    sq = [0.0] * (len(edges) - 1)
    total = 0
    for n in P0:
        if P0[n].ndim < 2:
            continue
        d = (P1[n] - P0[n]).float()
        k = (d / bf16_spacing(P0[n])).abs()
        for i in range(len(edges) - 1):
            msk = (k >= edges[i]) & (k < edges[i + 1])
            cnt[i] += int(msk.sum())
            sq[i] += float((d[msk] ** 2).sum())
        total += d.numel()
    tot_sq = sum(sq)
    out["spacing_bins"] = [{"lo": edges[i], "hi": edges[i + 1], "frac_weights": cnt[i] / total,
                            "frac_sq_displacement": sq[i] / tot_sq if tot_sq else 0.0} for i in range(len(cnt))]
    # the share of weights that a bf16 release of theta_alpha leaves exactly at the original value
    moved = {}
    for al in (0.1, 0.25, 0.5, 0.75, 1.0):
        same, tot = 0, 0
        for n in P0:
            if P0[n].ndim < 2:
                continue
            ta = (P0[n] + al * (P1[n] - P0[n])).to(torch.bfloat16).float()
            same += int((ta == P0[n]).sum())
            tot += ta.numel()
        moved[str(al)] = 1 - same / tot
    out["frac_weights_moved_in_bf16"] = moved
    print("interp spacing", out["spacing_bins"], moved, timer(), flush=True)
    # 2. drift along the line in three numerical settings
    work16, _ = load_model(a.ckpts[0], dtype=torch.bfloat16)
    curve = out.setdefault("curve", {})
    for al in a.alphas:
        for n, p in prep.named_parameters():
            p.copy_(P0[n] + al * (P1[n] - P0[n]))
        for n, p in work16.named_parameters():
            p.copy_((P0[n] + al * (P1[n] - P0[n])).to(torch.bfloat16))
        row = curve.setdefault(str(al), {})
        for c, (x, sl) in ctxs.items():
            row.setdefault(c, {})["fp32"] = score(prep, x, sl, False, {"F": (refs[(c, "F")], False)})["F"]
            row[c]["bf16 release"] = score(work16, x, sl, True, {"R": (refs[(c, "R")], False)})["R"]
            row[c]["published path"] = score(prep, x, sl, True, {"Rpub": (refs[(c, "R")], True)})["Rpub"]
            print("interp", al, c, {k: round(v["kl"], 6) for k, v in row[c].items()}, timer(), flush=True)
        dump(f"{OUT}/numerics/{a.tag}.json", res)
    del work16
    free()
    # 3. fp32 interpolated checkpoints for llama.cpp (converted with --outtype f32)
    for al in a.save_alphas:
        for n, p in prep.named_parameters():
            p.copy_(P0[n] + al * (P1[n] - P0[n]))
        path = os.path.join(OUT, "ckpt", f"{a.tag}_a{int(round(al * 100)):03d}")
        prep.save_pretrained(path, safe_serialization=True)
        tok.save_pretrained(path)
        print("saved", path, stored_dtype(path), flush=True)


def run(a):
    timer = Timer()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base)
    ctxs = {c: contexts(tok, c) for c in a.texts}
    refs = references(a.base, tok, ctxs)
    print("references ready", timer(), flush=True)
    path = f"{OUT}/numerics/{a.tag}.json"
    res = json.loads(open(path).read()) if os.path.exists(path) else {}
    res["windows"] = {c: [int(ctxs[c][0].shape[0]), ctxs[c][1].start, ctxs[c][1].stop] for c in ctxs}
    for mode in a.modes:
        {"controls": run_controls, "drift": run_drift, "libs": run_libs, "interp": run_interp}[mode](
            a, tok, ctxs, refs, res, timer)
        dump(path, res)
    print("DONE", timer())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", required=True, choices=["controls", "drift", "libs", "interp"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpts", nargs="*", default=[])
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--texts", nargs="+", default=["web", "wiki"], choices=["web", "wiki"])
    ap.add_argument("--alphas", nargs="*", type=float,
                    default=[0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0])
    ap.add_argument("--save_alphas", nargs="*", type=float, default=[])
    ap.add_argument("--tag", required=True)
    run(ap.parse_args())
