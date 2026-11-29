"""SLQ's bit allocation (Helcig, Kurtic and Alistarh, 2026) applied to the original model and to a prepared
checkpoint, with both pipelines judged against the original model.

SLQ's official code (github.com/IST-DASLab/SLQ, pinned below) runs unchanged except in one place. Its sensitivity
database takes the reference distribution from the model being compressed, which for a prepared checkpoint would
silently move the reference from the original model to the prepared one and hide the drift this study measures;
a patched copy of slq_build_database.py therefore takes the reference top-K from --ref. Allocations are found at
fixed average bit widths with SLQ's ILP on the EAR objective and then scored with our own metrics against the
original model: full-vocabulary KL and EAR on held-out FineWeb-Edu windows.

Settings are smaller than SLQ's defaults to fit a single A100, and they are the same for both models: GPTQ
calibrates on 256 x 8192 FineWeb-Edu tokens (default 1024 x 8192), and the sensitivity database is built either
with SLQ's linear estimator (6 noise levels on 64 x 2048 tokens) or with its multi-bitwidth Shapley estimator at 4
permutations on 32 x 2048 tokens (default 50 permutations on 512 x 2048, which would take days at this size).

  python -m qres.slq_compare setup
  python -m qres.slq_compare run   --model M --ref R --name N [--budgets 2.5 3 ...]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SLQ_COMMIT = "eb9f1f294c99940029465cc970862ba36951d0cc"
SLQ = Path(os.environ.get("SLQ_DIR", Path.home() / "slq"))
WORK = Path(os.environ.get("SLQ_WORK", Path.home() / "slq_work"))
OUT = os.environ.get("QRES_OUT", "results")
PY = sys.executable
OVERHEAD = 32 / 128  # bits per weight of an fp16 scale and an fp16 zero point per group of 128


def sh(cmd: str, log: Path) -> None:
    print("+", cmd, flush=True)
    with open(log, "w") as fh:
        p = subprocess.run(cmd, shell=True, executable="/bin/bash", stdout=fh, stderr=subprocess.STDOUT, cwd=SLQ)
    if p.returncode:
        raise RuntimeError(f"failed ({p.returncode}): {cmd}\n{Path(log).read_text()[-3000:]}")


def setup() -> None:
    if not (SLQ / "slq_search_dl.py").exists():
        SLQ.mkdir(parents=True, exist_ok=True)
        subprocess.run(f"git init -q {SLQ} && cd {SLQ} && git fetch -q --depth 1 https://github.com/IST-DASLab/SLQ "
                       f"{SLQ_COMMIT} && git checkout -q FETCH_HEAD", shell=True, check=True, executable="/bin/bash")
    # SLQ pins ortools 9.15, which needs NumPy 2; the system PyTorch here is built against NumPy 1, so take the newest
    # ortools that accepts it (the ILP only uses pywraplp's SCIP backend, present throughout 9.x)
    subprocess.run(f"{PY} -m pip install -q 'ortools>=9.8,<9.15' -c <(echo 'numpy<2')", shell=True, check=True,
                   executable="/bin/bash")
    src = (SLQ / "slq_build_database.py").read_text()
    edits = [
        ("    parser.add_argument('--model', type=str, required=True)\n",
         "    parser.add_argument('--model', type=str, required=True)\n"
         "    parser.add_argument('--reference-model', type=str, default=None,\n"
         "                        help='model whose top-K is the reference (default: --model)')\n"),
        ("        topk_vals, topk_idx = compute_baseline_topk(model, calibration_data, args.batch_size, args.top_k)\n",
         "        ref = load_model(args.reference_model) if args.reference_model else model\n"
         "        topk_vals, topk_idx = compute_baseline_topk(ref, calibration_data, args.batch_size, args.top_k)\n"
         "        if ref is not model:\n"
         "            del ref\n"
         "            torch.cuda.empty_cache()\n"),
    ]
    for old, new in edits:
        assert src.count(old) == 1, f"SLQ patch anchor not found: {old[:50]!r}"
        src = src.replace(old, new)
    (SLQ / "slq_build_database_ref.py").write_text(src)
    print("SLQ ready at", SLQ_COMMIT)


def layer_dir(model: str) -> Path:
    return WORK / Path(model).name / "4bit"


def quantize(model: str) -> None:
    if (layer_dir(model) / "error_db.json").exists() or any(layer_dir(model).glob("*/8.pth")):
        return
    WORK.mkdir(parents=True, exist_ok=True)
    sh(f"{PY} slq_quantize.py --model_name_or_path {model} "
       f"--quantizable_modules '.*layers.*((q|k|v|o|gate|up|down)_proj)$' --pre_block_modules model.embed_tokens "
       f"--block_modules model.layers --calibration_data fineweb_edu --calibration_tokens {256 * 8192} "
       f"--calibration_sequence_length 8192 --bitwidth_options 2 3 4 5 6 7 8 --calibration_bitwidth 4 "
       f"--group_size 128 --low_cpu_mem_usage --cpu_offload_activations --dtype bfloat16 "
       f"--attn_implementation sdpa --save_dir {WORK}", WORK / f"{Path(model).name}-gptq.log")


SENSITIVITY = {  # the two estimators of SLQ Sec. 3.3, each at a size that fits one A100 in about an hour
    "linear": ("--calibration-samples 64 --num-noise-samples 6 --skip-shapley",
               "linear estimator, 6 noise levels, 64x2048 tokens"),
    "shapley": ("--calibration-samples 32 --skip-linear --num-permutations 4 --shapley-bitwidths 2,3,4,5,6,8",
                "multi-bitwidth Shapley estimator, 4 permutations, widths 2-6 and 8, 32x2048 tokens"),
}


def database(model: str, ref: str, est: str) -> None:
    sh(f"{PY} slq_build_database_ref.py --model {model} --reference-model {ref} --layer-dir {layer_dir(model)} "
       f"--calibration-data fineweb_edu --calibration-seq-length 2048 --batch-size 4 --top-k 10 --seed 42 "
       f"{SENSITIVITY[est][0]} "
       f"--layer-groups 'mlp.gate_proj,mlp.up_proj self_attn.k_proj,self_attn.q_proj,self_attn.v_proj'",
       WORK / f"{Path(model).name}-database{'' if est == 'linear' else '-' + est}.log")


def allocate(model: str, budgets: list[float], est: str) -> dict[float, Path]:
    out = {}
    tag = "" if est == "linear" else est + "_"
    for b in budgets:
        cfg = layer_dir(model) / f"alloc_{tag}b{b:.2f}.txt"
        if not cfg.exists():
            sh(f"{PY} slq_search_dl.py --model {model} --layer-dir {layer_dir(model)} --sensitivity-method {est} "
               f"--target-bitwidth {b} --output {cfg}", WORK / f"{Path(model).name}-alloc-{tag}{b}.log")
        out[b] = cfg
    return out


def read_config(path: Path) -> dict[str, int]:
    return {k.strip(): int(v) for k, v in (l.split(":") for l in path.read_text().splitlines()
                                           if l.strip() and not l.startswith("#"))}


def score(model: str, ref: str, name: str, configs: dict[float, Path], uniform: list[int], est: str) -> None:
    """Full-vocabulary KL and EAR to the reference on 48 held-out windows of 512 tokens (the first 24 are the
    library harness's windows), for the unquantized model, uniform GPTQ widths and every allocation."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(SLQ))
    from src.utils.weight_store import WeightStore
    from .common import AMP, DEV, general_text, load_model

    r, tok = load_model(ref, dtype=torch.bfloat16)
    held = general_text(tok, 48, 512, "heldout")
    bs = 4
    with torch.no_grad(), torch.autocast(DEV, dtype=AMP):
        t_logp = [F.log_softmax(r(input_ids=held[b:b + bs].to(DEV)).logits.float(), -1).to(torch.bfloat16).cpu()
                  for b in range(0, held.shape[0], bs)]
    del r
    torch.cuda.empty_cache()
    m, _ = load_model(model, dtype=torch.bfloat16)
    store = WeightStore(str(layer_dir(model))).load()
    names = store.get_layer_names()
    orig = {n: m.get_submodule(n).weight.detach().clone() for n in names}
    counts = {n: orig[n].numel() for n in names}

    @torch.no_grad()
    def ev():
        kl, ear = [], []
        for i, b in enumerate(range(0, held.shape[0], bs)):
            with torch.autocast(DEV, dtype=AMP):
                lp = F.log_softmax(m(input_ids=held[b:b + bs].to(DEV)).logits.float(), -1)
            lt = t_logp[i].to(DEV).float()
            kl += (lt.exp() * (lt - lp)).sum(-1).mean(-1).tolist()
            ear += torch.minimum(lt.exp(), lp.exp()).sum(-1).mean(-1).tolist()
        return {"kl": sum(kl) / len(kl), "ear": sum(ear) / len(ear), "kl_seq": [round(x, 7) for x in kl],
                "ear_seq": [round(x, 7) for x in ear]}

    def apply(cfg: dict[str, int] | None):
        for n in names:
            w = orig[n] if cfg is None else store.get_layer_weight(n, cfg[n])
            m.get_submodule(n).weight.data = w.to(device=orig[n].device, dtype=orig[n].dtype)

    def bits(cfg):
        return sum(cfg[n] * counts[n] for n in names) / sum(counts.values())

    path = Path(f"{OUT}/slq/{name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(path.read_text()) if path.exists() else {}
    from importlib.metadata import version
    res["meta"] = {"model": model, "reference": ref, "slq_commit": SLQ_COMMIT, "windows": int(held.shape[0]),
                   "ortools": version("ortools"),
                   "gptq": "asymmetric INT, groups of 128, 256x8192 FineWeb-Edu calibration tokens",
                   "sensitivity": SENSITIVITY[est][1] + ", reference top-10 from ref",
                   "group_overhead_bits": OVERHEAD}
    apply(None)
    res["bf16"] = ev() | {"bits": 16.0}
    for u in uniform:
        cfg = {n: u for n in names}
        apply(cfg)
        res[f"uniform{u}"] = ev() | {"bits": float(u)}
    for b, p in configs.items():
        cfg = read_config(p)
        apply(cfg)
        res[f"slq{b:.2f}"] = ev() | {"bits": bits(cfg), "budget": b,
                                     "hist": {str(k): sum(1 for v in cfg.values() if v == k) for k in range(2, 9)}}
        print(name, b, res[f"slq{b:.2f}"]["kl"], res[f"slq{b:.2f}"]["ear"], flush=True)
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "run"])
    ap.add_argument("--model")
    ap.add_argument("--ref")
    ap.add_argument("--name")
    ap.add_argument("--budgets", nargs="+", type=float, default=[2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0])
    ap.add_argument("--uniform", nargs="+", type=int, default=[3, 4, 5])
    ap.add_argument("--sensitivity", choices=list(SENSITIVITY), default="linear")
    a = ap.parse_args()
    if a.cmd == "setup":
        setup()
        return
    setup()
    quantize(a.model)
    database(a.model, a.ref, a.sensitivity)
    name = a.name if a.sensitivity == "linear" else f"{a.name}_{a.sensitivity}"
    score(a.model, a.ref, name, allocate(a.model, a.budgets, a.sensitivity), a.uniform, a.sensitivity)


if __name__ == "__main__":
    main()
