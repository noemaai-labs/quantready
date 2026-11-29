"""Inference speed of llama.cpp exports with llama-bench: prompt processing and generation throughput for each format,
for the original model and a prepared checkpoint, on one GPU. A prepared checkpoint is quantized into exactly the
same formats and file sizes as the original, so the comparison checks that speed is unchanged and shows what moving
to a smaller format buys.

  python -m qres.speed_bench --base Qwen/Qwen3-8B-Base --models Qwen/Qwen3-8B-Base CKPT --names stock8b RA200 \
      --formats Q4_K_M Q4_0 Q3_K_M --imat_formats Q4_K_M IQ4_XS --tag r8
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .llama_eval import LLAMA, WORK, build_llama, imatrix, sh, to_gguf

OUT = os.environ.get("QRES_OUT", "results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--formats", nargs="+", default=[])
    ap.add_argument("--imat_formats", nargs="+", default=[])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--imat_chunks", type=int, default=100)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    build_llama()
    sh(f"cd {LLAMA} && cmake --build build -j 24 --target llama-bench")
    path = Path(f"{OUT}/speed/{a.tag}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(path.read_text()) if path.exists() else {}
    gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader")[0].strip().splitlines()[0]
    for name, model in zip(a.names, a.models):
        src = to_gguf(name, model, None, tok_from=a.base)
        ck = src.name[:-len("-bf16.gguf")]
        for fmt, suffix in [("BF16", "")] + [(f, "") for f in a.formats] + [(f, "-imat") for f in a.imat_formats]:
            key = f"{name}/{fmt}{suffix}"
            if key in res:
                continue
            q = src
            if fmt != "BF16":
                q = WORK / f"{ck}-{fmt}{suffix}-bench-p{os.getpid()}.gguf"
                im = f"--imatrix {imatrix(ck, src, a)} " if suffix else ""
                sh(f"{LLAMA}/build/bin/llama-quantize {im}{src} {q} {fmt}", WORK / f"{ck}-{fmt}{suffix}-bench-quantize.log")
            out, _ = sh(f"{LLAMA}/build/bin/llama-bench -m {q} -p 512 -n 128 -ngl 99 -r {a.reps} -o json 2>/dev/null")
            runs = json.loads(out)
            r = {"gpu": gpu, "file_bytes": q.stat().st_size}
            for run in runs:
                kind = "pp512" if run.get("n_prompt") else "tg128"
                r[kind] = {"tok_s": run["avg_ts"], "sd": run["stddev_ts"]}
            res[key] = r
            print(key, r, flush=True)
            path.write_text(json.dumps(res, indent=1))
            if fmt != "BF16":
                q.unlink(missing_ok=True)
    print("DONE")


if __name__ == "__main__":
    main()
