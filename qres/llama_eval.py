"""Score checkpoints under real llama.cpp formats against an unprepared reference model.

Each checkpoint is converted to a bf16 GGUF, quantized with llama-quantize, and evaluated with
llama-perplexity in KL-divergence mode on WikiText-2 against logits saved from the reference's
bf16 GGUF. This is the deployment path people actually use, including llama.cpp's own choices of
which tensors (embeddings, some attention and FFN weights) get higher precision in k-quant mixes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import subprocess
import time
from pathlib import Path

from .common import dump

OUT = os.environ.get("QRES_OUT", "results")
LLAMA = Path(os.environ.get("LLAMA_CPP", Path.home() / "llama.cpp"))
WORK = Path(os.environ.get("QRES_WORK", Path.home() / "gguf"))
PY = sys.executable


def sh(cmd, log=None):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, executable="/bin/bash")
    if log:
        Path(log).write_text(r.stdout + "\n" + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}\n{r.stderr[-3000:]}")
    return r.stdout + r.stderr, time.time() - t


# One llama.cpp commit for every run of the revision, so results from different machines share a build.
LLAMA_COMMIT = os.environ.get("QRES_LLAMA_COMMIT", "19ff817fb25e9a1b838b1d7f9f4325f7bf9779c4")


# Full-vocabulary expected acceptance rate, EAR = sum_v min(p_base, q) = 1 - TV, accumulated next to the KL
# divergence; its running mean is printed at the end of every chunk row ("ear ...") and as "Mean    EAR" at the end.
EAR_EDITS = [
    ("    double sum_kld2         = 0.0;\n",
     "    double sum_kld2         = 0.0;\n    double sum_ear          = 0.0;\n    double sum_ear2         = 0.0;\n"),
    ("""        if (p_log_base > -16.f) {
            const float p_base = expf(p_log_base);
            sum += p_base * (p_log_base - logits[i] + max_logit);
        }
    }
    kld.sum_kld  += sum;""",
     """        const float p_base_i = expf(p_log_base);
        if (p_log_base > -16.f) {
            sum += p_base_i * (p_log_base - logits[i] + max_logit);
        }
        ear += std::min(p_base_i, expf(logits[i] - max_logit));
    }
    kld.sum_ear  += ear;
    kld.sum_ear2 += ear*ear;
    kld.sum_kld  += sum;"""),
    ("""    double sum = 0;
    int imax_base = -1;""", """    double sum = 0;
    double ear = 0;
    int imax_base = -1;"""),
    ("""                kld.sum_kld2         += local_kld.sum_kld2;
""", """                kld.sum_kld2         += local_kld.sum_kld2;
                kld.sum_ear          += local_kld.sum_ear;
                kld.sum_ear2         += local_kld.sum_ear2;
"""),
    ("""            LOG("    %6.3lf ± %6.3lf %%", 100.0*p_top_val, 100.0*p_top_unc);

            LOG("\\n");""", """            LOG("    %6.3lf ± %6.3lf %%", 100.0*p_top_val, 100.0*p_top_unc);

            LOG("    ear %12.8lf", kld.sum_ear/kld.count);

            LOG("\\n");"""),
    ("""    LOG("Mean    KLD: %10.6lf ± %10.6lf\\n", kl_div.first, kl_div.second);""",
     """    LOG("Mean    KLD: %10.6lf ± %10.6lf\\n", kl_div.first, kl_div.second);
    {
        auto ear_m = mean_and_uncertainty(kld.sum_ear, kld.sum_ear2, kld.count);
        LOG("Mean    EAR: %10.6lf ± %10.6lf\\n", ear_m.first, ear_m.second);
    }"""),
]


def patch_ear():
    """Add the EAR accumulator to tools/perplexity/perplexity.cpp (idempotent) and rebuild llama-perplexity.
    A lock keeps concurrent jobs on one machine from rebuilding at the same time."""
    import fcntl
    src = LLAMA / "tools/perplexity/perplexity.cpp"
    with open(LLAMA / ".ear.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = src.read_text()
        if "sum_ear" not in text:
            for old, new in EAR_EDITS:
                if text.count(old) != 1:
                    raise RuntimeError(f"EAR patch: anchor not found exactly once: {old[:60]!r}")
                text = text.replace(old, new)
            src.write_text(text)
        if not (LLAMA / "build/bin/.ear_built").exists():
            sh(f"cd {LLAMA} && cmake --build build -j 24 --target llama-perplexity")
            (LLAMA / "build/bin/.ear_built").write_text("1")


def build_llama():
    if (LLAMA / "build/bin/llama-perplexity").exists():
        patch_ear()
        if not (LLAMA / "build/bin/llama-imatrix").exists():
            sh(f"cd {LLAMA} && cmake --build build -j 24 --target llama-imatrix")
        return
    sh(f"git init -q {LLAMA} && cd {LLAMA} && git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "
       f"{LLAMA_COMMIT} && git checkout -q FETCH_HEAD")
    # print the running KL mean with eight decimals so that per-chunk values can be recovered exactly
    sh(f"cd {LLAMA} && sed -i 's/LOG(\"    %10.5lf ± %10.5lf\", kl_div.first, kl_div.second);/"
       f"LOG(\"    %12.8lf ± %12.8lf\", kl_div.first, kl_div.second);/' tools/perplexity/perplexity.cpp "
       f"&& grep -q '%12.8lf ± %12.8lf\", kl_div' tools/perplexity/perplexity.cpp")
    sh(f"cd {LLAMA} && cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release "
       f"&& cmake --build build -j 24 --target llama-quantize llama-perplexity llama-imatrix")
    patch_ear()
    # Keep NumPy below 2: the system PyTorch on Lambda Stack is built against NumPy 1.x, and gguf's
    # declared numpy>=2 requirement is stricter than what its conversion code needs.
    # Keep whichever NumPy major version the installed PyTorch was built with: Lambda Stack's system PyTorch needs
    # NumPy 1, while the AWS Deep Learning AMI's PyTorch (and the pandas it ships with) needs NumPy 2.
    np_major = subprocess.run([PY, "-c", "import numpy; print(numpy.__version__.split('.')[0])"],
                              capture_output=True, text=True).stdout.strip() or "1"
    pin = "numpy<2" if np_major == "1" else "numpy>=2"
    extra = "'scipy<1.16' " if np_major == "1" else ""
    sh(f"{PY} -m pip install -q --no-deps {LLAMA}/gguf-py && {PY} -m pip install -q '{pin}' {extra}"
       f"sentencepiece protobuf -c <(echo '{pin}')")
    sh(f"{PY} -m pip install -q mistral-common -c <(echo '{pin}') || true")  # only some converters need it


def wiki_raw() -> Path:
    path = WORK / "wiki.test.raw"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        path.write_text("".join(ds["text"]))
    return path


def fineweb_raw(name: str, skip: int, chars: int = 400_000) -> Path:
    """FineWeb-Edu text from a fixed region of the stream (200k: calibration, 400k: held-out evaluation)."""
    path = WORK / f"{name}.txt"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        parts, n = [], 0
        for r in ds.skip(skip):
            parts.append(r["text"])
            n += len(r["text"])
            if n >= chars:
                break
        path.write_text("\n\n".join(parts))
    return path


def calib_raw() -> Path:
    """General web text for importance matrices, from the FineWeb-Edu region used for calibration elsewhere."""
    return fineweb_raw("calib", 200_000)


def eval_raw(which: str) -> Path:
    """wiki: WikiText-2 test; fineweb: the held-out FineWeb-Edu region used throughout; fresh: a further region,
    disjoint from training, calibration and every earlier evaluation, for confirmatory runs."""
    if which == "wiki":
        return wiki_raw()
    return fineweb_raw("heldout", 400_000) if which == "fineweb" else fineweb_raw("fresh", 600_000)


def llama_commit() -> str:
    try:
        return sh(f"git -C {LLAMA} rev-parse HEAD")[0].strip()[:40]
    except RuntimeError:
        return "unknown"


CHUNK_ROW = re.compile(r"^\s*(\d+)\s+[0-9.]+\s+\S+\s+[0-9.]+\s+[-0-9.]+\s+\S+\s+[0-9.]+\s+([0-9.]+)\s+\S+\s+[0-9.]+", re.M)


EAR_ROW = re.compile(r"^\s*(\d+)\s+.*\sear\s+([0-9.]+)\s*$", re.M)


def chunk_ears(text: str) -> list[float]:
    """Per-chunk mean EAR, recovered from the running means like chunk_klds."""
    out, prev = [], 0.0
    for k, m in ((int(k), float(m)) for k, m in EAR_ROW.findall(text)):
        out.append(round(k * m - (k - 1) * prev, 7))
        prev = m
    return out


def chunk_klds(text: str) -> list[float]:
    """Per-chunk mean KL recovered from llama-perplexity's running means (every chunk scores the same number
    of tokens, so chunk k's mean is k*m_k - (k-1)*m_(k-1))."""
    run = [(int(k), float(m)) for k, m in CHUNK_ROW.findall(text)]
    out, prev = [], 0.0
    for k, m in run:
        out.append(round(k * m - (k - 1) * prev, 7))
        prev = m
    return out


def imatrix(name: str, src: Path, a) -> Path:
    """Importance matrix computed from the model itself, the way most published GGUF quants are made."""
    out = WORK / f"{name}.imatrix.gguf"
    if not out.exists():
        tmp = WORK / f"{name}.imatrix-p{os.getpid()}.gguf"  # written under a private name, then renamed atomically
        sh(f"{LLAMA}/build/bin/llama-imatrix -m {src} -f {calib_raw()} -o {tmp} -c {a.ctx} --chunks {a.imat_chunks} "
           f"-ngl 99", WORK / f"{name}-imatrix-p{os.getpid()}.log")
        tmp.replace(out)
    return out


def imatrix_gaps(ck: str, src: Path, im: Path) -> str:
    """llama-quantize arguments that keep at Q8_0 the weight matrices an importance matrix has no data for. These are
    tensors the model never multiplies (Gemma 4's key and value projections in the layers that reuse an earlier
    layer's keys and values), which llama-quantize otherwise refuses to store in its lowest-bit types; being unused
    they cannot change the output. Models without such tensors get no override."""
    try:
        import gguf
    except ImportError:
        sys.path.insert(0, str(LLAMA / "gguf-py"))
        import gguf
    have = {t.name.rsplit(".", 1)[0] for t in gguf.GGUFReader(str(im)).tensors}
    # the embedding and an untied output head are never in an importance matrix and llama-quantize gives them its own
    # higher-precision types, so they keep llama.cpp's standard treatment
    gaps = [t.name for t in gguf.GGUFReader(str(src)).tensors
            if t.name.endswith(".weight") and len(t.shape) == 2 and "token_embd" not in t.name
            and not t.name.startswith("output") and t.name not in have]
    if not gaps:
        return ""
    f = WORK / f"{ck}.imatrix-gaps.txt"
    f.write_text("".join(f"^{re.escape(n)}$=q8_0\n" for n in gaps))
    print(f"{len(gaps)} tensors without importance data kept at q8_0, e.g. {gaps[0]}", flush=True)
    return f"--tensor-type-file {f} "


def local_dir(model: str, expect: dict | None) -> Path:
    if Path(model).exists():
        return Path(model)
    from huggingface_hub import snapshot_download
    # *.jinja: newer checkpoints keep the chat template in its own file, which the GGUF should carry for serving
    d = Path(snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.model", "tokenizer*", "*.jinja"]))
    for fname, sha in (expect or {}).items():
        h = hashlib.sha256()
        with open(d / fname, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        assert h.hexdigest() == sha, f"{model}/{fname} hash {h.hexdigest()} != {sha}"
        print("verified", model, fname, sha[:16], flush=True)
    return d


_SHA: dict = {}


def _file_sha256(f: Path) -> str:
    """SHA-256 of one weight file, remembered for this process (keyed by path, size and modification time)."""
    st = f.stat()
    k = (str(f.resolve()), st.st_size, st.st_mtime_ns)
    if k not in _SHA:
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        _SHA[k] = h.hexdigest()
    return _SHA[k]


def content_id(model: str, expect: dict | None) -> str:
    """Identity of the weights themselves: a hash over the SHA-256 of every weight file, so that a checkpoint
    overwritten or retrained at the same path, or a hub snapshot that changed, never reuses a stale conversion."""
    d = local_dir(model, expect)
    h = hashlib.sha256()
    files = sorted(d.glob("*.safetensors"))
    if not files:
        raise RuntimeError(f"no weight files in {d}")
    for f in files:
        h.update(f.name.encode() + b"\0" + _file_sha256(f).encode() + b"\n")
    return h.hexdigest()


def cache_key(name: str, model: str, expect: dict | None = None, outtype: str = "bf16", convert_args: str = "") -> str:
    """Name for every cached file of a model: the display name plus a hash of the weights' content and of the
    conversion settings. Display names repeat across model sizes ("stock", "RA"), and keying caches by name once
    made an evaluation reuse another model's conversion; keying by location alone would do the same when a
    checkpoint is overwritten or retrained at the same path."""
    ident = f"{content_id(model, expect)}|{outtype}|{convert_args.strip()}"
    return f"{name}-{hashlib.sha1(ident.encode()).hexdigest()[:10]}"


TOKENIZER_FILES = ("tokenizer.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def to_gguf(name: str, model: str, expect: dict | None, tok_from: str | None = None, convert_args: str = "",
            outtype: str = "bf16") -> Path:
    name = cache_key(name, model, expect, outtype, convert_args)
    out = WORK / f"{name}-{outtype}.gguf"
    if not out.exists():
        d = local_dir(model, expect)
        # A checkpoint saved by the trainer lacks the processor and generation files of the original snapshot, which
        # the converter reads for natively multimodal models (Qwen3.5); copy them by suffix, never weights.
        if tok_from and Path(model).exists():
            for f in local_dir(tok_from, None).iterdir():
                if (f.is_file() and f.suffix in (".json", ".jinja", ".txt") and not (d / f.name).exists()
                        and not f.name.endswith(".safetensors.index.json")):
                    shutil.copy(f, d / f.name)
        # A fine-tuned checkpoint saved by transformers may lack the SentencePiece model, which llama.cpp's
        # converter needs for Gemma; the tokenizer is unchanged by training, so take it from the base model.
        if tok_from and Path(model).exists() and not (d / "tokenizer.model").exists():
            src = local_dir(tok_from, None)
            if (src / "tokenizer.model").exists():
                for f in TOKENIZER_FILES:
                    if (src / f).exists():
                        shutil.copy(src / f, d / f)
                print("copied tokenizer from", tok_from, "into", d, flush=True)
        tmp = WORK / f"{name}-{outtype}-p{os.getpid()}.gguf"  # private name, renamed atomically when complete
        sh(f"{PY} {LLAMA}/convert_hf_to_gguf.py {d} --outtype {outtype} {convert_args} --outfile {tmp}",
           WORK / f"{name}-convert-p{os.getpid()}.log")
        tmp.replace(out)
    return out


STAT = {
    "ppl_q": r"Mean PPL\(Q\)\s*:\s*([0-9.]+)",
    "ppl_base": r"Mean PPL\(base\)\s*:\s*([0-9.]+)",
    "kld": r"Mean\s+KLD:\s*(-?[0-9.]+)",  # the reference against itself can print -0.000000
    "kld_se": r"Mean\s+KLD:\s*[0-9.]+\s*\S+\s*([0-9.]+)",  # standard error of the token mean, after "±"
    "kld_99": r"99\.0%\s+KLD:\s*([0-9.]+)",
    "same_top": r"Same top p:\s*([0-9.]+)",
    "ear": r"Mean\s+EAR:\s*([0-9.]+)",
    "ear_se": r"Mean\s+EAR:\s*[0-9.]+\s*\S+\s*([0-9.]+)",
}


# Multiple-choice sets prepared for llama-perplexity (ikawrakow/validation-datasets-for-llama.cpp), and how many
# tasks of each to score; HellaSwag is subsampled to keep each format to a few minutes.
TASKS = {"arc": ("arc-combined-validation.bin", 0), "mmlu": ("mmlu-validation.bin", 0),
         "hellaswag": ("hellaswag-validation.bin", 2000), "truthfulqa": ("truthful-qa-validation.bin", 0)}


def task_accuracy(gguf: Path, task: str, log: Path) -> dict:
    from huggingface_hub import hf_hub_download
    fname, n = TASKS[task]
    f = hf_hub_download("ikawrakow/validation-datasets-for-llama.cpp", fname, repo_type="dataset")
    limit = f"--multiple-choice-tasks {n} " if n else ""
    # -np 8: ARC has questions with five choices, and each choice is scored as its own parallel sequence
    out, _ = sh(f"{LLAMA}/build/bin/llama-perplexity -m {gguf} --multiple-choice -bf {f} {limit}-c 2048 -np 8 -ngl 99",
                log)
    m = re.search(r"Final result:\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
    if not m:
        return {"error": out[-500:]}
    # per-item correctness, recovered from the running accuracy printed after each item, for paired intervals
    items, prev = [], 0
    for k, acc in re.findall(r"^(\d+)\t([0-9.]+)$", out, re.M):
        c = round(int(k) * float(acc) / 100)
        items.append("1" if c > prev else "0")
        prev = c
    return {"acc": float(m.group(1)), "se": float(m.group(2)), "items": "".join(items)}


def parse(text: str) -> dict:
    out = {}
    for k, pat in STAT.items():
        m = re.search(pat, text)
        if m:
            out[k] = float(m.group(1))
    return out


def run(a):
    WORK.mkdir(parents=True, exist_ok=True)
    build_llama()
    commit = llama_commit()
    evtext = eval_raw(a.text)
    expect = json.loads(Path(a.expect).read_text()) if a.expect else {}

    def kld_base(name, gguf):
        """Logits of a bf16 reference; '-wiki' keeps the file names of runs made before --text existed."""
        kld = WORK / f"{name}-c{a.ctx}-n{a.chunks}{'' if a.text == 'wiki' else '-' + a.text}.kld"
        if not kld.exists():  # written under a private name and renamed when complete, so that a run stopped
            # half-way cannot leave a truncated file that a later run would take for a finished one
            tmp = kld.with_name(f"{kld.name}.p{os.getpid()}")
            sh(f"{LLAMA}/build/bin/llama-perplexity -m {gguf} -f {evtext} -c {a.ctx} --chunks {a.chunks} -ngl 99 "
               f"--kl-divergence-base {tmp}", WORK / f"{name}-{a.text}-kldbase.log")
            tmp.replace(kld)
        return kld

    if not a.self_ref:  # the reference is always the original's bf16 export, whatever --outtype the models use
        ref = to_gguf(a.base_name, a.base, expect.get(a.base_name), convert_args=a.convert_args)
        kld = kld_base(ref.name[:-len("-bf16.gguf")], ref)
    res = json.loads(Path(f"{OUT}/{a.tag}.json").read_text()) if Path(f"{OUT}/{a.tag}.json").exists() else {}
    for name, model in zip(a.names, a.models):
        src = to_gguf(name, model, expect.get(name), tok_from=a.base, convert_args=a.convert_args, outtype=a.outtype)
        ck = src.name[:-len(f"-{a.outtype}.gguf")]
        if a.self_ref:  # quantization error alone: each model against its own bf16 export
            kld = kld_base(ck, src)
        jobs = [("BF16", "")] + [(f, "") for f in a.formats] + [(f, "-imat") for f in a.imat_formats]
        for fmt, suffix in jobs:
            key = f"{name}/{fmt}{suffix}"
            todo = [t for t in a.tasks if "acc" not in res.get(key, {}).get("tasks", {}).get(t, {})]  # retry errors
            if key in res and not todo:
                continue
            q = src
            if fmt != "BF16":
                # a quant that is deleted after use is private to this process, so that two jobs on one machine
                # evaluating the same model and format cannot delete each other's file
                q = WORK / f"{ck}-{fmt}{suffix}{'' if a.keep else f'-p{os.getpid()}'}.gguf"
                if not q.exists():
                    im = ""
                    if suffix:
                        imf = imatrix(ck, src, a)
                        im = f"--imatrix {imf} " + imatrix_gaps(ck, src, imf)
                    sh(f"{LLAMA}/build/bin/llama-quantize {im}{src} {q} {fmt}", WORK / f"{ck}-{fmt}{suffix}-quantize.log")
            if key not in res:
                # -c must match the base file's context: llama-perplexity refuses a longer base context than its own
                out, secs = sh(f"{LLAMA}/build/bin/llama-perplexity -m {q} --kl-divergence-base {kld} --kl-divergence "
                               f"-c {a.ctx} -ngl 99", WORK / f"{ck}-{fmt}{suffix}-kld.log")
                r = parse(out)
                if "kld" not in r:
                    raise RuntimeError(f"no KL divergence in the output for {key}:\n{out[-1500:]}")
                r["kld_chunks"] = chunk_klds(out)
                if "ear" in r:
                    r["ear_chunks"] = chunk_ears(out)
                r["llama_commit"] = commit
                r["text"], r["ctx"], r["chunks"] = a.text, a.ctx, a.chunks
                r["file_bytes"] = q.stat().st_size
                r["secs"] = round(secs, 1)
                res[key] = r
            for t in todo:
                res[key].setdefault("tasks", {})[t] = task_accuracy(q, t, WORK / f"{ck}-{fmt}{suffix}-{t}.log")
            print(key, res[key], flush=True)
            dump(f"{OUT}/{a.tag}.json", res)
            if fmt != "BF16" and not a.keep:
                q.unlink(missing_ok=True)
    print("DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="reference model (not needed with --self_ref)")
    ap.add_argument("--base_name", default=None)
    ap.add_argument("--self_ref", action="store_true",
                    help="score each model against its own bf16 export, isolating quantization error from drift")
    ap.add_argument("--text", default="wiki", choices=["wiki", "fineweb", "fresh"],
                    help="evaluation text: WikiText-2 test, held-out FineWeb-Edu, or a fresh FineWeb-Edu region")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--formats", nargs="+",
                    default=["Q8_0", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_1", "Q4_0", "IQ4_NL", "IQ4_XS", "Q3_K_M"])
    ap.add_argument("--imat_formats", nargs="*", default=[],
                    help="formats to also build with an importance matrix computed from each model (key suffix -imat)")
    ap.add_argument("--imat_chunks", type=int, default=100)
    ap.add_argument("--tasks", nargs="*", default=[], choices=list(TASKS),
                    help="also score multiple-choice accuracy with llama-perplexity for every format")
    ap.add_argument("--expect", default="", help="JSON file {name: {file: sha256}} to verify downloads")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--convert_args", default="", help="extra arguments for convert_hf_to_gguf.py (e.g. --no-mtp)")
    ap.add_argument("--outtype", default="bf16", choices=["bf16", "f32"],
                    help="type of the unquantized GGUF each model is converted to and quantized from; f32 keeps a "
                         "checkpoint's sub-bf16 detail (the 'BF16' key then holds the f32 export)")
    run(ap.parse_args())
