"""Instruction following (IFEval) of checkpoints after a native llama.cpp export.

Each checkpoint is converted and quantized exactly as in llama_eval (same build, same importance-matrix text and
settings), served with llama-server, which applies the chat template stored in the GGUF, and scored with
lm-evaluation-harness through its OpenAI-compatible chat interface: greedy decoding, up to 1,280 new tokens, the
harness's own IFEval configuration. The BF16 export of each checkpoint goes through the same path, so that the
server can be compared with the unquantized transformers evaluation and every quantized result has a reference
evaluated identically.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from .common import dump
from .llama_eval import LLAMA, OUT, PY, WORK, build_llama, imatrix, imatrix_gaps, llama_commit, sh, to_gguf


def build_server():
    build_llama()
    if not (LLAMA / "build/bin/llama-server").exists():
        sh(f"cd {LLAMA} && cmake --build build -j 24 --target llama-server")


def chat_template(gguf: Path) -> str:
    """The chat template stored in a GGUF; serving without one would fall back to a generic template."""
    try:
        import gguf as g
    except ImportError:
        import sys
        sys.path.insert(0, str(LLAMA / "gguf-py"))
        import gguf as g
    f = g.GGUFReader(str(gguf)).fields.get("tokenizer.chat_template")
    if f is None:
        raise RuntimeError(f"{gguf} has no chat template")
    return bytes(f.parts[f.data[0]]).decode()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(gguf: Path, log: Path, parallel: int, ctx_per_slot: int):
    port = free_port()
    # thinking stays off, as the transformers evaluation leaves it (the templates' default); reasoning text, if any
    # appeared, would stay in the reply rather than being stripped
    cmd = [str(LLAMA / "build/bin/llama-server"), "-m", str(gguf), "-ngl", "99", "--host", "127.0.0.1",
           "--port", str(port), "-np", str(parallel), "-c", str(parallel * ctx_per_slot), "--jinja",
           "--chat-template-kwargs", '{"enable_thinking": false}', "--reasoning-format", "none",
           "--temp", "0", "--seed", "0"]
    f = open(log, "w")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        if p.poll() is not None:
            raise RuntimeError(f"llama-server exited ({p.returncode}); see {log}:\n{log.read_text()[-2000:]}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return p, url
        except OSError:
            pass
        time.sleep(1)
    p.kill()
    raise RuntimeError(f"llama-server did not become healthy; see {log}")


def items_from_samples(path) -> dict:
    """Per-prompt [strict, loose, instructions followed strictly, loosely], as scripts/ifeval_paired.py reads them."""
    out = {}
    for line in open(path):
        d = json.loads(line)
        out[str(d["doc_id"])] = [int(d["prompt_level_strict_acc"]), int(d["prompt_level_loose_acc"]),
                                 int(sum(d["inst_level_strict_acc"])), int(sum(d["inst_level_loose_acc"]))]
    return out


def results_of(out_dir: Path) -> dict:
    f = sorted(out_dir.rglob("results_*.json"))[-1]
    r = json.loads(f.read_text())["results"]["ifeval"]
    return {k.split(",")[0]: v for k, v in r.items() if k.endswith(",none") and "stderr" not in k}


def run(a):
    WORK.mkdir(parents=True, exist_ok=True)
    build_server()
    commit = llama_commit()
    expect = json.loads(Path(a.expect).read_text()) if a.expect else {}
    tag = Path(f"{OUT}/{a.tag}.json")
    res = json.loads(tag.read_text()) if tag.exists() else {}
    for name, model in zip(a.names, a.models):
        src = to_gguf(name, model, expect.get(name), tok_from=a.base, convert_args=a.convert_args)
        ck = src.name[:-len("-bf16.gguf")]
        tmpl = chat_template(src)
        res.setdefault("_templates", {})[name] = {"sha1": __import__("hashlib").sha1(tmpl.encode()).hexdigest(),
                                                  "chars": len(tmpl)}
        for fmt, suffix in [(f, "") for f in a.formats] + [(f, "-imat") for f in a.imat_formats]:
            key = f"{name}/{fmt}{suffix}"
            if key in res:
                continue
            q = src
            if fmt != "BF16":
                q = WORK / f"{ck}-{fmt}{suffix}-p{os.getpid()}.gguf"
                im = ""
                if suffix:
                    imf = imatrix(ck, src, a)
                    im = f"--imatrix {imf} " + imatrix_gaps(ck, src, imf)
                sh(f"{LLAMA}/build/bin/llama-quantize {im}{src} {q} {fmt}", WORK / f"{ck}-{fmt}{suffix}-quantize.log")
            slog = WORK / f"{ck}-{fmt}{suffix}-server.log"
            proc, url = serve(q, slog, a.parallel, a.ctx_per_slot)
            out_dir = Path(f"{OUT}/ifeval_gguf/{a.family}/{name}_{fmt}{suffix}")
            t = time.time()
            try:
                sh(f"{PY} -m lm_eval --model local-chat-completions --model_args "
                   f"model={name},base_url={url}/v1/chat/completions,num_concurrent={a.parallel},max_retries=3,"
                   f"tokenized_requests=False,timeout=1800 --tasks ifeval --apply_chat_template "
                   f"--output_path {out_dir} --log_samples", WORK / f"{ck}-{fmt}{suffix}-lmeval.log")
            finally:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
            server_log = slog.read_text(errors="replace")
            samples = sorted(out_dir.rglob("samples_ifeval_*.jsonl"))[-1]
            r = results_of(out_dir) | {
                "file_bytes": q.stat().st_size, "secs": round(time.time() - t, 1), "llama_commit": commit,
                # a doubled BOS token would make the server path differ from the transformers evaluation
                "double_bos_warnings": server_log.count("2 BOS tokens"),
                "samples": str(samples), "items": items_from_samples(samples)}
            res[key] = r
            print(key, r, flush=True)
            dump(tag, res)
            if fmt != "BF16":
                q.unlink(missing_ok=True)
    print("DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="original checkpoint (tokenizer and template source for prepared ones)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--family", required=True, help="subdirectory for the harness outputs, e.g. gemma3_1b")
    ap.add_argument("--formats", nargs="+", default=["BF16", "Q4_0"])
    ap.add_argument("--imat_formats", nargs="*", default=["Q4_K_M"])
    ap.add_argument("--imat_chunks", type=int, default=100)
    ap.add_argument("--ctx", type=int, default=512, help="context of the importance-matrix run, as in llama_eval")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--ctx_per_slot", type=int, default=4096)
    ap.add_argument("--expect", default="")
    ap.add_argument("--convert_args", default="")
    ap.add_argument("--tag", required=True)
    run(ap.parse_args())
