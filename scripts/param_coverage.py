"""Parameter coverage of format-randomized training on Qwen3 and Qwen3.5: which weights the training formats reach and
which ones exporters quantize. Reads only the safetensors headers (HTTP range requests), never the weights.

  python scripts/param_coverage.py results/qwen35/coverage.json Qwen/Qwen3-1.7B-Base Qwen/Qwen3.5-0.8B-Base ...
"""
import json
import math
import struct
import sys
import urllib.request


def get(url, rng=None):
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng}"} if rng else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def shapes(repo):
    base = f"https://huggingface.co/{repo}/resolve/main/"
    files = json.loads(get(f"https://huggingface.co/api/models/{repo}"))["siblings"]
    out = {}
    for f in (x["rfilename"] for x in files if x["rfilename"].endswith(".safetensors")):
        n = struct.unpack("<Q", get(base + f, "0-7"))[0]
        out.update({k: v["shape"] for k, v in json.loads(get(base + f, f"8-{7 + n}")).items() if k != "__metadata__"})
    return out


def coverage(repo):
    s = shapes(repo)
    lm = {k: v for k, v in s.items() if not any(x in k for x in ("visual", "vision", "mtp."))}  # text model only
    n = math.prod
    lin = {k: v for k, v in lm.items() if ".layers." in k and k.endswith(".weight") and len(v) == 2}
    fits = lambda v: v[0] % 128 == 0 and v[1] % 128 == 0  # the training targets: both dimensions divide 128
    layer = lambda k: k.split(".layers.")[1].split(".")[0]
    return {"model": repo, "total": sum(n(v) for v in lm.values()),
            "embedding": sum(n(v) for k, v in lm.items() if "embed_tokens" in k or "lm_head" in k),
            "decoder_linear": sum(n(v) for v in lin.values()),
            "trained_through_formats": sum(n(v) for v in lin.values() if fits(v)),
            "decoder_linear_not_reached": sum(n(v) for v in lin.values() if not fits(v)),
            "tensors_not_reached": sorted({k.split(".layers.")[1].split(".", 1)[1] for k, v in lin.items() if not fits(v)}),
            "linear_attention": sum(n(v) for k, v in lin.items() if "linear_attn" in k),
            "full_attention": sum(n(v) for k, v in lin.items() if "self_attn" in k),
            "mlp": sum(n(v) for k, v in lin.items() if ".mlp." in k),
            "layers_linear_attention": len({layer(k) for k in lin if "linear_attn" in k}),
            "layers_full_attention": len({layer(k) for k in lin if "self_attn" in k}),
            "tied_embeddings": not any("lm_head" in k for k in lm)}


if __name__ == "__main__":
    rows = [coverage(r) for r in sys.argv[2:]]
    json.dump(rows, open(sys.argv[1], "w"), indent=1)
    for r in rows:
        print(r["model"], {k: v for k, v in r.items() if k != "model"})
