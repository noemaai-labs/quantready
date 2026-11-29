"""Uncertainty checks for the zero-drift headline results, from the round-10 records already collected.

1. For every roster model, the geometric-mean advantage over all 30 exporters with the llama.cpp windows resampled
   by WikiText article (whole articles) instead of by window, the stricter of the two intervals.
2. On Qwen3-8B, the comparison with Pre-SINQ with and without the two bitsandbytes double-quantization settings, each
   with a 95% paired bootstrap interval over evaluation windows.

  python scripts/zd_uncertainty.py        writes results/r10_uncertainty.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT / "scripts"))
import revision as V  # noqa: E402
from analyze_r10 import BASE, IT, Multi  # noqa: E402

R = ROOT / "results"
DQ = ("bitsandbytes nf4 double-quant", "bitsandbytes fp4 double-quant")


def summary(r: dict) -> dict:
    return {"adv": r["geo"]["adv"], "ci": list(r["geo"]["ci"])}


def main() -> None:
    here = V.load("llama/r10.json")
    keys = [(k, src) for k, src, _, _ in V.ROSTER]
    arts = V.wiki_articles(100)
    out = {"articles": len(arts), "models": {}}
    for m in BASE + list(IT):
        name = m + "_zd"
        if f"{name}/Q4_K_M" not in here:
            continue
        ref = f"{m}_orig_here" if f"{m}_orig_here/Q4_K_M" in here else m
        st = Multi(["llama/r8_orig.json", "llama/r10ref.json", "llama/r10.json"], ["real/r10", "real/r10ref", "real/r8_orig"],
                   ref, rref=m)
        win = V.bootstrap_scheme(st, name, keys, {"llama": ("window",), "real": ("window",)}, b=1000)
        art = V.bootstrap_scheme(st, name, keys, {"llama": ("cluster", arts), "real": ("window",)}, b=1000)
        if win and art:
            out["models"][m] = {"window": summary(win), "article": summary(art)}
        if m == "qwen3_8b":
            h2h = Multi(["llama/r10ref.json", "llama/r10.json"], ["real/r10", "real/r10ref"], "qwen3_8b_presinq5k")
            nodq = [k for k in keys if k[0] not in DQ]
            ps = {}
            for lab, s, nm, kk in (("zd_all", st, name, keys), ("zd_nodq", st, name, nodq),
                                   ("presinq_all", st, "qwen3_8b_presinq5k", keys),
                                   ("presinq_nodq", st, "qwen3_8b_presinq5k", nodq),
                                   ("h2h_all", h2h, name, keys), ("h2h_nodq", h2h, name, nodq)):
                r = V.bootstrap_scheme(s, nm, kk, {"llama": ("window",), "real": ("window",)}, b=1000)
                ps[lab] = summary(r) | {"n": len([k for k in r if k not in ("geo", "min_lower")]),
                                        "wins": sum(v["adv"] > 1 for k, v in r.items() if k not in ("geo", "min_lower"))}
            out["presinq8b"] = ps
    (R / "r10_uncertainty.json").write_text(json.dumps(out, indent=1))
    for m, v in out["models"].items():
        print(f"{m:16s} window {v['window']['adv']:.3f} [{v['window']['ci'][0]:.3f}, {v['window']['ci'][1]:.3f}]"
              f"   article [{v['article']['ci'][0]:.3f}, {v['article']['ci'][1]:.3f}]")
    for k, v in out.get("presinq8b", {}).items():
        print(f"{k:14s} {v['adv']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]  n={v['n']} wins={v['wins']}")


if __name__ == "__main__":
    main()
