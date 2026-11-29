"""Round 9: the improvements to zero-drift preparation on Qwen3-1.7B, against the pilot's recipe and Pre-SINQ
regenerated on the same hardware (plan: prereg/round10_plan.md).

llama.cpp's CUDA kernels differ slightly between GPU models, so each run is compared with the original scored on the
same GPU type: L40S (g6e machines) against llama/r7_stock.json and the library scores of real/r9 (or real/r7), H100
(p5 machines) against llama/r17.json and real/r17 (A100 and H100 agree to every printed digit there).

The primary measure is the geometric-mean advantage over all 30 exporters, with a 95% paired bootstrap interval over
evaluation windows. "Outside" aggregates the 18 exporters whose rule never appears in the realistic training formats:
the i-quants, the plain 3- and 2-bit k-quants, every importance-matrix format and bitsandbytes FP4.

  python scripts/analyze_r9.py [slots.json]      prints the table and writes results/r9_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT / "scripts"))
import revision as V  # noqa: E402
from analyze_r10 import Multi, analyse  # noqa: E402

R = ROOT / "results"
SLOT_RUNS = {"s00": ["F0_mixall_s1"], "s01": ["F1_real"], "s02": ["F2_scalegrad"], "s03": ["F3_awq"],
             "s04": ["F4_vo"], "s05": ["F5_imat"], "s06": ["F6_perm"], "s07": ["F7_wide_dro"], "s08": ["F8_stage2"],
             "s09": ["F9_teacher32"], "s10": ["C1_q4k_only"], "s11": ["C2_q40_only"],
             "s12": ["presinq17f", "F3b_presinq_init"],
             # round 9b (amendment 1): the base distribution with a gentler AWQ start and the scale gradient
             "b00": ["M_awq25"], "b01": ["M_sg"], "b02": ["M_sg_awq25"],
             "b03": ["F27"], "b04": ["M27"],  # amendment 2: the two qualifying options combined
             "b05": ["F_all"], "b06": ["M_all"],  # amendment 3: all three qualifying options
             "x01_q17_seed1": ["R_s1"], "x02_q17_seed2": ["R_s2"]}  # round 10: further seeds of the chosen recipe
OUTSIDE = {"IQ4_NL", "IQ4_XS", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K", "bitsandbytes fp4",
           "bitsandbytes fp4 double-quant"} | {k for k, s, _, _ in V.ROSTER if k.endswith("-imat")}


def sets(gpu: str) -> Multi:
    if gpu == "h100":
        return Multi(["llama/r17.json", "llama/r9.json"], ["real/r9", "real/r17"], "stock17")
    return Multi(["llama/r7_stock.json", "llama/r9.json"], ["real/r9", "real/r7", "real/r17"], "stock17")


def summarize(name: str, gpu: str, st: Multi | None = None) -> dict:
    st = st or sets(gpu)
    r = analyse(st, name)
    if not r:
        return {}
    out = [x["adv"] for x in r["rows"] if x["key"] in OUTSIDE]
    r["outside"] = V.geo(out)
    r["gpu"] = gpu
    tr = V.load(f"q17_{name}_train.json")
    if tr:
        r["fold_check"], r["block_range"], r["components"] = tr.get("fold_check"), tr.get("block_range"), \
            tr.get("components")
    num = V.load(f"numerics/r9_{name}.json").get("drift", {}).get(name, {})
    r["drift_web_bf16"] = num.get("web", {}).get("bf16 weights, bf16 autocast", {}).get("R", {}).get("kl")
    return r


def main():
    rows = {}
    for s, runs in SLOT_RUNS.items():
        gpu = "l40s"  # every round-9 run was trained and scored on an L40S machine
        for n in runs:
            r = summarize(n, gpu)
            if r:
                rows[n] = r
    pilot = Multi(["llama/r7_stock.json", "llama/r7.json"], ["real/r9", "real/r7", "real/r17"], "stock17")
    for n in ("A0_base", "D2_fps_norm_only", "D3_fps_norm_then_frd"):
        r = summarize(n, "l40s", pilot)
        if r:
            rows["pilot:" + n] = r
    (R / "r9_summary.json").write_text(json.dumps(rows, indent=1, default=str))
    f = lambda x: f"{x:6.3f}" if isinstance(x, float) and x == x else "   -  "  # noqa: E731
    print(f"{'run':24s} {'gpu':5s} {'drift':>7s} {'all30':>6s} {'95% CI':>15s} {'4-bit':>6s} {'<=3b':>6s} "
          f"{'imat':>6s} {'outsd':>6s} {'libs':>6s} {'reg':>3s}  worst")
    for n, r in sorted(rows.items(), key=lambda kv: -(kv[1]["all"] or 0)):
        ci = r.get("geo_ci") or (float("nan"), float("nan"))
        print(f"{n:24s} {r['gpu']:5s} {r['drift_llama'] or float('nan'):7.4f} {f(r['all'])} "
              f"[{ci[0]:.3f}, {ci[1]:.3f}] {f(r['four'])} {f(r['low'])} {f(r['imat'])} {f(r['outside'])} "
              f"{f(r['libs'])} {r['regress']:3d}  {r['worst']['exporter']} {r['worst']['adv']:.2f}")


if __name__ == "__main__":
    main()
