"""Round 10: zero-drift preparation on every roster model, against the original scored on the same GPU type.

For each model the reference is the original's own export: from round 8 (scored on L40S machines) when the prepared
checkpoint was also scored on an L40S, otherwise the original rescored on the same machine ("<model>_orig_here").
The instruction-tuned Gemma models are also compared with Google's Q4_0 QAT releases, scored on the same machine.

  python scripts/analyze_r10.py [--tag r10] [--suffix _zd]      prints the table, writes results/<tag>_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper"))
import revision as V  # noqa: E402

R = ROOT / "results"
BASE = ["qwen35_2b", "qwen25_15b", "gemma4_e2b", "gemma3_1b", "granite41_3b", "granite33_2b", "smollm3_3b",
        "smollm2_17b", "mistral7b_v03", "olmo3_7b", "olmo2_7b", "qwen3_8b"]
IT = {"gemma3_1b_it": "gemma3_1b_qat", "gemma4_e2b_it": "gemma4_e2b_qat"}


class Multi(V.Set):
    """A Set whose library records may live in several folders (the original's in round 8, the rest here)."""

    def __init__(self, llama, real_dirs, ref, rref=None):
        super().__init__(llama, [], real_dirs[0], ref, rref)
        self.real_dirs = real_dirs

    def rec(self, name, key, src):
        if src == "llama":
            return self.l.get(f"{name}/{key}", {})
        for d in self.real_dirs:
            r = V.load(f"{d}/{name}.json")
            if key in r:
                return r[key]
        return {}

    def D(self, name, src):
        if src == "llama":
            return self.l.get(f"{name}/BF16", {}).get("kld", V.NAN)
        return self.rec(name, "fp", "real").get("kl", V.NAN)


def analyse(st: Multi, name: str) -> dict:
    s = V.summary(st, name)
    if not s:
        return {}
    keys = [(k, src) for k, src, _, _ in V.ROSTER]
    bs = V.bootstrap(st, name, keys, b=1000)
    rows = []
    for key, src, tier, _ in V.ROSTER:
        e0, e = st.E(st.ref, key, src), st.E(name, key, src)
        if V.ok(e0) and V.ok(e) and e > 0:
            rows.append({"key": key, "src": src, "tier": tier, "E0": e0, "E": e, "adv": e0 / e})
    lib = [r for r in rows if r["src"] == "real"]
    llama = [r for r in rows if r["src"] == "llama"]
    imat = [r for r in llama if r["key"].endswith("-imat")]
    worst = min(rows, key=lambda r: r["adv"])
    return {"drift_llama": st.D(name, "llama"), "drift_py": st.D(name, "real"), "n": len(rows),
            "all": s["all"]["adv"], "four": s.get("four", {}).get("adv"), "low": s.get("low", {}).get("adv"),
            "high": s.get("high", {}).get("adv"), "llama": V.geo([r["adv"] for r in llama]),
            "imat": V.geo([r["adv"] for r in imat]), "libs": V.geo([r["adv"] for r in lib]),
            "wins": sum(r["adv"] > 1 for r in rows), "regress": s["all"]["regress"],
            "worst": {"exporter": worst["key"], "adv": worst["adv"]},
            "geo_ci": bs.get("geo", {}).get("ci"), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r10")
    ap.add_argument("--suffix", default="_zd")
    a = ap.parse_args()
    here = V.load(f"llama/{a.tag}.json")
    out = {}
    for m in BASE + list(IT):
        name = m + a.suffix
        if f"{name}/Q4_K_M" not in here:
            continue
        local = f"{m}_orig_here/Q4_K_M" in here
        ref = f"{m}_orig_here" if local else m
        # references: round-8 originals and the round-10 reference slots (Qwen3-8B, instruct models), both on L40S
        st = Multi(["llama/r8_orig.json", "llama/r10ref.json", f"llama/{a.tag}.json"],
                   [f"real/{a.tag}", "real/r10ref", "real/r8_orig"], ref, rref=m)
        out[m] = analyse(st, name)
        out[m]["reference"] = "same machine" if local else "round 8 (L40S)"
        tr = V.load(f"{a.tag}_{name}_train.json")  # which rescaling families the function-preservation check kept
        out[m]["components"], out[m]["selftest"] = tr.get("components"), tr.get("selftest_ok")
        if m == "qwen3_8b" and "qwen3_8b_ps_zd/Q4_K_M" in here:  # zero-drift preparation started from Pre-SINQ
            out[m]["stack_vs_orig"] = analyse(st, "qwen3_8b_ps_zd")
            h2h = Multi(["llama/r10ref.json", f"llama/{a.tag}.json"], [f"real/{a.tag}", "real/r10ref"],
                        "qwen3_8b_presinq5k")
            out[m]["stack_vs_presinq"] = analyse(h2h, "qwen3_8b_ps_zd")
        if m == "qwen3_8b":  # the archived 5,000-row Pre-SINQ checkpoint against the same original, and head to head
            out[m]["presinq_vs_orig"] = analyse(st, "qwen3_8b_presinq5k")
            h2h = Multi(["llama/r10ref.json", f"llama/{a.tag}.json"], [f"real/{a.tag}", "real/r10ref"],
                        "qwen3_8b_presinq5k")
            out[m]["zd_vs_presinq"] = analyse(h2h, name)
        if m in IT:  # Google's QAT release against the same original, and head to head with it
            q = IT[m]
            out[m]["qat_vs_orig"] = analyse(st, q)
            h2h = Multi(["llama/r10ref.json", f"llama/{a.tag}.json"], [f"real/{a.tag}", "real/r10ref"], q)
            out[m]["zd_vs_qat"] = analyse(h2h, name)
    (R / f"{a.tag}_summary.json").write_text(json.dumps(out, indent=1, default=str))
    f = lambda x: f"{x:6.3f}" if isinstance(x, float) and x == x else "   -  "  # noqa: E731
    print(f"{'model':16s} {'drift':>8s} {'all':>6s} {'4-bit':>6s} {'<=3b':>6s} {'imat':>6s} {'libs':>6s} "
          f"{'wins':>5s} {'reg':>3s}  worst            95% CI (all)")
    for m, r in out.items():
        if not r:
            continue
        ci = r.get("geo_ci") or (float("nan"), float("nan"))
        print(f"{m:16s} {r['drift_llama']:8.5f} {f(r['all'])} {f(r['four'])} {f(r['low'])} {f(r['imat'])} "
              f"{f(r['libs'])} {r['wins']:3d}/{r['n']:<2d} {r['regress']:3d}  {r['worst']['exporter']:14s} "
              f"{r['worst']['adv']:.2f}  [{ci[0]:.3f}, {ci[1]:.3f}]")
        for k in ("qat_vs_orig", "zd_vs_qat", "presinq_vs_orig", "zd_vs_presinq", "stack_vs_orig", "stack_vs_presinq"):
            if r.get(k):
                q = r[k]
                print(f"  {k:14s} {q['drift_llama']:8.5f} {f(q['all'])} {f(q['four'])} {f(q['low'])} "
                      f"{f(q['imat'])} {f(q['libs'])} {q['wins']:3d}/{q['n']:<2d} {q['regress']:3d}")


if __name__ == "__main__":
    main()
