"""Tables and figures of zero-drift preparation (rounds 9 and 10), from results/r9_summary.json and
results/r10_summary.json (written by scripts/analyze_r9.py and scripts/analyze_r10.py).

  python build_zd.py      (run from paper/, after the two analysis scripts)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
R = ROOT / "results"
TAB = PAPER / "tables"
FIG = PAPER / "figures"
NAN = float("nan")


def load(name: str) -> dict:
    p = R / name
    return json.loads(p.read_text()) if p.exists() else {}


def write(name: str, text: str) -> None:
    (TAB / f"{name}.tex").write_text(text)
    print("wrote table", name)


def f2(x, nd=2):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and x == x else "--"


def adv(x):
    return f"{x:.2f}$\\times$" if isinstance(x, (int, float)) and x == x else "--"


R9_ROWS = [  # (summary key, label, what changes)
    ("pilot:D2_fps_norm_only", "Pilot recipe", "63 formats, seed 0"),
    ("F0_mixall_s1", "Pilot recipe", "63 formats, seed 1"),
    ("F1_real", "Realistic formats", "row formats and k-quants"),
    ("F2_scalegrad", "+ scale gradient", "gradient through block scales"),
    ("F3_awq", "+ AWQ start", "activation-aware initial factors"),
    ("F4_vo", "+ value/output", "fourth rescaling family"),
    ("F5_imat", "+ imatrix k-quants", "importance-weighted Q4\\_K"),
    ("F6_perm", "+ channel order", "MLP channels sorted after folding"),
    ("F7_wide_dro", "+ wide, DRO", "bounds $[1/16, 16]$, worst family"),
    ("F9_teacher32", "+ fp32 teacher", "teacher on the student's path"),
    ("C1_q4k_only", "Q4\\_K only", "one format (control)"),
    ("C2_q40_only", "Q4\\_0 only", "one format (control)"),
    ("M_awq25", "+ gentle AWQ start", "AWQ exponent 0.25, 63 formats"),
    ("M_sg", "+ scale gradient", "on the 63-format distribution"),
    ("M_sg_awq25", "+ both", "scale gradient and gentle start"),
    ("F27", "Combined", "scale gradient, wide bounds, DRO"),
    ("M27", "Combined", "the same, 63 formats"),
    ("F_all", "All three", "realistic formats"),
    ("M_all", "All three", "63 formats"),
    ("presinq17f", "Pre-SINQ", "training-free, 5{,}000 rows"),
    ("F3b_presinq_init", "Pre-SINQ + \\zd{}", "realistic formats from Pre-SINQ"),
    ("F8_stage2", "\\zd{}+", "low-bit second stage, anchored"),
]


def r9_table():
    s = load("r9_summary.json")
    lines = []
    for key, label, what in R9_ROWS:
        r = s.get(key)
        if not r:
            continue
        ci = r.get("geo_ci") or (NAN, NAN)
        lines.append(" & ".join([label, what, f"{r['drift_llama']:.4f}" if r.get("drift_llama") == r.get("drift_llama")
                                 and r.get("drift_llama") is not None else "--",
                                 f"{adv(r['all'])} [{f2(ci[0])}, {f2(ci[1])}]", adv(r.get("four")),
                                 adv(r.get("low")), adv(r.get("imat")), adv(r.get("outside")), adv(r.get("libs")),
                                 f"{r['wins']}/{r['n']}" if r.get("wins") is not None else "--"]) + r" \\")
    write("zd_ablation", r"""\begin{table*}[t]
\centering
\caption{Zero-drift preparation of Qwen3-1.7B: the pilot recipe, the realistic format distribution and each proposed
change on top of it, two single-format controls, Pre-SINQ with its documented calibration, and the drift-spending
second stage. Advantage over the original's own exports (geometric mean, with a 95\% paired bootstrap interval for all
30 exporters) and the number of exporters improved, every run scored against the original on the same GPU type.
``Outside'' covers the 18 exporters whose
rule never appears in the realistic training formats (i-quants, plain 3- and 2-bit k-quants, every
importance-matrix format, bitsandbytes FP4).}
\label{tab:zd-ablation}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcccccccc}
\toprule
Run & Change & Drift & All 30 & 4-bit & $\le$3-bit & imatrix & Outside & Libraries & Improved \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


SHORT_ROWS = [("pilot:D2_fps_norm_only", "63 formats (pilot)"), ("F1_real", "Realistic formats"),
              ("C2_q40_only", "Q4\\_0 only"), ("F2_scalegrad", "+ scale gradient"), ("F3_awq", "+ AWQ start"),
              ("M_awq25", "+ gentle AWQ start"), ("F7_wide_dro", "+ wide bounds, DRO"), ("F_all", "All three (recipe)"),
              ("F8_stage2", "+ drift-spending stage")]


def r9_short():
    """The ablation condensed for the ICML main body, with drift-paying FRD and Pre-SINQ (A100 build) for reference."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from analyze_r10 import Multi, analyse
    s9 = load("r9_summary.json")
    st = Multi(["llama/r17.json"], ["real/r17"], "stock17")
    ext = [("Anchored \\method{}", analyse(st, "FRDa_s0")), ("Pre-SINQ (200 rows)", analyse(st, "presinq17"))]
    lines, rows = [], []
    for lab, r in [(lab, s9.get(k, {})) for k, lab in SHORT_ROWS] + [(("\\midrule " if i == 0 else "") + lab, r)
                                                                     for i, (lab, r) in enumerate(ext)]:
        if not r or not r.get("all"):
            continue
        rows.append((lab, r))
    best = {c: max(r.get(c) or 0 for _, r in rows) for c in ("all", "low", "imat", "libs")}
    for lab, r in rows:
        cell = lambda c: bold(adv(r.get(c)), (r.get(c) or 0) >= best[c] - 1e-9)  # noqa: E731
        lines.append(" & ".join([lab, f"{abs(r['drift_llama']):.3f}" if r.get("drift_llama") is not None else "--",
                                 cell("all"), cell("low"), cell("imat"), cell("libs"),
                                 f"{r['wins']}/{r['n']}" if r.get("wins") is not None else "--"]) + r" \\")
    write("zd_ablation_short", r"""\begin{table}[t]
\centering
\caption{Zero-drift preparation of Qwen3-1.7B: geometric-mean advantage over the original's exports, and the number of
the 30 exporters improved; the best value of each column is in bold. Below the rule, drift-paying \method{} and
Pre-SINQ, each against the original on its own hardware.}
\label{tab:zdshort}
\small
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{lcccccc}
\toprule
Run & Drift & All 30 & $\le$3-bit & imatrix & Libs & Improved \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


LABELS = {"qwen3_17": "Qwen3\n1.7B", "qwen3_8b": "Qwen3\n8B", "qwen35_2b": "Qwen3.5\n2B", "qwen25_15b": "Qwen2.5\n1.5B",
          "gemma4_e2b": "Gemma 4\nE2B", "gemma3_1b": "Gemma 3\n1B", "granite41_3b": "Granite\n4.1 3B",
          "granite33_2b": "Granite\n3.3 2B", "smollm3_3b": "SmolLM3\n3B", "smollm2_17b": "SmolLM2\n1.7B",
          "mistral7b_v03": "Mistral\n7B", "olmo3_7b": "OLMo 3\n7B", "olmo2_7b": "OLMo 2\n7B",
          "gemma3_1b_it": "Gemma 3\n1B-it", "gemma4_e2b_it": "Gemma 4\nE2B-it"}
EXP_NAMES = {"bitsandbytes nf4": "bnb NF4", "bitsandbytes nf4 double-quant": "bnb NF4 (dq)",
             "bitsandbytes fp4": "bnb FP4", "bitsandbytes fp4 double-quant": "bnb FP4 (dq)",
             "hqq 4-bit g64": "HQQ 4-bit", "hqq 3-bit g64": "HQQ 3-bit", "mlx affine 4-bit g64": "MLX 4-bit",
             "mlx affine 3-bit g64": "MLX 3-bit"}


def roster_columns(r9_key: str):
    """(label, {(exporter, source): advantage}) for every prepared model, then Google's QAT releases."""
    r9, r10 = load("r9_summary.json"), load("r10_summary.json")
    cols = []
    if r9.get(r9_key):
        cols.append((LABELS["qwen3_17"], {(x["key"], x["src"]): x["adv"] for x in r9[r9_key]["rows"]}))
    for m, lab in LABELS.items():
        if m in r10 and r10[m].get("rows"):
            cols.append((lab, {(x["key"], x["src"]): x["adv"] for x in r10[m]["rows"]}))
    qat = []
    for m in ("gemma3_1b_it", "gemma4_e2b_it"):
        q = r10.get(m, {}).get("qat_vs_orig")
        if q and q.get("rows"):
            qat.append((LABELS[m].replace("\n", "\nQAT "), {(x["key"], x["src"]): x["adv"] for x in q["rows"]}))
    return cols, qat


def roster_figure(r9_key: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import revision as V
    cols, qat = roster_columns(r9_key)
    if not cols:
        return
    allc = cols + qat
    rows = [(k, s) for k, s, _, _ in V.ROSTER]
    M = [[c.get(r, NAN) for _, c in allc] for r in rows]
    cmap = LinearSegmentedColormap.from_list("adv", ["#b2452f", "#f0efec", "#2f6f9f"])
    fig, ax = plt.subplots(figsize=(7.1, 7.3))
    Z = [[math.log2(v) if v == v and v > 0 else NAN for v in r] for r in M]
    im = ax.imshow(Z, cmap=cmap, vmin=-2, vmax=2, aspect="auto")
    for i, r in enumerate(M):
        for j, v in enumerate(r):
            txt, col = ("--", "#8a8a86") if v != v else (f"{v:.2f}", "white" if abs(math.log2(v)) > 1.25 else "#1a1a19")
            ax.text(j, i, txt, ha="center", va="center", fontsize=4.9, color=col)
    ax.set_xticks(range(len(allc)))
    ax.set_xticklabels([c[0] for c in allc], fontsize=4.6)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([EXP_NAMES.get(k, k.replace("-imat", " (im.)")) for k, _ in rows], fontsize=6.0)
    for y in (11.5, 21.5):
        ax.axhline(y, color="white", lw=2.5)
    if qat:
        ax.axvline(len(cols) - 0.5, color="#1a1a19", lw=1.2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.012, ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"], fontsize=6.0)
    cb.set_label("advantage over the original (log scale)", fontsize=6.0)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "zd_roster.pdf")
    plt.close(fig)
    print("wrote figure zd_roster")


def summary_figure(r9_key: str):
    """The headline results at a glance: (a) every base model of the roster, (b) the instruction-tuned Gemma models
    against Google's QAT releases, (c) Qwen3-8B against Pre-SINQ. Bars start at parity with the original's own export."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r9, r10 = load("r9_summary.json"), load("r10_summary.json")
    blue, red, grey, ink = "#2f6f9f", "#b2452f", "#a9a8a3", "#1a1a19"
    base = [("Qwen3 1.7B", r9.get(r9_key, {}))] + [(lab.replace(" (hybrid)", ""), r10.get(k, {}))
                                                    for k, lab, gen in ROSTER_ROWS if gen != "instruct"]
    base = sorted([(lab, r) for lab, r in base if r.get("all")], key=lambda x: x[1]["all"])
    if not base:
        return
    fig = plt.figure(figsize=(7.0, 2.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 0.98, 1.0], wspace=0.4, left=0.105, right=0.995, top=0.88, bottom=0.24)

    def tidy(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#6f6e6a"); ax.spines[side].set_linewidth(0.6)
        ax.tick_params(length=2, width=0.6, labelsize=6.3, colors=ink)

    # (a) every base model
    ax = fig.add_subplot(gs[0])
    ys = range(len(base))
    vals = [r["all"] for _, r in base]
    ax.barh(ys, [v - 1 for v in vals], left=1, height=0.68, color=blue)
    for y, (lab, r) in zip(ys, base):
        ci = r.get("geo_ci") or (r["all"], r["all"])
        ax.plot(ci, [y, y], color=ink, lw=0.7, solid_capstyle="butt")
        ax.text(max(ci[1], r["all"]) + 0.025, y, f"{r['all']:.2f}$\\times$", va="center", ha="left", fontsize=5.8, color=ink)
    ax.axvline(1, color=ink, lw=0.8)
    ax.set_yticks(list(ys)); ax.set_yticklabels([lab for lab, _ in base])
    ax.set_xlim(0.94, max(vals) + 0.3); ax.set_ylim(-0.6, len(base) - 0.4)
    ax.set_xticks([1.0, 1.5, 2.0]); ax.set_xticklabels(["1 (parity)", "1.5", "2"])
    ax.set_xlabel("advantage over the original's own exports\n(geometric mean, 30 exporters)", fontsize=6.3, color=ink)
    ax.set_title(f"(a) One recipe, {len(base)} models: every model improves", fontsize=6.9, fontweight="bold", loc="left",
                 color=ink, pad=5)
    tidy(ax)

    def pairs(ax, groups, a_vals, b_vals, a_lab, a_col, title, ylim):
        w = 0.36
        xs = range(len(groups))
        for i in xs:
            for v, dx, col in ((a_vals[i], -w / 2, a_col), (b_vals[i], w / 2, blue)):
                ax.bar(i + dx, v - 1, bottom=1, width=w * 0.94, color=col)
                ax.text(i + dx * 1.55, v + (0.025 if v >= 1 else -0.025) * (ylim[1] - ylim[0]), f"{v:.2f}$\\times$",
                        ha="center", va="bottom" if v >= 1 else "top", fontsize=5.7, color=ink)
        ax.axhline(1, color=ink, lw=0.8)
        ax.set_xticks(list(xs)); ax.set_xticklabels(groups)
        ax.set_xlim(-0.6, len(groups) - 0.4); ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=6.9, fontweight="bold", loc="left", color=ink, pad=5)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=a_col), plt.Rectangle((0, 0), 1, 1, color=blue)],
                  labels=[a_lab, "ZD-FRD (ours)"], fontsize=5.8, frameon=False, loc="upper left", handlelength=1.0,
                  handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)
        tidy(ax)

    # (b) against Google's QAT releases
    it = [(m, lab) for m, lab in (("gemma3_1b_it", "Gemma 3 1B-it"), ("gemma4_e2b_it", "Gemma 4 E2B-it"))
          if r10.get(m, {}).get("qat_vs_orig")]
    if it:
        ax = fig.add_subplot(gs[1])
        pairs(ax, [f"{lab}\n(ours closer\nunder {r10[m]['zd_vs_qat']['wins']} of {r10[m]['zd_vs_qat']['n']})"
                   for m, lab in it],
              [r10[m]["qat_vs_orig"]["all"] for m, _ in it], [r10[m]["all"] for m, _ in it],
              "Google QAT release", red, "(b) Against Google's QAT", (0.5, 1.95))
        ax.tick_params(axis="x", labelsize=5.9)
        ax.set_yticks([0.5, 1.0, 1.5]); ax.set_yticklabels(["0.5", "1", "1.5"])
        ax.set_ylabel("advantage over the original", fontsize=6.3, color=ink)
    # (c) against Pre-SINQ on Qwen3-8B
    q8 = r10.get("qwen3_8b", {})
    ps = q8.get("presinq_vs_orig", {})
    if ps.get("all"):
        ax = fig.add_subplot(gs[2])
        pairs(ax, ["llama.cpp\n(22)", "libraries\n(8)", "all 30\nexporters"], [ps["llama"], ps["libs"], ps["all"]],
              [q8["llama"], q8["libs"], q8["all"]], "Pre-SINQ", grey, "(c) Against Pre-SINQ, Qwen3-8B", (0.9, 3.45))
        ax.set_yticks([1.0, 2.0, 3.0]); ax.set_yticklabels(["1", "2", "3"])
    fig.savefig(FIG / "zd_summary.pdf")
    plt.close(fig)
    print("wrote figure zd_summary")


ROSTER_ROWS = [  # (summary key, label, family generation)
    ("qwen3_8b", "Qwen3 8B", "current"), ("qwen35_2b", "Qwen3.5 2B (hybrid)", "current"),
    ("qwen25_15b", "Qwen2.5 1.5B", "previous"), ("gemma4_e2b", "Gemma 4 E2B", "current"),
    ("gemma3_1b", "Gemma 3 1B", "previous"), ("granite41_3b", "Granite 4.1 3B", "current"),
    ("granite33_2b", "Granite 3.3 2B", "previous"), ("smollm3_3b", "SmolLM3 3B", "current"),
    ("smollm2_17b", "SmolLM2 1.7B", "previous"), ("olmo3_7b", "OLMo 3 7B", "current"),
    ("olmo2_7b", "OLMo 2 7B", "previous"), ("mistral7b_v03", "Mistral 7B v0.3", "previous"),
    ("gemma3_1b_it", "Gemma 3 1B-it", "instruct"), ("gemma4_e2b_it", "Gemma 4 E2B-it", "instruct")]


def rerun_models():
    """Roster models whose evaluated factors were not kept: (reproduced by a same-seed rerun, rerun collapsed)."""
    rf = load("llama/r10f.json")
    names = {k.split("/")[0].replace("_zd_rerun", "") for k in rf if "/" in k}
    ok, lost = set(), set()
    for n in names:
        h = load(f"r10f_{n}_zd_train.json").get("hist") or []
        (lost if h and max(max(x["q"].values()) for x in h if "q" in x) > 0.5 else ok).add(n)
    return ok, lost


def roster_table():
    r9, r10 = load("r9_summary.json"), load("r10_summary.json")
    rows = [("Qwen3 1.7B", r9.get(RECIPE, {}))] + [(lab, r10.get(k, {})) for k, lab, _ in ROSTER_ROWS]
    lines = []
    rerun, lost = rerun_models()
    keys = {lab: k for k, lab, _ in ROSTER_ROWS}
    for lab, r in rows:
        if not r.get("all"):
            continue
        ci = r.get("geo_ci") or (NAN, NAN)
        comps = r.get("components") or {}
        mark = "$^\\dagger$" if keys.get(lab) in rerun else "$^\\ddagger$" if keys.get(lab) in lost else ""
        lines.append(" & ".join([lab + mark, f"{abs(r['drift_llama']):.4f}" if r.get("drift_llama") is not None else "--",
                                 f"{adv(r['all'])} [{f2(ci[0])}, {f2(ci[1])}]", adv(r.get("four")), adv(r.get("low")),
                                 adv(r.get("imat")), adv(r.get("libs")), f"{r.get('wins', '--')}/{r.get('n', '--')}",
                                 f"{short_exp(r['worst']['exporter'])} ({r['worst']['adv']:.2f})"])
                     + r" \\")
    write("zd_roster", r"""\begin{table*}[t]
\centering
\caption{Zero-drift preparation with the selected recipe on every model of the roster, unchanged: drift of the bf16
export, geometric-mean advantage over the original's own exports with a 95\% paired bootstrap interval over all 30
exporters, per precision tier, under the importance-matrix formats and the data-free libraries, the number of
exporters improved, and the weakest exporter. Each model is scored against its original exported on the same GPU type.
$^{\dagger,\ddagger}$Archived factors come from a rerun (\S\ref{sec:zd}, \S\ref{sec:zd-limits}).}
\label{tab:zd-roster}
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccccl}
\toprule
Model & Drift & All 30 & 4-bit & $\le$3-bit & imatrix & Libraries & Improved & Weakest \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


IF_FORMATS = ["BF16", "Q4_0", "Q4_K_M", "Q4_K_M-imat", "IQ4_XS-imat"]


def paired_diff(a: dict, b: dict, col: int = 0, n_boot: int = 2000, seed: int = 0):
    """Mean difference (b - a) in a per-prompt score and its 95% paired bootstrap interval, in points."""
    import random
    docs = sorted(set(a) & set(b), key=int)
    d = [b[k][col] - a[k][col] for k in docs]
    if not d:
        return NAN, (NAN, NAN)
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n_boot))
    return 100 * sum(d) / len(d), (100 * boots[int(0.025 * n_boot)], 100 * boots[int(0.975 * n_boot) - 1])


def bold(text: str, on: bool) -> str:
    """A table cell, in bold when it is the best of its column."""
    return f"\\textbf{{{text}}}" if on and text != "--" else text


def short_exp(name: str) -> str:
    """A compact exporter name for table cells."""
    name = name.replace("bitsandbytes ", "bnb ").replace(" double-quant", " DQ").replace("-imat", " (im.)")
    return name.replace("_", "\\_")


def presinq8b_table():
    """Qwen3-8B: the original, Pre-SINQ with its documented 5,000-row calibration, zero-drift preparation, and
    zero-drift preparation started from Pre-SINQ's checkpoint, all against the same original on the same GPU type,
    with multiple-choice accuracy of two deployed exports."""
    q8 = load("r10_summary.json").get("qwen3_8b", {})
    if not q8.get("all"):
        write("zd_presinq8b", "% Qwen3-8B results not yet in\n")
        return
    rows = []
    cand = [(lab, r) for lab, r in (("Pre-SINQ (5{,}000 rows)", q8.get("presinq_vs_orig", {})), ("\\zd{}", q8),
                                    ("\\zd{} on Pre-SINQ", q8.get("stack_vs_orig", {}))) if r.get("all")]
    best = {c: max(r.get(c) or 0 for _, r in cand) for c in ("all", "four", "low", "imat", "libs", "wins")}
    for lab, r in cand:
        ci = r.get("geo_ci") or (NAN, NAN)
        cell = lambda c: bold(adv(r.get(c)), (r.get(c) or 0) >= best[c] - 1e-9)  # noqa: E731
        rows.append(" & ".join([lab, f"{abs(r['drift_llama']):.4f}", f"{cell('all')} [{f2(ci[0])}, {f2(ci[1])}]",
                                cell("four"), cell("low"), cell("imat"), cell("libs"),
                                bold(f"{r.get('wins', '--')}/{r.get('n', '--')}", (r.get("wins") or 0) >= best["wins"]),
                                f"{short_exp(r['worst']['exporter'])} ({r['worst']['adv']:.2f})"])
                    + r" \\")
    std = {**load("std/r10ref.json"), **load("std/r10.json")}
    tasks = []
    for f, fl in (("Q4_K_M-imat", "Q4\\_K\\_M (imatrix)"), ("Q3_K_M", "Q3\\_K\\_M")):
        o, z = std.get(f"qwen3_8b/{f}", {}), std.get(f"qwen3_8b_zd/{f}", {})
        if not (o and z):
            continue
        cell = lambda r, t: f"{r[t]['acc']:.1f}" if r.get(t) else "--"  # noqa: E731
        pair = lambda t: (f"{cell(o, t)} / " + bold(cell(z, t), bool(o.get(t) and z.get(t))  # noqa: E731
                                                    and z[t]["acc"] > o[t]["acc"]))
        tasks.append(" & ".join([fl] + [pair(t) for t in ("mmlu", "arc_challenge", "hellaswag")]) + r" \\")
    bf = load("std/r6.json").get("stock8b/BF16", {})  # the unquantized original, same harness version and settings
    if tasks and bf:
        tasks.insert(0, " & ".join(["Unquantized original (BF16)"] + [f"{bf[t]['acc']:.1f}" if bf.get(t) else "--"
                                                                    for t in ("mmlu", "arc_challenge", "hellaswag")]) + r" \\")
    task_block = ""
    if tasks:
        task_block = r"""
\vspace{4pt}
\begin{tabular}{lccc}
\toprule
Export (original / \zd{}) & MMLU & ARC-Challenge & HellaSwag \\
\midrule
""" + "\n".join(tasks) + r"""
\bottomrule
\end{tabular}"""
    write("zd_presinq8b", r"""\begin{table}[t]
\centering
\caption{Qwen3-8B: Pre-SINQ with its documented 5{,}000-row calibration, zero-drift preparation, and zero-drift
preparation started from Pre-SINQ's rescaled checkpoint, each against the original exported and scored on the same GPU
type: drift of the bf16 export, geometric-mean advantage over the 30 exporters with a 95\% paired bootstrap interval,
per tier, the number of exporters improved and the weakest exporter; the best value of each column is in bold."""
          + (" Below, accuracy (\\%) of the unquantized original and of two deployed exports of the original and of the "
             "zero-drift checkpoint, the latter in bold where higher (lm-evaluation-harness 0.4.13 on the dequantized "
             "export: MMLU 5-shot accuracy, ARC-Challenge 25-shot and HellaSwag 10-shot normalized accuracy)." if tasks else "") + r"""}
\label{tab:zd-presinq8b}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccccl}
\toprule
Checkpoint & Drift & All 30 & 4-bit & $\le$3-bit & imatrix & Libraries & Improved & Weakest \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""" + task_block + r"""
\end{table}
""")


def ifeval_table():
    """IFEval after a native export: the original, Google's QAT release, zero-drift preparation and, for Gemma 3, its
    instruction-context variant, each model's rows scored on one machine (Gemma 3 from round 10c, which re-ran all
    four together; Gemma 4 from round 10)."""
    rows = []
    for m, lab, qn in (("gemma3_1b_it", "Gemma 3 1B-it", "gemma3_1b_qat"), ("gemma4_e2b_it", "Gemma 4 E2B-it", "gemma4_e2b_qat")):
        res = load(f"ifeval_gguf/r10c_{m}.json") or load(f"ifeval_gguf/r10_{m}.json")
        if not res:
            continue
        acc = lambda r: f"{100 * r['prompt_level_strict_acc']:.1f}" if r.get("prompt_level_strict_acc") is not None else "--"  # noqa: E731
        for f in IF_FORMATS:
            o, q, z, c = (res.get(f"{n}/{f}", {}) for n in (m, qn, f"{m}_zd", f"{m}_zdc"))
            if not z:
                continue
            top = max(acc(x) for x in (o, q, z, c) if x.get("prompt_level_strict_acc") is not None)
            cells = [r"\textbf{" + acc(x) + "}" if acc(x) == top else acc(x) for x in (o, q, z, c)]
            rows.append(" & ".join([lab if f == IF_FORMATS[0] else "", f.replace("_", "\\_")] + cells) + r" \\")
    if not rows:
        return
    write("zd_ifeval", r"""\begin{table}[t]
\centering
\caption{Instruction following (IFEval, strict prompt-level accuracy, \%, 541 prompts) of native llama.cpp exports,
served by llama-server with each file's chat template: the original, Google's Q4\_0 QAT release, zero-drift
preparation, and its variant trained with half of its batches in the chat template (Gemma~3), each model's rows scored
on one machine. The best entry of each row is in bold; paired intervals are given in the text.}
\label{tab:zd-ifeval}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccc}
\toprule
Model & Export & Original & QAT & \zd{} & \zd{} (chat) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


RECIPE = "F_all"  # the roster recipe chosen by the preregistered rule (prereg/round10_plan.md, amendment 4)


def task_macros(m: dict, put) -> None:
    """Qwen3-8B accuracy of the zero-drift checkpoint minus the original's, per deployed export and task, in points,
    with a 95% paired bootstrap interval over the questions (both runs score the same questions in the same order)."""
    import numpy as np
    std = {**load("std/r10ref.json"), **load("std/r10.json")}
    cells = []
    for f, fn in (("Q4_K_M-imat", "Four"), ("Q3_K_M", "Three")):
        o, z = std.get(f"qwen3_8b/{f}", {}), std.get(f"qwen3_8b_zd/{f}", {})
        for t, tn in (("mmlu", "Mmlu"), ("arc_challenge", "Arc"), ("hellaswag", "Hs")):
            if not (o.get(t, {}).get("items") and z.get(t, {}).get("items")):
                continue
            subs = sorted(o[t]["items"])
            a = np.array([c == "1" for s in subs for c in o[t]["items"][s]], dtype=float)
            b = np.array([c == "1" for s in subs for c in z[t]["items"].get(s, "")], dtype=float)
            if len(a) != len(b):
                continue
            d = b - a
            rng = np.random.default_rng(0)
            boots = np.sort(np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]))
            diff, lo, hi = 100 * d.mean(), 100 * boots[50], 100 * boots[1949]
            put(f"zdTask{fn}{tn}", diff, "{:+.1f}"); put(f"zdTask{fn}{tn}Lo", lo, "{:+.1f}")
            put(f"zdTask{fn}{tn}Hi", hi, "{:+.1f}"); put(f"zdTask{fn}{tn}Pts", abs(diff), "{:.1f}")  # for "points more"
            put(f"zdTask{fn}{tn}Orig", 100 * a.mean(), "{:.1f}"); put(f"zdTask{fn}{tn}Zd", 100 * b.mean(), "{:.1f}")
            cells.append((diff, lo, hi))
    if cells:
        m["zdTaskN"] = str(len(cells)); m["zdTaskUp"] = str(sum(c[0] > 0 for c in cells))
        m["zdTaskSig"] = str(sum(c[1] > 0 for c in cells)); m["zdTaskSigDown"] = str(sum(c[2] < 0 for c in cells))
        put("zdTaskMin", min(c[0] for c in cells), "{:+.1f}"); put("zdTaskMax", max(c[0] for c in cells), "{:+.1f}")


def adv_of(r: dict, key: str) -> float:
    return next((x["adv"] for x in r.get("rows", []) if x["key"] == key), NAN)


def zd_macros():
    """Every number the zero-drift sections quote, as LaTeX macros (tables/zd_macros.tex)."""
    import revision as V
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from analyze_r10 import Multi, analyse
    s9 = load("r9_summary.json")
    m = {}

    def put(name, val, fmt="{:.2f}"):
        m[name] = fmt.format(val) if isinstance(val, (int, float)) and val == val else "--"

    base, rec = s9.get("F0_mixall_s1", {}), s9.get(RECIPE, {})
    put("zdBaseAll", base.get("all")); put("zdBaseQeight", adv_of(base, "Q8_0"))
    put("zdBaseWorst", base.get("worst", {}).get("adv"))
    put("zdQzeroAll", s9.get("C2_q40_only", {}).get("all")); put("zdQkAll", s9.get("C1_q4k_only", {}).get("all"))
    put("zdWideAll", s9.get("F7_wide_dro", {}).get("all")); put("zdSgAll", s9.get("F2_scalegrad", {}).get("all"))
    put("zdAwqAll", s9.get("F3_awq", {}).get("all")); put("zdAwqMax", adv_of(s9.get("F3_awq", {}), "hqq 3-bit g64"))
    put("zdAwqQAll", s9.get("M_awq25", {}).get("all"))
    put("zdStageLow", s9.get("F8_stage2", {}).get("low")); put("zdStageQeight", adv_of(s9.get("F8_stage2", {}), "Q8_0"))
    put("zdStageAll", s9.get("F8_stage2", {}).get("all"))
    put("zdRecipeAll", rec.get("all")); put("zdRecipeLibs", rec.get("libs")); put("zdRecipeImat", rec.get("imat"))
    put("zdRecipeLow", rec.get("low")); put("zdRecipeFour", rec.get("four")); put("zdRecipeWorst", rec.get("worst", {}).get("adv"))
    ci = rec.get("geo_ci") or (NAN, NAN)
    put("zdRecipeLo", ci[0]); put("zdRecipeHi", ci[1])
    seeds = [s9[k]["all"] for k in (RECIPE, "R_s1", "R_s2") if s9.get(k, {}).get("all")]
    if len(seeds) > 1:
        import statistics
        put("zdSeedMean", statistics.mean(seeds)); put("zdSeedSd", statistics.stdev(seeds), "{:.3f}")
        m["zdSeedN"] = str(len(seeds))
        m["zdSeedReg"] = str(sum(s9[k]["regress"] for k in (RECIPE, "R_s1", "R_s2") if k in s9))
    # drift-paying FRD and Pre-SINQ (200 rows) at 1.7B, each against the original on its own hardware (A100 build)
    st = Multi(["llama/r17.json"], ["real/r17"], "stock17")
    frd = [analyse(st, f"FRDa_s{i}") for i in range(3)]
    frd = [r for r in frd if r]
    if frd:
        put("zdFrdAll", sum(r["all"] for r in frd) / len(frd)); m["zdFrdReg"] = str(frd[0]["regress"]); m["zdFrdWins"] = str(frd[0]["wins"])
        put("zdFrdQeight", sum(adv_of(r, "Q8_0") for r in frd) / len(frd))
    ps = analyse(st, "presinq17")
    if ps:
        put("zdPsAll", ps["all"]); m["zdPsReg"] = str(ps["regress"]); put("zdPsWorst", ps["worst"]["adv"]); m["zdPsWins"] = str(ps["wins"])
        put("zdPsImat", ps["imat"]); put("zdPsLibs", ps["libs"])
    # the roster (round 10)
    r10 = load("r10_summary.json")
    base_models = [k for k in r10 if not k.endswith("_it") and r10[k].get("all")]
    allv = sorted([r10[k]["all"] for k in base_models] + ([rec["all"]] if rec.get("all") else []))
    m["zdRosterN"] = str(len(base_models) + (1 if rec else 0))  # with Qwen3-1.7B from round 9
    wins = [k for k in base_models if (r10[k].get("geo_ci") or [0])[0] > 1]
    m["zdRosterWins"] = str(len(wins) + (1 if rec and (rec.get("geo_ci") or [0])[0] > 1 else 0))
    m["zdRosterAllOf"] = (f"all {m['zdRosterN']}" if m["zdRosterWins"] == m["zdRosterN"]
                          else f"{m['zdRosterWins']} of {m['zdRosterN']}")
    if allv:
        put("zdRosterMin", allv[0]); put("zdRosterMax", allv[-1]); put("zdRosterMedian", allv[len(allv) // 2])
        m["zdRosterRegress"] = str(sum(r10[k]["regress"] for k in base_models))
        m["zdRosterCells"] = str(sum(r10[k]["n"] for k in base_models))
        put("zdRosterDriftMax", max(abs(r10[k]["drift_llama"]) for k in base_models), "{:.5f}")
        # every cell of every base model, Qwen3-1.7B (round 9) included: plain llama.cpp and libraries vs importance matrix
        tables = [r10[k] for k in base_models] + ([rec] if rec.get("rows") else [])
        cells = [x for r in tables for x in r["rows"]]
        plain = [x for x in cells if "imat" not in x["key"]]
        lost = [x for x in cells if x["adv"] < 1]
        m["zdRosterPlainWins"] = str(sum(x["adv"] > 1 for x in plain)); m["zdRosterPlainN"] = str(len(plain))
        m["zdRosterImatN"] = str(len(cells) - len(plain)); m["zdRosterCells"] = str(len(cells))
        m["zdRosterWon"] = str(len(cells) - len(lost))
        m["zdRosterLost"] = str(len(lost)); m["zdRosterLostImat"] = str(sum("imat" in x["key"] for x in lost))
        m["zdRosterLostPlain"] = str(sum("imat" not in x["key"] for x in lost))
        m["zdRosterLostIq"] = str(sum(x["key"].startswith(("IQ3", "IQ2")) for x in lost))
        m["zdRosterClean"] = str(sum(r["regress"] == 0 for r in tables))
        m["zdRosterModels"] = str(len(tables))
        put("zdRosterWorstCell", min(x["adv"] for x in cells))
        put("zdRosterPlainMin", min(x["adv"] for x in plain))
        for col, name in (("imat", "Imat"), ("libs", "Libs"), ("four", "Four"), ("low", "Low")):
            v = sorted(r[col] for r in tables)
            put(f"zdRoster{name}Min", v[0]); put(f"zdRoster{name}Max", v[-1])
    for k, short in (("gemma3_1b_it", "Gthree"), ("gemma4_e2b_it", "Gfour")):
        r = r10.get(k, {})
        if r.get("zd_vs_qat"):
            m[f"zdQat{short}Wins"] = str(r["zd_vs_qat"]["wins"]); m[f"zdQat{short}N"] = str(r["zd_vs_qat"]["n"])
            put(f"zdQat{short}Hth", r["zd_vs_qat"]["all"]); put(f"zdIt{short}All", r.get("all"))
            put(f"zdQat{short}Qz", adv_of(r["zd_vs_qat"], "Q4_0")); put(f"zdIt{short}Qz", adv_of(r, "Q4_0"));
            put(f"zdQat{short}Qeight", adv_of(r["zd_vs_qat"], "Q8_0"), "{:.0f}")
            for col, nm in (("imat", "Imat"), ("libs", "Libs"), ("low", "Low"), ("four", "Four")):
                put(f"zdQat{short}{nm}", r["zd_vs_qat"].get(col))
            put(f"zdIt{short}Libs", r.get("libs")); put(f"zdIt{short}Imat", r.get("imat"))
            m[f"zdIt{short}Reg"] = str(r.get("regress", "--")); put(f"zdIt{short}Worst", r.get("worst", {}).get("adv"))
            put(f"zdQatVs{short}Qz", adv_of(r.get("qat_vs_orig", {}), "Q4_0"))
            ws = [x for x in r["zd_vs_qat"].get("rows", []) if x["adv"] < 1]
            m[f"zdQat{short}Losses"] = ", ".join(x["key"].replace("_", "\\_") for x in ws) or "none"
            put(f"zdQatVs{short}All", r.get("qat_vs_orig", {}).get("all"))
            m[f"zdQatVs{short}Reg"] = str(r.get("qat_vs_orig", {}).get("regress", "--"))
        # instruction following of the native exports (strict prompt-level IFEval, %), original / QAT / zero-drift
        res = load(f"ifeval_gguf/r10_{k}.json")
        qn = "gemma3_1b_qat" if k.startswith("gemma3") else "gemma4_e2b_qat"
        for f, fs in (("BF16", "Bf"), ("Q4_0", "Qz"), ("Q4_K_M", "Qkm"), ("Q4_K_M-imat", "Qkmi"), ("IQ4_XS-imat", "Iqx")):
            for n, ns in ((k, "Orig"), (qn, "Qat"), (f"{k}_zd", "Zd")):
                v = res.get(f"{n}/{f}", {}).get("prompt_level_strict_acc")
                put(f"zdIf{short}{fs}{ns}", 100 * v if v is not None else NAN, "{:.1f}")
    # chat-template KL of Gemma 3 1B-it's exports (round 10c): original, QAT, web-only and instruction-context zero-drift
    ck = load("chatkl/r10c_gemma3_1b_it.json")
    for n, ns in (("gemma3_1b_it", "Orig"), ("gemma3_1b_qat", "Qat"), ("gemma3_1b_it_zd", "Zd"), ("gemma3_1b_it_zdc", "Zdc")):
        for f, fs in (("BF16", "Bf"), ("Q4_0", "Qz"), ("Q4_K_M", "Qkm"), ("Q4_K_M-imat", "Qkmi")):
            v = ck.get(f"{n}/{f}", {}).get("kl")
            put(f"zdChat{ns}{fs}", v if v is not None else NAN, "{:.3f}")
            o = ck.get(f"gemma3_1b_it/{f}", {}).get("kl")
            if ns in ("Zd", "Zdc") and f != "BF16" and v and o:
                put(f"zdChat{ns}{fs}Adv", o / v)
    # IFEval of the four Gemma 3 1B-it models re-run on one machine in round 10c (strict prompt-level, %), with the
    # paired difference between the instruction-context and the original export
    ic = load("ifeval_gguf/r10c_gemma3_1b_it.json")
    for f, fs in (("BF16", "Bf"), ("Q4_0", "Qz"), ("Q4_K_M", "Qkm"), ("Q4_K_M-imat", "Qkmi"), ("IQ4_XS-imat", "Iqx")):
        for n, ns in (("gemma3_1b_it", "Orig"), ("gemma3_1b_qat", "Qat"), ("gemma3_1b_it_zd", "Zd"), ("gemma3_1b_it_zdc", "Zdc")):
            v = ic.get(f"{n}/{f}", {}).get("prompt_level_strict_acc")
            put(f"zdIfc{ns}{fs}", 100 * v if v is not None else NAN, "{:.1f}")
        for n, ns in (("gemma3_1b_it_zd", "Zd"), ("gemma3_1b_it_zdc", "Zdc")):
            a, b = ic.get(f"gemma3_1b_it/{f}", {}).get("items"), ic.get(f"{n}/{f}", {}).get("items")
            dz, ci = paired_diff(a, b) if a and b else (NAN, (NAN, NAN))
            put(f"zdIfc{ns}{fs}Diff", dz, "{:+.1f}"); put(f"zdIfc{ns}{fs}Lo", ci[0], "{:+.1f}")
            put(f"zdIfc{ns}{fs}Hi", ci[1], "{:+.1f}")
    # factor reruns (round 10f): the same recipe and seed as an evaluated run whose factors were not kept, checked against
    # it under three llama.cpp formats
    rf, ev = load("llama/r10f.json"), load("llama/r10.json")
    diffs, models, collapsed = [], set(), []
    for k, v in rf.items():
        if "/" not in k or k.endswith("/BF16"):
            continue
        name, fmt = k.split("/", 1)
        base = name.replace("_zd_rerun", "")
        e = ev.get(f"{name.replace('_rerun', '')}/{fmt}", {})
        if not (v.get("kld") and e.get("kld")):
            continue
        h = load(f"r10f_{base}_zd_train.json").get("hist") or []
        if h and max(max(x["q"].values()) for x in h if "q" in x) > 0.5:  # group DRO collapsed onto one family
            collapsed.append(v["kld"] / e["kld"] - 1)
            continue
        diffs.append(abs(v["kld"] / e["kld"] - 1)); models.add(name)
    if diffs:
        m["zdRerunN"] = str(len(models)); put("zdRerunMaxDiff", 100 * max(diffs), "{:.1f}")
    if collapsed:
        put("zdCollapseMin", 100 * min(collapsed), "{:.0f}"); put("zdCollapseMax", 100 * max(collapsed), "{:.0f}")
    # the instruction-context variant on the full roster (round 10c)
    rc = load("r10c_summary.json").get("gemma3_1b_it", {})
    if rc.get("all"):
        put("zdItcGthreeAll", rc["all"]); m["zdItcGthreeWins"] = str(rc.get("wins")); m["zdItcGthreeReg"] = str(rc.get("regress"))
        put("zdItcGthreeQz", adv_of(rc, "Q4_0"))
        if rc.get("zd_vs_qat"):
            put("zdQatcGthreeHth", rc["zd_vs_qat"]["all"]); m["zdQatcGthreeWins"] = str(rc["zd_vs_qat"]["wins"])
    # per-model numbers for the text, and how far group DRO concentrated on one format family in each training run
    short = {"qwen3_8b": "QwenEight", "qwen35_2b": "QwenFive", "qwen25_15b": "QwenTwo", "gemma4_e2b": "GemmaFour",
             "gemma3_1b": "GemmaThree", "granite41_3b": "GraniteFour", "granite33_2b": "GraniteThree",
             "smollm3_3b": "SmolThree", "smollm2_17b": "SmolTwo", "olmo3_7b": "OlmoThree", "olmo2_7b": "OlmoTwo",
             "mistral7b_v03": "Mistral", "gemma3_1b_it": "GemmaThreeIt", "gemma4_e2b_it": "GemmaFourIt"}
    droq = {}
    for k, nm in short.items():
        r = r10.get(k, {})
        if r.get("all"):
            put(f"zdM{nm}All", r["all"]); put(f"zdM{nm}Libs", r.get("libs")); put(f"zdM{nm}Imat", r.get("imat"))
            m[f"zdM{nm}Reg"] = str(r.get("regress")); m[f"zdM{nm}Comps"] = str(len(r.get("components") or {}))
        h = load(f"r10_{k}_zd_train.json").get("hist") or []
        if h and "q" in h[-1]:
            droq[k] = max(max(x["q"].values()) for x in h if "q" in x)
            put(f"zdDro{nm}", droq[k])
    if droq:
        rest = [v for k, v in droq.items() if k not in ("granite33_2b", "gemma4_e2b_it")]
        put("zdDroRestMax", max(rest))
    # the capped-DRO variant (round 10d, amendment 6) on the two models where DRO concentrated most
    rd = load("r10d_summary.json")
    for k, nm in (("granite33_2b", "Granite"), ("gemma4_e2b_it", "Gemma")):
        r = rd.get(k, {})
        if r.get("all"):
            put(f"zdCap{nm}All", r["all"]); m[f"zdCap{nm}Reg"] = str(r.get("regress")); m[f"zdCap{nm}Wins"] = str(r.get("wins"))
            put(f"zdCap{nm}Libs", r.get("libs")); put(f"zdCap{nm}Imat", r.get("imat"))
            if r.get("zd_vs_qat"):
                put(f"zdCap{nm}Hth", r["zd_vs_qat"]["all"]); m[f"zdCap{nm}HthWins"] = str(r["zd_vs_qat"]["wins"])
            h = load(f"r10d_{k}_zd_train.json").get("hist") or []
            if h and "q" in h[-1]:
                put(f"zdCap{nm}Dro", max(max(x["q"].values()) for x in h if "q" in x))
    # IFEval of every zero-drift instruction-tuned checkpoint against the original exported on the same machine: the
    # paired difference per export format, across checkpoints
    pairs = [("r10_gemma3_1b_it", "gemma3_1b_it", "gemma3_1b_it_zd"), ("r10c_gemma3_1b_it", "gemma3_1b_it", "gemma3_1b_it_zd"),
             ("r10c_gemma3_1b_it", "gemma3_1b_it", "gemma3_1b_it_zdc"), ("r10_gemma4_e2b_it", "gemma4_e2b_it", "gemma4_e2b_it_zd"),
             ("r10d_gemma4_e2b_it", "gemma4_e2b_it", "gemma4_e2b_it_zd")]
    per = {}
    for fn, o, z in pairs:
        res = load(f"ifeval_gguf/{fn}.json")
        for f in IF_FORMATS:
            a, b = res.get(f"{o}/{f}", {}).get("items"), res.get(f"{z}/{f}", {}).get("items")
            if a and b:
                d, ci = paired_diff(a, b)
                per.setdefault(f, []).append((d, ci))
    if per.get("Q4_0"):
        q = per["Q4_0"]
        m["zdIfAllN"] = str(len(q))
        put("zdIfAllQzMin", min(d for d, _ in q), "{:+.1f}"); put("zdIfAllQzMax", max(d for d, _ in q), "{:+.1f}")
        put("zdIfAllQzMean", sum(d for d, _ in q) / len(q), "{:+.1f}")
        others = [d for f in ("Q4_K_M", "Q4_K_M-imat", "IQ4_XS-imat") for d, _ in per.get(f, [])]
        put("zdIfAllOtherMin", min(others), "{:+.1f}"); put("zdIfAllOtherMax", max(others), "{:+.1f}")
        put("zdIfAllOtherMean", sum(others) / len(others), "{:+.1f}")
        m["zdIfAllOtherBelow"] = str(sum(1 for f in ("Q4_K_M", "Q4_K_M-imat", "IQ4_XS-imat") for _, ci in per.get(f, []) if ci[1] < 0))
        m["zdIfAllOtherN"] = str(len(others))
    # what the selected recipe learns on Qwen3-1.7B: mostly small factors, with a tail the wider bound allows
    # (|log factor| statistics and archive sizes are summarized in results/factor_archives.json; the archives of the
    # released models' factors are in factors/)
    fa = json.loads((R / "factor_archives.json").read_text())
    for tag, short in (("q17_F0_mixall_s1", "Base"), ("q17_" + RECIPE, "Rec")):
        st = fa["magnitudes"][tag]
        put(f"zdFac{short}Median", 100 * (math.exp(st["median"]) - 1), "{:.0f}")
        put(f"zdFac{short}Two", 100 * st["frac_above_log2"], "{:.2f}")
        put(f"zdFac{short}Four", 100 * st["frac_above_log4"], "{:.2f}")
        put(f"zdFac{short}Max", math.exp(st["max"]), "{:.1f}")
    # what preparation costs: wall-clock training time on one L40S and the size of the released factors
    hours, mbs = {}, {}
    for f in sorted(R.glob("r10_*_zd_train.json")):
        h = json.loads(f.read_text()).get("hist") or []
        if h:
            hours[f.name[4:-14]] = h[-1]["t"] / 3600
    for stem, v in sorted(fa["archives"].items()):
        if stem.startswith("r10_"):
            mbs[stem] = v["bytes"] / 2**20
    if hours:
        put("zdCostMin", min(hours.values()), "{:.1f}"); put("zdCostMax", max(hours.values()), "{:.1f}")
        put("zdCostSmallMax", max(v for k, v in hours.items() if not any(s in k for s in ("7b", "8b"))), "{:.1f}")
    if mbs:
        put("zdFactorsMin", min(mbs.values()), "{:.1f}"); put("zdFactorsMax", max(mbs.values()), "{:.1f}")
    q8 = r10.get("qwen3_8b", {})
    if q8:
        put("zdQeightAll", q8.get("all")); put("zdQeightImat", q8.get("imat")); put("zdQeightLibs", q8.get("libs"))
        m["zdQeightReg"] = str(q8.get("regress")); put("zdQeightWorst", q8.get("worst", {}).get("adv"))
        m["zdQeightWins"] = str(q8.get("wins")); put("zdQeightLow", q8.get("low")); put("zdQeightFour", q8.get("four"))
        ci = q8.get("geo_ci") or (NAN, NAN)
        put("zdQeightLo", ci[0]); put("zdQeightHi", ci[1])
        lib = lambda x: any(k in x["key"] for k in ("bitsandbytes", "hqq", "mlx"))  # noqa: E731
        def llama_geo(r):
            v = [x["adv"] for x in r.get("rows", []) if not lib(x)]
            return math.exp(sum(map(math.log, v)) / len(v)) if v else NAN
        put("zdQeightLlama", llama_geo(q8)); put("zdPsEightLlama", llama_geo(q8.get("presinq_vs_orig", {})))
        put("zdStackEightLlama", llama_geo(q8.get("stack_vs_orig", {})))
        zp = q8.get("zd_vs_presinq", {})
        plain_k = [x["adv"] for x in zp.get("rows", []) if not lib(x) and "imat" not in x["key"] and x["key"] not in ("Q8_0", "Q5_K_M")]
        if plain_k:
            put("zdVsPsPlainMin", min(plain_k)); put("zdVsPsPlainMax", max(plain_k))
        put("zdVsPsLibs", zp.get("libs")); put("zdVsPsImat", zp.get("imat"))
        for key, nm in (("bitsandbytes nf4 double-quant", "NfDq"), ("bitsandbytes fp4 double-quant", "FpDq")):
            put(f"zdQeight{nm}", adv_of(q8, key))
            put(f"zdPsEight{nm}", adv_of(q8.get("presinq_vs_orig", {}), key))
            put(f"zdStackEight{nm}", adv_of(q8.get("stack_vs_orig", {}), key))
        if q8.get("presinq_vs_orig"):
            p8 = q8["presinq_vs_orig"]
            put("zdPsEightAll", p8["all"]); m["zdPsEightReg"] = str(p8["regress"]); put("zdPsEightWorst", p8["worst"]["adv"])
            m["zdPsEightWins"] = str(p8["wins"])
            put("zdPsEightImat", p8["imat"]); put("zdPsEightLibs", p8["libs"])
        if q8.get("zd_vs_presinq"):
            m["zdVsPsEightWins"] = str(q8["zd_vs_presinq"]["wins"]); put("zdVsPsEightAll", q8["zd_vs_presinq"]["all"])
        if q8.get("stack_vs_orig"):
            put("zdStackEightAll", q8["stack_vs_orig"]["all"]); m["zdStackEightReg"] = str(q8["stack_vs_orig"]["regress"])
            m["zdStackVsPsWins"] = str(q8["stack_vs_presinq"]["wins"]); put("zdStackEightImat", q8["stack_vs_orig"].get("imat"))
            put("zdStackEightLibs", q8["stack_vs_orig"].get("libs"))
            put("zdStackVsPs", q8["stack_vs_presinq"]["all"])
    task_macros(m, put)
    bf = load("std/r6.json").get("stock8b/BF16", {})
    for t, tn in (("mmlu", "Mmlu"), ("arc_challenge", "Arc"), ("hellaswag", "Hs")):
        if bf.get(t):
            put(f"zdTaskBf{tn}", bf[t]["acc"], "{:.1f}")
            o, z = m.get(f"zdTaskThree{tn}Orig"), m.get(f"zdTaskThree{tn}Zd")
            if o and z and o != "--" and bf[t]["acc"] > float(o):
                put(f"zdTaskThree{tn}Rec", 100 * (float(z) - float(o)) / (bf[t]["acc"] - float(o)), "{:.0f}")
    drifts = [abs(v["drift_llama"]) for v in r10.values() if isinstance(v, dict) and v.get("drift_llama") is not None]
    if drifts:
        put("zdDriftMaxAll", max(drifts), "{:.5f}")
    put("zdFoneLow", s9.get("F1_real", {}).get("low"))
    un = load("r10_uncertainty.json")
    if un.get("models"):
        art = {k: v["article"]["ci"][0] for k, v in un["models"].items()}
        m["zdArtAbove"] = str(sum(v > 1 for v in art.values())); m["zdArtN"] = str(len(art))
        put("zdArtMinLo", min(art.values()), "{:.3f}"); m["zdArticles"] = str(un.get("articles"))
    ps = un.get("presinq8b", {})
    for k, nm in (("zd_nodq", "zdQeightNoDq"), ("presinq_nodq", "zdPsEightNoDq"), ("h2h_nodq", "zdVsPsNoDq")):
        if ps.get(k):
            put(nm, ps[k]["adv"]); put(nm + "Lo", ps[k]["ci"][0], "{:.3f}"); put(nm + "Hi", ps[k]["ci"][1], "{:.3f}")
    if ps.get("h2h_nodq"):
        h = ps["h2h_nodq"]
        put("zdVsPsNoDqPct", 100 * (h["adv"] - 1), "{:.1f}"); put("zdVsPsNoDqPctLo", 100 * (h["ci"][0] - 1), "{:.1f}")
        put("zdVsPsNoDqPctHi", 100 * (h["ci"][1] - 1), "{:.1f}")
        m["zdVsPsNoDqWins"] = str(h["wins"]); m["zdVsPsNoDqN"] = str(h["n"])
    expected = ["zdSeedMean", "zdSeedSd", "zdSeedN", "zdSeedReg", "zdRosterN", "zdRosterWins", "zdRosterMin", "zdRosterMax", "zdRosterMedian", "zdRosterRegress",
                "zdRosterCells", "zdRosterDriftMax", "zdQatGthreeWins", "zdQatGthreeN", "zdQatGthreeHth", "zdItGthreeAll",
                "zdQatVsGthreeAll", "zdQatVsGthreeReg", "zdQatGfourWins", "zdQatGfourN", "zdQatGfourHth", "zdItGfourAll",
                "zdQatVsGfourAll", "zdQatVsGfourReg", "zdQeightAll", "zdQeightImat", "zdQeightLibs", "zdPsEightAll",
                "zdPsEightReg", "zdPsEightWorst", "zdPsEightImat", "zdPsEightLibs", "zdVsPsEightWins", "zdVsPsEightAll",
                "zdStackEightAll", "zdStackEightReg", "zdStackVsPs", "zdTaskN"]
    expected += [f"zdTaskThree{t}{s}" for t in ("Mmlu", "Hs", "Arc") for s in ("", "Lo", "Hi", "Pts")]
    for k in expected:  # until round 10 is in, so that the paper still compiles
        m.setdefault(k, "--")
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    (TAB / "zd_macros.tex").write_text("\n".join(lines) + "\n")
    print("wrote zd_macros", len(m))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(PAPER))
    zd_macros()
    r9_table()
    r9_short()
    roster_table()
    ifeval_table()
    presinq8b_table()
    roster_figure(RECIPE)
    summary_figure(RECIPE)
