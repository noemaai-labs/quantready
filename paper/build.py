"""Generate the paper's tables (paper/tables/*.tex) and figures (paper/figures/*.pdf) from results/.

Every number in the paper comes from this script, so re-running it after new results land keeps the
text, tables and figures consistent. Usage: python3 paper/build.py
"""
from __future__ import annotations

import json
import sys
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
T = ROOT / "paper" / "tables"
FIG = ROOT / "paper" / "figures"
T.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

NAN = float("nan")


def load(rel: str) -> dict:
    p = R / rel
    return json.loads(p.read_text()) if p.exists() else {}


def merged(*rels: str) -> dict:
    out = {}
    for r in rels:
        out.update(load(r))
    return out


def kld(d: dict, name: str, fmt: str) -> float:
    return d.get(f"{name}/{fmt}", {}).get("kld", NAN)


def tex_fmt(f: str) -> str:
    base, imat = (f[:-5], True) if f.endswith("-imat") else (f, False)
    return base.replace("_", r"\_") + (r" (imatrix)" if imat else "")


def num(x: float, digits: int = 3) -> str:
    return "--" if x != x else f"{x:.{digits}f}"


def advx(a: float, b: float) -> str:
    """Advantage a/b, bold when the prepared checkpoint is closer (above one)."""
    if a != a or b != b or b <= 0:
        return "--"
    v = a / b
    s = f"{v:.2f}$\\times$"
    return f"\\textbf{{{s}}}" if v > 1.0 else s


def bold_min(vals: list[float], digits: int = 3) -> list[str]:
    finite = [v for v in vals if v == v]
    m = min(finite) if finite else None
    return [("\\textbf{" + num(v, digits) + "}") if (m is not None and v == m) else num(v, digits) for v in vals]


def write(name: str, body: str) -> None:
    (T / f"{name}.tex").write_text(body)
    print("wrote", name)


# ------------------------------------------------------------------ Gemma lock-in
def gemma_lockin():
    fm = ["BF16", "Q8_0", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_1", "Q4_0", "IQ4_NL", "IQ4_XS", "Q3_K_M"]
    rows = []
    for f in fm:
        cells = [tex_fmt(f)]
        for g in ("1b", "4b"):
            c, s = load(f"llama/gemma{g}.json"), load(f"llama/gemma{g}_self.json")
            o, q, qs = kld(c, f"orig{g}", f), kld(c, f"qat{g}", f), kld(s, f"qat{g}", f)
            if f == "BF16":
                o, qs = 0.0, 0.0
            pair = bold_min([o, q]) if f != "BF16" else [num(o), num(q)]
            cells += pair + [num(qs)]
        rows.append(" & ".join(cells) + r" \\")
    write("gemma_lockin", r"""\begin{table}[t]
\centering
\caption{Gemma~3 QAT checkpoints (trained for Q4\_0) against the original models through llama.cpp. Each
entry is $E_f$, the KL divergence from the original bf16 model on WikiText-2 (lower is better); the better of
original and QAT in each format is in bold. ``Self'' is the QAT checkpoint's error measured against its own
bf16 weights, i.e.\ the error quantization alone adds.}
\label{tab:gemma-lockin}
\small
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{3}{c}{Gemma 3 1B-it} & \multicolumn{3}{c}{Gemma 3 4B-it} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Format & Original & QAT & QAT self & Original & QAT & QAT self \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ main results across scale
REAL_ROWS = [("bitsandbytes nf4", "bitsandbytes NF4"), ("bitsandbytes fp4", "bitsandbytes FP4"),
             ("hqq 4-bit g64", "HQQ 4-bit"), ("hqq 3-bit g64", "HQQ 3-bit"),
             ("mlx affine 4-bit g64", "MLX 4-bit"), ("mlx affine 3-bit g64", "MLX 3-bit")]
PLAIN_ROWS = ["Q4_K_M", "Q4_0", "IQ4_XS", "Q3_K_M", "Q3_K_S", "Q2_K"]
IMAT_ROWS = ["Q4_K_M-imat", "IQ4_XS-imat", "Q3_K_M-imat", "IQ3_XXS-imat", "Q2_K-imat", "IQ2_M-imat"]


def _novelty() -> dict:
    import revision as V
    out = {k: n for k, _, n in V.LLAMA}
    out.update({k: n for k, _, n in V.REAL})
    return out


NOVELTY = _novelty()


def sizes() -> dict:
    """Per model size: llama.cpp results (merged), the original's name there, and real-exporter folder.

    'anc' is the anchored run (\\method{} + decay towards the original weights), stored under its own
    llama.cpp file ('anc_llama') and real-exporter folder ('anc_real'). 'alt' lists other seeds of the
    \\method{} recipe, used only to fill a real-library entry that the main checkpoint is missing.
    """
    s8 = merged("llama/qwen8b_stock.json", "llama/qwen8b_R.json", "llama/qwen8b_noiseL.json",
                "llama/qwen8b_fixedL.json", "llama/qwen8b_RA.json", "llama/qwen8b_RA200.json")
    return {
        "0.6B": dict(llama=[load("llama/qwen06_lowbit.json"), load("llama/qwen06.json"), load("llama/qwen06_seeds.json")],
                     ref="stock", frd="RL",
                     noise="noiseL", q40="fixedL", real="real/qwen06_long", rref="stock",
                     anc="D_anc50", anc_llama=load("llama/qwen06_drift.json"), anc_real="real/qwen06_drift",
                     anc_rname="anc50",
                     alt=[("real/qwen06_seeds", "RL_seed1"), ("real/qwen06_seeds", "RL_seed2")],
                     extras=[("fixedL_fp50", r"\quad half unquantized$^\ast$"), ("kureL", "KURE"), ("mixbitsL", "Bit widths only")],
                     xreal={"fixedL_fp50": "real/qwen06_seeds"}),
        "1.7B": dict(llama=[load("llama/qwen17_s2.json")], ref="stock", frd="R", noise="noiseL", q40="fixedL",
                     real="real/qwen17_s2", rref="stock",
                     anc="RA8", anc_llama=load("llama/qwen17_s3k.json"), anc_real="real/qwen17_s2",
                     alt=[("real/qwen17_s2", "R_seed1"), ("real/qwen17_s2", "R_seed2")]),
        "4B": dict(llama=[load("llama/qwen4b_s2.json"), load("llama/qwen4b_RA.json")], ref="stock4b", frd="R",
                   noise="noiseL", q40="fixedL", real="real/qwen4b_s2", rref="stock4b",
                   anc="RA4", anc_llama=load("llama/qwen4b_RA.json"), anc_real="real/qwen4b_s2", anc_rname="RA"),
        "8B": dict(llama=[s8], ref="stock8b", frd="R", noise="noiseL", q40="fixedL", real="real/qwen8b", rref="stock8b",
                   anc="RA", anc_llama=s8, anc_real="real/qwen8b",
                   extras=[("RA200", r"\quad + anchor, $\lambda=200^\ast$")]),
    }


def lk(srcs, name, fmt):
    """llama.cpp KL for a model; the original falls back across files (same model, same reference)."""
    for d in srcs:
        v = kld(d, name, fmt)
        if v == v:
            return v
    return NAN


def rk(folder, name, key):
    return load(f"{folder}/{name}.json").get(key, {}).get("kl", NAN)


def value(cfg, who, row):
    """E_f for 'ref' / 'frd' / 'noise' / 'q40' / 'anc', or an extra arm given by its model name, under a
    real-library key or a llama.cpp format."""
    real = row in dict(REAL_ROWS)
    if who == "ref":
        return rk(cfg["real"], cfg["rref"], row) if real else lk(cfg["llama"], cfg["ref"], row)
    if who == "anc":
        if "anc" not in cfg:
            return NAN
        return rk(cfg["anc_real"], cfg.get("anc_rname", cfg["anc"]), row) if real else lk([cfg["anc_llama"]], cfg["anc"], row)
    name = cfg.get(who, who)
    return rk(cfg.get("xreal", {}).get(name, cfg["real"]), name, row) if real else lk(cfg["llama"], name, row)


def frd_value(cfg, row):
    """\\method{}'s E_f, falling back to another seed for a real library the main checkpoint lacks.
    Returns the value and whether the fallback was used."""
    v = value(cfg, "frd", row)
    if v == v or row not in dict(REAL_ROWS):
        return v, False
    for folder, name in cfg.get("alt", []):
        a = rk(folder, name, row)
        if a == a:
            return a, True
    return NAN, False


def main_table():
    S = sizes()
    names = [k for k in S if value(S[k], "frd", "Q4_K_M") == value(S[k], "frd", "Q4_K_M")]
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{Qwen3 {k}}}" for k in names)
    cm = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(names)))
    sub = " & ".join([r"Orig. & \method{}"] * len(names))
    lines = []
    for label, rows in (("Data-free libraries (FineWeb-Edu)", REAL_ROWS),
                        ("llama.cpp, plain (WikiText-2)", [(r, r) for r in PLAIN_ROWS]),
                        ("llama.cpp, importance matrix (WikiText-2)", [(r, r) for r in IMAT_ROWS])):
        lines.append(rf"\multicolumn{{{1 + 2 * len(names)}}}{{l}}{{\emph{{{label}}}}} \\")
        for key, disp in rows:
            cells = [disp if key in dict(REAL_ROWS) else tex_fmt(key)]
            for k in names:
                o, (f, alt) = value(S[k], "ref", key), frd_value(S[k], key)
                cells += [num(o), advx(o, f) + (r"$^\dagger$" if alt else "")]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines = lines[:-1]
    write("main_results", r"""\begin{table}[t]
\centering
\caption{Original model's error $E_f$ under each exporter (``Orig.'') and the advantage of the
\method{}-prepared checkpoint, $\adv_f = E_f(\theta_0)/E_f(\theta)$; bold marks $\adv_f > 1$, i.e.\ quantizing the
prepared checkpoint lands closer to the original model than quantizing the original. HQQ was added late;
$^\dagger$ marks entries measured on a second training seed of the same recipe (with 8-bit AdamW states at
1.7B) because the first checkpoint was no longer available, and ``--'' entries could not be measured for the
same reason.}
\label{tab:main}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l""" + "rr" * len(names) + r"""}
\toprule
 & """ + head + r""" \\
""" + cm + r"""
Exporter & """ + sub + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def geo(vals):
    import math
    v = [x for x in vals if x == x and x > 0]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else NAN


def baseline_table():
    S = sizes()
    groups = (("Data-free libraries", [k for k, _ in REAL_ROWS]), ("llama.cpp plain", PLAIN_ROWS),
              ("llama.cpp imatrix", IMAT_ROWS))
    lines = []
    for k, cfg in S.items():
        if value(cfg, "frd", "Q4_K_M") != value(cfg, "frd", "Q4_K_M"):
            continue
        anc_extra = [e for e in cfg.get("extras", []) if e[0].startswith("RA")]
        arms = ([("frd", r"\method{}"), ("anc", r"\quad + anchor" + (r"$^\ddagger$" if k in ("1.7B", "4B") else ""))]
                + anc_extra + [("noise", "Noise"), ("q40", r"Q4\_0-only")]
                + [e for e in cfg.get("extras", []) if e not in anc_extra])
        arms = [(w, lab) for w, lab in arms if value(cfg, w, "Q4_K_M") == value(cfg, w, "Q4_K_M")]
        ok = lambda w, r: value(cfg, w, r) == value(cfg, w, r)
        # compare every arm on the same exporters: those measured for the original and all arms at this size
        common = [[r for r in rows if ok("ref", r) and all(ok(w, r) for w, _ in arms)] for _, rows in groups]
        common.append([r for rows in common for r in rows if NOVELTY.get(r) == "unseen"])
        for i, (who, label) in enumerate(arms):
            cells = [f"Qwen3 {k}" if i == 0 else "", label, num(value(cfg, who, "BF16"))]
            for rows in common:
                g = geo([value(cfg, "ref", r) / value(cfg, who, r) for r in rows])
                cells.append("--" if g != g else (rf"\textbf{{{g:.2f}$\times$}}" if g > 1 else rf"{g:.2f}$\times$"))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines = lines[:-1]
    write("baselines", r"""\begin{table}[t]
\centering
\caption{\method{} against same-budget training baselines: geometric-mean advantage over the original model
within each exporter group of Table~\ref{tab:main}, over the exporters measured for every arm of that size,
and drift (the unquantized model's $E$ on WikiText-2). The last column pools the exporters of those groups whose
format family, structure or fitting never appears in training (FP4, the k-quants and i-quants, and every
importance-matrix type). ``+ anchor'' adds the decay towards the original
weights of \S\ref{sec:drift} ($\lambda=50$); $^\ddagger$ the anchored and unanchored runs used different
optimizer states (8-bit and 32-bit AdamW). Q4\_0-only training is Gemma's recipe; $^\ast$ the variant with
half of the steps unquantized and the 8B run with $\lambda=200$ were added after the main runs. Noise replaces the quantizer by grid-free noise of
the same width; KURE regularizes weight kurtosis~\citep{kure}; ``bit widths only'' varies the bit width within
one format.}
\label{tab:baselines}
\small
\begin{tabular}{llccccc}
\toprule
Model & Training & Drift & Data-free libraries & llama.cpp plain & llama.cpp imatrix & Unseen only \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def macros():
    total = json.loads((R / "compute.json").read_text())["total_usd"]  # summed from the spending ledgers
    write("macros", "\\newcommand{\\totalcost}{%d}\n" % (int(total / 50 + 1) * 50))


if __name__ == "__main__":
    macros()
    gemma_lockin()
    main_table()
    baseline_table()


# ------------------------------------------------------------------ emulated factorial (0.6B, 1,500 steps)
def factorial_table():
    from statistics import mean
    folder = R / "p2_formats" / "qwen06"
    arms = [("fixed", "Q4\\_0 only"), ("mixed", "membership"), ("mixfmt", "size + function"),
            ("mixall", "all axes"), ("noise", "noise"), ("mixbits", "bit widths")]
    data = {n: json.loads((folder / f"{n}.json").read_text()) for n, _ in arms + [("stock", "")]
            if (folder / f"{n}.json").exists()}
    cats = [("native", "Native Q4\\_0"), ("membership", "Which weights share a scale"), ("group size", "Group size"),
            ("function", "Quantizer function"), ("realistic", "Realistic exporters")]
    lines = []
    for c, label in cats:
        keys = [k for k in data["stock"]["configs"] if k.split(":")[0] == c and "AWQ" not in k]
        cells = [label]
        vals = []
        for n, _ in arms:
            if n not in data:
                vals.append(NAN)
                continue
            ad = [data["stock"]["configs"][k]["kl"] / data[n]["configs"][k]["kl"] for k in keys
                  if k in data[n]["configs"]]
            vals.append(geo(ad))
        best = max(v for v in vals if v == v)
        for v in vals:
            s = "--" if v != v else f"{v:.2f}$\\times$"
            cells.append(f"\\textbf{{{s}}}" if v == best else s)
        lines.append(" & ".join(cells) + r" \\")
    drift = ["Drift"] + [num(data[n]["fp"]["kl"]) if n in data else "--" for n, _ in arms]
    lines.append(r"\midrule")
    lines.append(" & ".join(drift) + r" \\")
    write("factorial", r"""\begin{table}[t]
\centering
\caption{Which training axis buys which robustness (Qwen3-0.6B, 1{,}500 steps, no unquantized steps).
Geometric-mean advantage over the original model on emulated formats grouped by what differs from Q4\_0 with
row groups of 32; drift is the unquantized model's divergence. The best arm per row is in bold. Q4\_0-only
training is worse than the original outside Q4\_0; the arms that vary group size and quantizer function stay
ahead of the original in every category, including groupings (strided, permuted) and a quantizer (symmetric)
they never saw.}
\label{tab:factorial}
\small
\begin{tabular}{lcccccc}
\toprule
Format change & Q4\_0 only & Membership & Size + function & All axes & Noise & Bit widths \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ training length and anchoring (0.6B)
def length_table():
    a = load("llama/qwen06.json")
    l = merged("llama/qwen06_lowbit.json")
    l2 = load("llama/qwen06_long2.json")
    rows = [("Original", lambda f: kld(a, "stock", f) if f != "BF16" else 0.0),
            ("4-bit mix, 1{,}500 steps", lambda f: kld(a, "mixall", f)),
            ("\\quad + half of steps unquantized", lambda f: kld(a, "mixall_fp50", f)),
            ("\\quad + 6{,}000 cosine steps", lambda f: kld(l2, "long_s6000", f)),
            ("\\method{} (3+4-bit), 6{,}000 steps", lambda f: kld(l, "RL", f)),
            ("\\method{}, 24{,}000 steps", lambda f: kld(l, "R_s24000", f))]
    fm = ["BF16", "Q4_K_M", "Q4_0", "Q3_K_M", "Q4_K_M-imat", "IQ4_XS-imat", "Q3_K_M-imat"]
    lines = []
    for label, fn in rows:
        lines.append(" & ".join([label] + [num(fn(f)) for f in fm]) + r" \\")
    head = " & ".join(["Drift"] + [tex_fmt(f).replace(" (imatrix)", " im.") for f in fm[1:]])
    write("length", r"""\begin{table}[t]
\centering
\caption{Unquantized steps and training length at Qwen3-0.6B ($E_f$ on WikiText-2; ``im.'' is with an
importance matrix). Unquantized steps and a longer, decaying schedule both cut drift; past 6{,}000 steps
quantization error keeps falling while drift stays where it was.}
\label{tab:length}
\small
\begin{tabular}{lccccccc}
\toprule
Variant & """ + head + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ task accuracy
def tasks_table():
    srcs = [("Qwen3 1.7B", load("llama/qwen17_s3p.json"), "stock", "R8"),
            ("Qwen3 4B", load("llama/qwen4b_s2.json"), "stock4b", "R"),
            ("Qwen3 8B", merged("llama/qwen8b_stock.json", "llama/qwen8b_R.json"), "stock8b", "R"),
            ("Gemma 3 1B", load("llama/gemma1b_s2.json"), "orig1b", "R")]
    fm = ["BF16", "Q4_K_M", "Q4_K_M-imat", "Q3_K_M", "IQ3_XXS-imat", "Q2_K"]
    lines = []
    for label, d, ref, frd in srcs:
        if not any("tasks" in v for k, v in d.items() if k.startswith(frd + "/")):
            continue
        for task in ("mmlu", "hellaswag", "arc"):
            cells = [label if task == "mmlu" else "", {"mmlu": "MMLU", "hellaswag": "HellaSwag", "arc": "ARC"}[task]]
            for f in fm:
                o = d.get(f"{ref}/{f}", {}).get("tasks", {}).get(task, {}).get("acc", NAN)
                p = d.get(f"{frd}/{f}", {}).get("tasks", {}).get(task, {}).get("acc", NAN)
                cells.append("--" if o != o or p != p else (f"{o:.1f} / \\textbf{{{p:.1f}}}" if p > o else f"{o:.1f} / {p:.1f}"))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    if lines:
        lines = lines[:-1]
    head = " & ".join(tex_fmt(f).replace(" (imatrix)", " im.") for f in fm)
    write("tasks", r"""\begin{table}[t]
\centering
\caption{Multiple-choice accuracy (\%) of the original / the \method{}-prepared checkpoint after each export
(llama-perplexity; HellaSwag on 2{,}000 items; standard errors are about 1.1 points for MMLU and HellaSwag and
1.7 for ARC). Bold marks the prepared checkpoint scoring higher.}
\label{tab:tasks}
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llcccccc}
\toprule
Model & Task & """ + head + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    factorial_table()
    length_table()
    tasks_table()


def gemma_fineweb_table():
    fm = ["BF16", "Q8_0", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_1", "Q4_0", "IQ4_NL", "IQ4_XS", "Q3_K_M"]
    rows = []
    for f in fm:
        cells = [tex_fmt(f)]
        for g in ("1b", "4b"):
            d = load(f"llama/gemma{g}_fineweb.json")
            o, q = kld(d, f"orig{g}", f), kld(d, f"qat{g}", f)
            if f == "BF16":
                o = 0.0
            cells += bold_min([o, q]) if f != "BF16" else [num(o), num(q)]
        rows.append(" & ".join(cells) + r" \\")
    write("gemma_fineweb", r"""\begin{table}[h]
\centering
\caption{As Table~\ref{tab:gemma-lockin}, on held-out FineWeb-Edu text instead of WikiText-2.}
\label{tab:gemma-fineweb}
\small
\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{Gemma 3 1B-it} & \multicolumn{2}{c}{Gemma 3 4B-it} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Format & Original & QAT & Original & QAT \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def emulated_scale_table():
    cats = [("native", "Native Q4\\_0"), ("membership", "Membership"), ("group size", "Group size"),
            ("function", "Function"), ("realistic", "Realistic")]
    anc = ("\\quad + anchor")
    sets = [("Qwen3 0.6B", "p2_formats/qwen06_screen", "stock", [("RL", "\\method{}"), ("noiseL", "Noise"), ("fixedL", "Q4\\_0-only")]),
            ("Qwen3 1.7B", "p2_formats/qwen17_s2", "stock", [("R", "\\method{}"), ("RA8", anc + "$^\\ddagger$"), ("noiseL", "Noise"),
                                                            ("fixedL", "Q4\\_0-only")]),
            ("Qwen3 4B", "p2_formats/qwen4b_s2", "stock", [("R", "\\method{}"), ("RA", anc + "$^\\ddagger$"), ("noiseL", "Noise"),
                                                         ("fixedL", "Q4\\_0-only")]),
            ("Qwen3 8B", "p2_formats/qwen8b", "stock", [("R", "\\method{}"), ("RA", anc), ("RA200", "\\quad + anchor, $\\lambda=200$"),
                                                      ("noiseL", "Noise"), ("fixedL", "Q4\\_0-only")]),
            ("Gemma 3 1B", "p2_formats/gemma1b_s2", "orig1b", [("R", "\\method{}"), ("RA", anc), ("noiseL", "Noise"),
                                                              ("fixedL", "Q4\\_0-only"), ("qat1b", "Google QAT")])]
    lines = []
    for label, folder, ref, arms in sets:
        base = load(f"{folder}/{ref}.json")
        if not base:
            continue
        for i, (n, disp) in enumerate(arms):
            d = load(f"{folder}/{n}.json")
            if not d:
                continue
            cells = [label if i == 0 else "", disp]
            for c, _ in cats:
                keys = [k for k in base["configs"] if k.split(":")[0] == c and k in d["configs"]]
                cells.append(advx(1.0, 1.0 / geo([base["configs"][k]["kl"] / d["configs"][k]["kl"] for k in keys]))
                             if keys else "--")
            awq = "realistic: AWQ-style asym g128"
            g1 = "realistic: GPTQ asym g128"
            for k in (g1, awq):
                cells.append(advx(base["configs"].get(k, {}).get("kl", NAN), d["configs"].get(k, {}).get("kl", NAN)))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    if lines:
        lines = lines[:-1]
    write("emulated_scale", r"""\begin{table}[h]
\centering
\caption{Emulated formats across scale for the 6{,}000-step runs: geometric-mean advantage by kind of format
change, and the advantage under GPTQ and the AWQ-style baseline (both with groups of 128). The AWQ-style
baseline was added late and is missing where the original model's run predates it; $^\ddagger$ as in
Table~\ref{tab:baselines}. The suite's permuted groupings need a full index per weight, which did not fit in GPU
memory at 8B, so 8B is omitted.}
\label{tab:emulated-scale}
\small
\begin{tabular}{llccccccc}
\toprule
Model & Training & Native & Membership & Group size & Function & Realistic & GPTQ & AWQ-style \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def share_table():
    from statistics import median
    S = sizes()
    lines = []
    for k, cfg in S.items():
        pts = share_points(cfg) if "share_points" in globals() else []
        if not pts:
            continue
        cells = [f"Qwen3 {k}", num(value(cfg, "frd", "BF16")), num(rk(cfg["real"], cfg["frd"], "fp"))]
        for fam, _ in FAMILIES:
            rs = [(p["E"] - p["D"]) / p["E0"] for p in pts if p["fam"] == fam]
            cells.append(f"{median(rs):.2f} ({min(rs):.2f}--{max(rs):.2f})" if rs else "--")
        lines.append(" & ".join(cells) + r" \\")
    write("share", r"""\begin{table}[h]
\centering
\caption{Median (range) of the normalized residual $\rho_f = (E_f(\theta) - D(\theta))/E_f(\theta_0)$ by exporter
family for the unanchored \method{} checkpoints of Table~\ref{tab:main}, with each checkpoint's drift on the
llama.cpp text (WikiText-2) and on the libraries' text (FineWeb-Edu); each share uses the drift on its own
exporter's text.}
\label{tab:share}
\small
\begin{tabular}{lccccc}
\toprule
& \multicolumn{2}{c}{Drift} & \multicolumn{3}{c}{Normalized residual} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}
Model & WikiText & FineWeb & Data-free libraries & llama.cpp plain & llama.cpp imatrix \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    gemma_fineweb_table()
    emulated_scale_table()
    share_table()


def lockin_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fm = ["Q8_0", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_1", "IQ4_XS", "Q3_K_M", "Q4_0"]
    c, s = load("llama/gemma1b.json"), load("llama/gemma1b_self.json")
    orig = [kld(c, "orig1b", f) for f in fm]
    qat = [kld(c, "qat1b", f) for f in fm]
    qself = [kld(s, "qat1b", f) for f in fm]
    drift = kld(c, "qat1b", "BF16")
    import numpy as np
    x = np.arange(len(fm))
    w = 0.27
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.bar(x - w, orig, w, label="original model, quantized", color="#2f6f9f")
    ax.bar(x, qat, w, label="QAT checkpoint, quantized", color="#c2733e")
    ax.bar(x + w, qself, w, label="QAT vs its own bf16 (quantization only)", color="#e8b48a")
    ax.axhline(drift, color="#8c2d19", lw=1, ls="--", label=f"QAT drift: its bf16 vs the original ({drift:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(fm, fontsize=8)
    ax.set_ylabel("KL to original (nats)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "lockin.pdf")
    print("wrote figure lockin")


if __name__ == "__main__":
    lockin_figure()


def drift_table():
    d = load("llama/qwen06_drift.json")
    l = load("llama/qwen06_lowbit.json")
    rows = [("Original", d, "stock"), ("\\method{}", l, "RL"),
            ("\\quad 75\\% of steps unquantized", d, "D_fp75"),
            ("\\quad + anchor, $\\lambda=50$", d, "D_anc50"),
            ("\\quad + anchor, $\\lambda=200$", d, "D_anc200"),
            ("\\quad lr $3{\\times}10^{-6}$, 12k steps", d, "D_lr3")]
    fm = ["BF16", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K", "Q4_K_M-imat", "IQ4_XS-imat", "Q3_K_M-imat", "Q2_K-imat"]
    ref = {f: kld(d, "stock", f) for f in fm}
    lines = []
    for label, src, n in rows:
        cells = [label]
        for f in fm:
            v = 0.0 if (n == "stock" and f == "BF16") else kld(src, n, f)
            s = num(v)
            if n != "stock" and f != "BF16" and v == v and v < ref[f]:
                s = "\\textbf{" + s + "}"
            cells.append(s)
        lines.append(" & ".join(cells) + r" \\")
    head = " & ".join(["Drift"] + [tex_fmt(f).replace(" (imatrix)", "") for f in fm[1:]])
    write("drift", r"""\begin{table}[t]
\centering
\caption{Lowering the drift floor at Qwen3-0.6B ($E_f$ on WikiText-2; bold
where the prepared checkpoint is closer to the original than the original's own quant). A decoupled decay of
the weights towards their original values, or a lower learning rate over more steps, halves drift and brings
importance-matrix 4-bit quants to parity or better while keeping most of the low-bit advantage.}
\label{tab:drift}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccccc}
\toprule
 & & \multicolumn{4}{c}{llama.cpp, plain} & \multicolumn{4}{c}{llama.cpp, importance matrix} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
Variant & """ + head + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    drift_table()


# ------------------------------------------------------------------ anchoring across scale
def anchor_pairs():
    """(label, llama.cpp sources, original, unanchored, anchored, real folder, real names) per model; the 1.7B
    pair uses the 8-bit AdamW runs so that the anchor is the only difference."""
    S = sizes()
    g = merged("llama/gemma1b.json", "llama/gemma1b_s2.json")
    return [
        ("Qwen3 0.6B", S["0.6B"]["llama"] + [S["0.6B"]["anc_llama"]], "stock", "RL", "D_anc50",
         [("real/qwen06_long", "stock"), ("real/qwen06_long", "RL"), ("real/qwen06_drift", "anc50")]),
        ("Qwen3 1.7B", [load("llama/qwen17_s3p.json"), load("llama/qwen17_s3k.json")], "stock", "R8", "RA8",
         [("real/qwen17_s2", "stock"), ("real/qwen17_s2", "R8"), ("real/qwen17_s2", "RA8")]),
        ("Qwen3 4B", S["4B"]["llama"], "stock4b", "R", "RA4",
         [("real/qwen4b_s2", "stock4b"), ("real/qwen4b_s2", "R"), ("real/qwen4b_s2", "RA")]),
        ("Qwen3 8B", S["8B"]["llama"], "stock8b", "R", "RA",
         [("real/qwen8b", "stock8b"), ("real/qwen8b", "R"), ("real/qwen8b", "RA")],
         [("RA200", r"\quad + anchor, $\lambda=200^\ast$", ("real/qwen8b", "RA200"))]),
        ("Gemma 3 1B", [g], "orig1b", "R", "RA",
         [("real/gemma1b", "orig1b"), ("real/gemma1b", "R"), ("real/gemma1b", "RA")]),
    ]


def anchor_scale_table():
    fm = ["BF16", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K", "Q4_K_M-imat", "IQ4_XS-imat", "IQ3_XXS-imat", "Q2_K-imat"]
    libs = [("bitsandbytes nf4", "NF4"), ("mlx affine 3-bit g64", "MLX 3b")]
    lines = []
    for label, srcs, ref, frd, anc, real, *more in anchor_pairs():
        more = more[0] if more else []
        if lk(srcs, anc, "Q4_K_M") != lk(srcs, anc, "Q4_K_M"):
            continue
        refv = {f: (0.0 if f == "BF16" else lk(srcs, ref, f)) for f in fm}
        refv.update({k: rk(*real[0], k) for k, _ in libs})
        lines.append(rf"\multicolumn{{12}}{{l}}{{\emph{{{label}}}}} \\")
        rows = list(zip((ref, frd, anc), ("Original", r"\method{}", r"\quad + anchor"), real)) + more
        for n, disp, (fold, rn) in rows:
            cells = [disp]
            for f in fm + [k for k, _ in libs]:
                v = refv[f] if n == ref else (rk(fold, rn, f) if f in dict(libs) else lk(srcs, n, f))
                s = num(v)
                if n != ref and f != "BF16" and v == v and v < refv[f]:
                    s = r"\textbf{" + s + "}"
                cells.append(s)
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    if lines:
        lines = lines[:-1]
    head = " & ".join(["Drift"] + [tex_fmt(f).replace(" (imatrix)", "") for f in fm[1:]] + [d for _, d in libs])
    write("anchor_scale", r"""\begin{table}[t]
\centering
\caption{The weight anchor ($\lambda=50$) across models: $E_f$ on WikiText-2 for llama.cpp and on FineWeb-Edu for
bitsandbytes NF4 and MLX 3-bit; bold where the prepared checkpoint is closer to the original than the
original's own quant. At 1.7B both prepared runs use 8-bit AdamW; at 4B the unanchored run used 8-bit and the
anchored run 32-bit AdamW states. $^\ast$ Added after the main runs.}
\label{tab:anchor-scale}
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{lccccccccccc}
\toprule
 & & \multicolumn{4}{c}{llama.cpp, plain} & \multicolumn{4}{c}{llama.cpp, imatrix} & \multicolumn{2}{c}{Data-free} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-12}
Variant & """ + head + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def anchor_tasks_table():
    """Mean accuracy over MMLU, HellaSwag and ARC for the original, \\method{} and the anchored run."""
    fm = ["BF16", "Q4_K_M", "Q4_K_M-imat", "Q3_K_M", "IQ3_XXS-imat", "Q2_K"]
    # the original 1.7B model was scored in both files; take it from the record Table~tasks uses, so the two tables agree
    srcs = [("Qwen3 1.7B", merged("llama/qwen17_s3k.json", "llama/qwen17_s3p.json"), "stock", "R8", "RA8"),
            ("Qwen3 4B", merged("llama/qwen4b_RA.json", "llama/qwen4b_s2.json"), "stock4b", "R", "RA4"),
            ("Qwen3 8B", sizes()["8B"]["llama"][0], "stock8b", "R", "RA"),
            ("Gemma 3 1B", load("llama/gemma1b_s2.json"), "orig1b", "R", "RA")]

    def acc(d, n, f):
        t = d.get(f"{n}/{f}", {}).get("tasks", {})
        v = [t.get(k, {}).get("acc", NAN) for k in ("mmlu", "hellaswag", "arc")]
        return NAN if any(x != x for x in v) else sum(v) / 3

    lines = []
    for label, d, ref, frd, anc in srcs:
        if all(acc(d, anc, f) != acc(d, anc, f) for f in fm):
            continue
        for i, (n, disp) in enumerate(((ref, "Original"), (frd, r"\method{}"), (anc, r"\quad + anchor"))):
            cells = [label if i == 0 else "", disp]
            for f in fm:
                v, o = acc(d, n, f), acc(d, ref, f)
                s = "--" if v != v else f"{v:.1f}"
                cells.append(rf"\textbf{{{s}}}" if (n != ref and v == v and o == o and v > o) else s)
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    if lines:
        lines = lines[:-1]
    head = " & ".join(tex_fmt(f).replace(" (imatrix)", " im.") for f in fm)
    write("anchor_tasks", r"""\begin{table}[t]
\centering
\caption{Mean accuracy (\%) over MMLU, HellaSwag and ARC after each export, with and without the weight
anchor; bold where a prepared checkpoint is ahead of the original. The original's rows are the evaluations of
Table~\ref{tab:tasks}; the anchored checkpoints were scored in separate runs of the same harness, in which the
original's means differed from these by at most 0.2 points.}
\label{tab:anchor-tasks}
\small
\begin{tabular}{llcccccc}
\toprule
Model & Variant & """ + head + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ Gemma 3 1B head-to-head
GEMMA_ARMS = [("orig1b", "Original"), ("qat1b", "Google QAT"), ("fixedL", r"Q4\_0-only"), ("noiseL", "Noise"),
              ("R", r"\method{}"), ("RA", r"+ anchor")]


def gemma_h2h_table():
    d = merged("llama/gemma1b.json", "llama/gemma1b_s2.json")
    if kld(d, "R", "Q4_K_M") != kld(d, "R", "Q4_K_M"):
        return
    plain = ["BF16", "Q8_0", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_1", "Q4_0", "IQ4_NL", "IQ4_XS", "Q3_K_M", "Q3_K_S", "Q2_K"]
    imat = ["Q4_K_M-imat", "IQ4_XS-imat", "Q3_K_M-imat", "IQ3_XXS-imat", "Q2_K-imat", "IQ2_M-imat"]
    lines = []

    def row(label, vals, bold=True):
        cells = [label] + (bold_min(vals) if bold else [num(v) for v in vals])
        lines.append(" & ".join(cells) + r" \\")

    for group, fms in (("llama.cpp, plain", plain), ("llama.cpp, importance matrix", imat)):
        lines.append(rf"\multicolumn{{{1 + len(GEMMA_ARMS)}}}{{l}}{{\emph{{{group}}}}} \\")
        for f in fms:
            vals = [0.0 if (n == "orig1b" and f == "BF16") else kld(d, n, f) for n, _ in GEMMA_ARMS]
            row("Drift (BF16)" if f == "BF16" else tex_fmt(f).replace(" (imatrix)", ""), vals, bold=f != "BF16")
        lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{{1 + len(GEMMA_ARMS)}}}{{l}}{{\emph{{Data-free libraries (FineWeb-Edu)}}}} \\")
    for key, disp in REAL_ROWS:
        row(disp, [rk("real/gemma1b", n, key) for n, _ in GEMMA_ARMS])
    # geometric-mean advantage over the original per group, on formats every arm has
    lines.append(r"\midrule")
    for group, keys, getter in (("plain", plain[1:], lambda n, f: kld(d, n, f)),
                                ("imatrix", imat, lambda n, f: kld(d, n, f)),
                                ("data-free", [k for k, _ in REAL_ROWS], lambda n, f: rk("real/gemma1b", n, f))):
        ks = [f for f in keys if all(getter(n, f) == getter(n, f) for n, _ in GEMMA_ARMS)]
        if not ks:
            continue
        adv = [geo([getter("orig1b", f) / getter(n, f) for f in ks]) for n, _ in GEMMA_ARMS]
        cells = [rf"Geo.\ mean adv., {group}"]
        best = max(adv[1:])
        for i, v in enumerate(adv):
            s = f"{v:.2f}$\\times$"
            cells.append(rf"\textbf{{{s}}}" if (i > 0 and v == best) else s)
        lines.append(" & ".join(cells) + r" \\")
    head = " & ".join(lab for _, lab in GEMMA_ARMS)
    write("gemma_h2h", r"""\begin{table}[t]
\centering
\caption{Gemma~3 1B-it: Google's Q4\_0 QAT release against our same-budget runs from the original
checkpoint ($E_f$, lower is better; best per row in bold). The QAT release was trained by Google with an
undisclosed budget; Q4\_0-only, noise and \method{} use 25M tokens of self-distillation each. The last rows
give the geometric-mean advantage over the original model in each exporter group.}
\label{tab:gemma-h2h}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
Exporter & """ + head + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ seed variation
def seeds_table():
    """Mean and standard deviation over three training seeds of drift and the per-group geometric-mean
    advantage, on the exporters measured for every seed."""
    from statistics import mean, stdev
    sets = [("Qwen3 0.6B", merged("llama/qwen06_lowbit.json", "llama/qwen06_seeds.json"), "stock",
             [("real/qwen06_long", "stock")],
             [(r"\method{}", [("RL", "real/qwen06_long"), ("RL_seed1", "real/qwen06_seeds"), ("RL_seed2", "real/qwen06_seeds")]),
              ("Noise", [("noiseL", "real/qwen06_long"), ("noiseL_seed1", "real/qwen06_seeds"), ("noiseL_seed2", "real/qwen06_seeds")])]),
            # later files win in merged(): the original's entries come from the main 1.7B evaluation
            ("Qwen3 1.7B", merged("llama/qwen17_seeds.json", "llama/qwen17_s3p.json", "llama/qwen17_s2.json"), "stock",
             [("real/qwen17_s2", "stock")],
             [(r"\method{}", [("R8", "real/qwen17_s2"), ("R_seed1", "real/qwen17_s2"), ("R_seed2", "real/qwen17_s2")]),
              ("Noise", [("noiseL", "real/qwen17_s2"), ("noiseL_seed1", "real/qwen17_s2"), ("noiseL_seed2", "real/qwen17_s2")])])]
    groups = [("libs", [k for k, _ in REAL_ROWS]), ("plain", PLAIN_ROWS), ("imat", IMAT_ROWS)]
    lines = []
    for label, d, ref, rref, arms in sets:
        runs = [r for _, rs in arms for r in rs]
        if any(kld(d, n, "Q4_K_M") != kld(d, n, "Q4_K_M") for n, _ in runs):
            continue

        def get(n, folder, f):
            return rk(folder, n, f) if f in dict(REAL_ROWS) else kld(d, n, f)

        common = [[f for f in rows if get(rref[0][1], rref[0][0], f) == get(rref[0][1], rref[0][0], f)
                   and all(get(n, fo, f) == get(n, fo, f) for n, fo in runs)] for _, rows in groups]
        for i, (disp, rs) in enumerate(arms):
            cells = [label if i == 0 else "", disp, str(len(rs))]
            drift = [kld(d, n, "BF16") for n, _ in rs]
            cells.append(f"{mean(drift):.3f} $\\pm$ {stdev(drift):.3f}")
            for rows in common:
                a = [geo([get(rref[0][1], rref[0][0], f) / get(n, fo, f) for f in rows]) for n, fo in rs]
                cells.append(f"{mean(a):.2f} $\\pm$ {stdev(a):.2f}" if rows else "--")
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    if not lines:
        return
    write("seeds", r"""\begin{table}[h]
\centering
\caption{Variation over training seeds: mean $\pm$ standard deviation of drift and of the geometric-mean
advantage over the original in each exporter group, on the exporters measured for every seed. At 1.7B the
\method{} seeds use 8-bit AdamW, as does noise for seeds 1 and 2.}
\label{tab:seeds}
\small
\begin{tabular}{llccccc}
\toprule
Model & Training & Seeds & Drift & Data-free libraries & llama.cpp plain & llama.cpp imatrix \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    anchor_scale_table()
    anchor_tasks_table()
    gemma_h2h_table()
    seeds_table()


# ------------------------------------------------------------------ compute
def compute_table():
    names = {"gpu_1x_a100_sxm4": "1$\\times$A100 40GB", "gpu_1x_h100_sxm5": "1$\\times$H100 80GB SXM",
             "gpu_1x_h100_pcie": "1$\\times$H100 80GB PCIe", "gpu_8x_a100_80gb_sxm4": "8$\\times$A100 80GB",
             "gpu_4x_h100_sxm5": "4$\\times$H100 80GB SXM", "gpu_1x_gh200": "1$\\times$GH200 96GB"}
    gpus = {"gpu_8x_a100_80gb_sxm4": 8, "gpu_4x_h100_sxm5": 4}
    names.update({t: f"1$\\times$L40S 48GB (AWS {t})" for t in ("g6e.xlarge", "g6e.2xlarge", "g6e.4xlarge", "g6e.8xlarge")})
    by = json.loads((R / "compute.json").read_text())["by_type"]  # summed from the spending ledgers
    hours = {t: v["hours"] for t, v in by.items()}
    usd = {t: v["usd"] for t, v in by.items()}
    lines = [f"{names.get(t, t.replace('_', chr(92) + '_'))} & {hours[t]:.0f} & {hours[t] * gpus.get(t, 1):.0f} & \\${usd[t]:.0f} \\\\"
             for t in sorted(hours, key=lambda t: -usd[t])]
    lines.append(r"\midrule")
    lines.append(f"Total & {sum(hours.values()):.0f} & {sum(hours[t] * gpus.get(t, 1) for t in hours):.0f} & "
                 f"\\${sum(usd.values()):.0f} \\\\")
    write("compute", r"""\begin{table}[h]
\centering
\caption{Cloud compute for the whole study, including exploration and failed runs, from our spending ledgers (Lambda
for the drift-paying rounds, AWS for the zero-drift rounds on L40S machines).}
\label{tab:compute}
\small
\begin{tabular}{lrrr}
\toprule
Instance & Instance-hours & GPU-hours & Cost \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def se_summary():
    """Median relative standard error of the token-level KL mean, from the harvested llama-perplexity logs."""
    from statistics import median
    rel = []
    for f in (R / "llama_se").glob("*.json"):
        rel += [v["kld_se"] / v["kld"] for v in json.loads(f.read_text()).values() if v["kld"] > 0]
    for f in (R / "llama").glob("*.json"):
        rel += [v["kld_se"] / v["kld"] for v in json.loads(f.read_text()).values()
                if isinstance(v, dict) and v.get("kld_se") and v.get("kld", 0) > 0]
    if rel:
        rel.sort()
        with open(T / "macros.tex", "a") as fh:
            fh.write("\\newcommand{\\semedian}{%.1f}\n\\newcommand{\\semax}{%.1f}\n\\newcommand{\\sen}{%d}\n"
                     % (100 * median(rel), 100 * rel[int(0.95 * (len(rel) - 1))], len(rel)))


if __name__ == "__main__":
    compute_table()
    se_summary()


# ------------------------------------------------------------------ revision: signed decomposition figure
def dsc_figure(panels=None, out="dsc_gemma"):
    """E = D + S + C per format for Google's QAT checkpoints: drift and self error stacked upwards, the interaction
    signed, and the total marked. Each panel is (Set, checkpoint name, title)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import revision as V
    if panels is None:
        panels = [(V.Set([f"llama/gemma{g}.json"], [f"llama/gemma{g}_self.json"], "real/gemma1b", f"orig{g}"),
                   f"qat{g}", f"Gemma 3 {g.upper()} QAT") for g in ("1b", "4b")]
    fm = ["Q8_0", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_1", "IQ4_NL", "IQ4_XS", "Q3_K_M", "Q4_0"]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 2.9), sharey=True)
    for ax, (st, qname, title) in zip(axes, panels):
        rows = {r["key"]: r for r in V.dsc(st, qname, [(k, "llama", "", "") for k in fm])}
        x = np.arange(len(fm))
        D = np.array([rows[k]["D"] for k in fm]); S = np.array([rows[k]["S"] for k in fm])
        C = np.array([rows[k]["C"] for k in fm]); E = np.array([rows[k]["E"] for k in fm])
        E0 = np.array([rows[k]["E0"] for k in fm])
        ax.bar(x, D, 0.62, color="#c2733e", label="drift $D$")
        ax.bar(x, S, 0.62, bottom=D, color="#e8b48a", label="self error $S_f$")
        pos, neg = np.where(C > 0, C, 0), np.where(C < 0, C, 0)
        ax.bar(x, pos, 0.62, bottom=D + S, color="#2f6f9f", label="interaction $C_f > 0$")
        ax.bar(x, neg, 0.62, bottom=D + S, facecolor="none", edgecolor="#2f6f9f", hatch="////", lw=0.8,
               label="interaction $C_f < 0$ (cancelled)")
        ax.scatter(x, E, marker="_", s=180, color="black", zorder=3, label="total $E_f$")
        ax.scatter(x, E0, marker="o", s=14, color="#8c2d19", zorder=3, label="original's own quant")
        ax.axhline(0, color="0.4", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(fm, rotation=45, ha="right", fontsize=7.5)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
    axes[0].set_ylabel("KL to the original (nats)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / f"{out}.pdf")
    print("wrote figure", out)


if __name__ == "__main__":
    dsc_figure()


# ------------------------------------------------------------------ revision: roster, matched controls, confirmation
def roster_table():
    import revision as V
    names = {"high": "8--5 bits", "four": "4 bits", "low": "$\\le$3.5 bits"}
    lines = [f"{tex_fmt(k) if src == 'llama' else k} & {'llama.cpp' if src == 'llama' else 'library'} & "
             f"{names[t]} & {n} \\\\" for k, src, t, n in V.ROSTER]
    write("roster", r"""\begin{table}[h]
\centering
\caption{The fixed roster of 30 exporters, its precision tiers, and each exporter's relation to \method{}'s
training distribution (seen, near or unseen; \S\ref{sec:setup}).}
\label{tab:roster}
\footnotesize
\begin{tabular}{llll}
\toprule
Exporter & Source & Tier & Relation \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


R17_ARMS = [("FRDa", r"\method{}"), ("SFa", r"size and function"), ("B34a", r"3/4-bit Q4\_0"),
            ("Q40a", r"Q4\_0-only"), ("RNa", r"moment-matched noise"), ("RPa", r"residual permutation"),
            ("MXa", r"MX (MXINT 2--8)"), ("ASa", r"asymmetric 4-bit only")]
R17_OTHER = [("FRDu", r"\method{}, no anchor"), ("Q40u", r"Q4\_0-only, no anchor"), ("RNu", r"moment noise, no anchor"),
             ("MFQAT", r"seq.\ MXINT (MF-QAT)"), ("presinq17", r"Pre-SINQ"),
             ("FRDu_s0_a025", r"interp.\ $\alpha=0.25$"), ("FRDu_s0_a050", r"interp.\ $\alpha=0.5$"),
             ("FRDu_s0_a075", r"interp.\ $\alpha=0.75$")]


def r17_set():
    import revision as V
    return V.Set(["llama/r17.json"], ["llama/r17_self.json"], "real/r17", "stock17")


def seeds_of(st, arm):
    out = []
    for s in range(3):
        n = f"{arm}_s{s}"
        if st.l.get(f"{n}/Q4_K_M"):
            out.append(n)
    if not out and st.l.get(f"{arm}/Q4_K_M"):
        out = [arm]
    return out


def matched_table():
    import revision as V
    from statistics import mean, stdev
    st = r17_set()
    if not st.l.get("stock17/Q4_K_M"):
        return
    lines = []

    def fmt(vals, d=2, x=True):
        vals = [v for v in vals if v == v]
        if not vals:
            return "--"
        suf = "$\\times$" if x else ""
        if len(vals) == 1:
            return f"{vals[0]:.{d}f}{suf}"
        return f"{mean(vals):.{d}f}{suf}\\,$\\pm$\\,{stdev(vals):.{d}f}"

    for group in (R17_ARMS, R17_OTHER):
        for arm, label in group:
            runs = seeds_of(st, arm)
            if not runs:
                continue
            sm = [V.summary(st, n) for n in runs]
            cells = [label, str(len(runs)), fmt([st.D(n, "llama") for n in runs], 3, False)]
            for g in ("four", "low", "unseen"):
                cells.append(fmt([s.get(g, {}).get("adv", NAN) for s in sm]))
            cells.append(fmt([s["all"]["regress"] for s in sm], 1, False) if len(runs) > 1 else str(sm[0]["all"]["regress"]))
            cells.append(fmt([s["all"]["max_excess"] for s in sm], 3, False))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    write("matched", r"""\begin{table}[t]
\centering
\caption{Matched controls at Qwen3-1.7B. Upper block: every arm has half of its steps unquantized, the weight
anchor ($\lambda=50$), 8-bit AdamW and, per seed, the same data order; only the training perturbation differs.
Lower block: unanchored versions, sequential MXINT QAT adapted from MF-QAT, Pre-SINQ and post-training
interpolation of the unanchored
\method{} checkpoint. Geometric-mean advantage over the original by tier and over the unseen exporters of the
30-exporter roster (each tier pools llama.cpp exporters scored on WikiText-2 with library exporters scored on held-out
web text; Table~\ref{tab:matched-drift} separates them); regressions count exporters where the prepared checkpoint is further from the original than
the original's own export, and max excess is the largest such difference in KL. Mean $\pm$ standard deviation
over seeds where there are several.}
\label{tab:matched}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccc}
\toprule
Training & Seeds & Drift & 4 bits & 3 bits and below & Unseen & Regressions & Max excess \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def matched_pairs():
    """Paired bootstrap of the advantage of anchored FRD over each matched control (seed 0, same data order), over
    the unseen llama.cpp exporters and over the data-free libraries."""
    import revision as V
    st = r17_set()
    out = {}
    for arm, _ in R17_ARMS[1:]:
        n = f"{arm}_s0"
        if not st.l.get(f"{n}/Q4_K_M"):
            continue
        pair = V.Set(["llama/r17.json"], [], "real/r17", n)  # the control as the reference
        keys = [(k, s) for k, s, t, nov in V.ROSTER if nov == "unseen" and s == "llama"]
        out[arm] = {"unseen_llama": V.bootstrap(pair, "FRDa_s0", keys).get("geo"),
                    "libraries": V.bootstrap(pair, "FRDa_s0", [(k, s) for k, s, t, nov in V.ROSTER if s == "real"]).get("geo")}
    return out


if __name__ == "__main__":
    roster_table()
    matched_table()


def confirm_table():
    """The frozen-configuration 8B run with lambda=200 against the original, on one build: paired-bootstrap
    advantages for the exporters that decide the claim, the tier summaries, fresh text and 2048-token windows."""
    import revision as V
    st = V.Set(["llama/r8.json"], ["llama/r8_self.json"], "real/r8", "stock8b")
    if not st.l.get("RA200/Q4_K_M"):
        return
    fresh = V.Set(["llama/r8_fresh.json"], [], "real/r8", "stock8b")
    ctx = V.Set(["llama/r8_ctx2048b.json"], [], "real/r8", "stock8b")
    keys = ["Q8_0", "Q5_K_M", "Q4_K_M", "Q4_0", "IQ4_XS", "Q3_K_M", "Q2_K", "Q4_K_M-imat", "IQ4_XS-imat",
            "IQ3_XXS-imat", "Q2_K-imat"]
    lines = []

    def cell(s, k):
        b = V.bootstrap(s, "RA200", [(k, "llama")]).get(f"{k}|llama")
        if not b:
            return "--"
        a, (lo, hi) = b["adv"], b["ci"]
        t = f"{a:.2f} [{lo:.2f}, {hi:.2f}]"
        return rf"\textbf{{{t}}}" if lo > 1 else t

    for k in keys:
        lines.append(" & ".join([tex_fmt(k).replace(" (imatrix)", " im."), num(st.E("stock8b", k, "llama")),
                                 num(st.E("RA200", k, "llama")), cell(st, k), cell(fresh, k), cell(ctx, k)]) + r" \\")
    for k, label in (("bitsandbytes nf4", "NF4"), ("hqq 4-bit g64", "HQQ 4-bit"), ("mlx affine 3-bit g64", "MLX 3-bit")):
        b = V.bootstrap(st, "RA200", [(k, "real")]).get(f"{k}|real")
        c = "--" if not b else f"{b['adv']:.2f} [{b['ci'][0]:.2f}, {b['ci'][1]:.2f}]"
        lines.append(" & ".join([label, num(st.E("stock8b", k, "real")), num(st.E("RA200", k, "real")), c, "", ""]) + r" \\")
    write("confirm8b", r"""\begin{table}[t]
\centering
\caption{The 8B run with $\lambda=200$, retrained with the configuration frozen and evaluated against the
original on one llama.cpp build: KL on 100 WikiText-2 windows, and the advantage with a 95\% paired-bootstrap
interval on WikiText-2, on a fresh FineWeb-Edu region and with 2048-token windows (bold where the interval
excludes parity). Library rows use 24 held-out FineWeb-Edu sequences.}
\label{tab:confirm8b}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccc}
\toprule
Exporter & $E_f$ original & $E_f$ $\lambda{=}200$ & Advantage, WikiText-2 & Fresh text & 2048-token windows \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def r4_table():
    """4B with the same optimizer and hardware: unanchored, anchored and the frozen lambda=200 confirmation."""
    import revision as V
    st = V.Set(["llama/r4.json"], ["llama/r4_self.json"], "real/r4", "stock4b")
    if not st.l.get("R/Q4_K_M"):
        return
    lines = []
    def ci(b):
        return f"{b['adv']:.2f}$\\times$ [{b['ci'][0]:.2f}, {b['ci'][1]:.2f}]" if b else "--"

    below8 = [(k, "llama") for k, t, nov in V.LLAMA if k != "Q8_0"]
    four = [(k, "llama") for k, t, nov in V.LLAMA if t == "four"]
    for n, label in (("R", r"\method{}"), ("RA", r"\quad + anchor, $\lambda=50$"), ("RA200", r"\quad + anchor, $\lambda=200$")):
        if not st.l.get(f"{n}/Q4_K_M"):
            continue
        s = V.summary(st, n)
        cells = [label, num(st.D(n, "llama")), ci(V.bootstrap(st, n, below8).get("geo")),
                 ci(V.bootstrap(st, n, four).get("geo")), f"{s['unseen']['adv']:.2f}$\\times$",
                 str(s["all"]["regress"]), num(s["all"]["max_excess"])]
        lines.append(" & ".join(cells) + r" \\")
    write("r4", r"""\begin{table}[t]
\centering
\caption{Qwen3-4B with the same optimizer, hardware and build for all three runs: geometric-mean advantage over
the original, with 95\% paired-bootstrap intervals, across the 21 llama.cpp formats below 8 bits and across its
4-bit types alone; the unseen exporters, regressions and largest excess KL cover the 30-exporter roster as in
Table~\ref{tab:matched}. The $\lambda=200$ run tests a configuration frozen before it was trained.}
\label{tab:r4}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccc}
\toprule
Training & Drift & llama.cpp below 8 bits & llama.cpp 4-bit & Unseen & Regressions & Max excess \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def pareto_figure():
    """KL to the original against effective bits per parameter for every llama.cpp export of the original and the
    prepared 8B checkpoint, with each model's lower envelope."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import revision as V
    st = V.Set(["llama/r8.json"], [], "real/r8", "stock8b")
    if not st.l.get("RA200/Q4_K_M"):
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for n, color, label in (("stock8b", "#8c2d19", "original"), ("RA200", "#2f6f9f", r"$\lambda=200$ checkpoint")):
        bpw = V.bits_per_weight(st, n)
        pts = sorted((bpw[k], st.E(n, k, "llama")) for k in bpw if k != "Q8_0")
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color=color, label=label, alpha=0.85)
        # lower envelope: the smallest divergence available at or below each file size
        frontier = [(x, min(y for xx, y in pts if xx <= x)) for x in sorted(set(p[0] for p in pts))]
        ax.step([p[0] for p in frontier], [p[1] for p in frontier], where="post", color=color, lw=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("effective bits per parameter (file size)")
    ax.set_ylabel("KL to the original (nats)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "pareto8b.pdf")
    print("wrote figure pareto8b")


if __name__ == "__main__":
    confirm_table()
    r4_table()


# ------------------------------------------------------------------ retrospective held-out tests of the account
FAMILIES = [("data-free libraries", [r for r, _ in REAL_ROWS]), ("llama.cpp plain", PLAIN_ROWS),
            ("llama.cpp imatrix", IMAT_ROWS)]


def share_points(cfg):
    """Per exporter of the main table: the original's error E0, the prepared checkpoint's error E, and the drift D
    measured on the same text as E (llama.cpp's bf16 on WikiText-2, or the library harness's bf16 on web text)."""
    out = []
    for fam, rows in FAMILIES:
        for row in rows:
            real = row in dict(REAL_ROWS)
            E0, E = value(cfg, "ref", row), value(cfg, "frd", row)
            D = rk(cfg["real"], cfg["frd"], "fp") if real else value(cfg, "frd", "BF16")
            if all(v == v for v in (E0, E, D)) and E0 > 0:
                out.append(dict(fam=fam, row=row, E0=E0, E=E, D=D))
    return out


def anchor_points():
    """Residual stability: if anchoring changed only the drift, then E_anchored = E_unanchored - D_unanchored +
    D_anchored. One point per llama.cpp format measured for both runs (Q8_0 excluded)."""
    out = []
    for p in anchor_pairs():
        label, srcs, _, u, a, _ = p[:6]
        runs = [(label, a)] + [(label + r", $\lambda=200$", x[0]) for x in (p[6] if len(p) > 6 else [])]
        fmts = sorted({k.split("/", 1)[1] for d in srcs for k in d if k.startswith(u + "/")} - {"BF16", "Q8_0"})
        Du = lk(srcs, u, "BF16")
        for lab, name in runs:
            Da = lk(srcs, name, "BF16")
            for f in fmts:
                Eu, Ea = lk(srcs, u, f), lk(srcs, name, f)
                if all(v == v for v in (Eu, Ea, Du, Da)):
                    out.append(dict(model=lab, fmt=f, pred=Eu - Du + Da, E=Ea, Eu=Eu))
    return out


def prediction():
    """Shares fitted per family on 0.6B and 1.7B predict the 4B and 8B errors; the anchor test predicts each
    anchored run from its unanchored twin. Writes the numbers as macros and the two-panel figure."""
    from statistics import median
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = sizes()
    fit = {fam: median((p["E"] - p["D"]) / p["E0"] for k in ("0.6B", "1.7B") for p in share_points(S[k])
                       if p["fam"] == fam) for fam, _ in FAMILIES}
    held = [dict(p, size=k, pred=p["D"] + fit[p["fam"]] * p["E0"]) for k in ("4B", "8B") for p in share_points(S[k])]
    rel = sorted(abs(h["pred"] - h["E"]) / h["E"] for h in held)
    right = [h for h in held if (h["pred"] < h["E0"]) == (h["E"] < h["E0"])]
    wrong = [f"{h['size']} {h['row']}" for h in held if h not in right]
    anc = anchor_points()
    by = {}
    for p in anc:
        by.setdefault(p["model"], []).append((p["pred"] - p["E"]) / p["E"])
    stats = {m: (len(v), sorted(map(abs, v))[len(v) // 2], max(map(abs, v)), sum(v) / len(v)) for m, v in by.items()}
    for m, (n, med, mx, bias) in stats.items():
        print(f"anchor test {m}: n={n} median {med:.3f} max {mx:.3f} bias {bias:+.3f}")
    print("held-out:", len(held), "median", rel[len(rel) // 2], "winner right", len(right), "wrong", wrong, fit)
    qwen = [s for m, s in stats.items() if m.startswith("Qwen3") and "lambda" not in m]
    gem = stats.get("Gemma 3 1B")
    l200 = next((s for m, s in stats.items() if "lambda" in m), None)
    pct = lambda x: f"{100 * x:.0f}"
    mac = {
        "fitlib": f"{fit['data-free libraries']:.2f}", "fitplain": f"{fit['llama.cpp plain']:.2f}",
        "fitimat": f"{fit['llama.cpp imatrix']:.2f}", "heldn": str(len(held)),
        "heldmed": f"{100 * rel[len(rel) // 2]:.1f}", "heldright": str(len(right)),
        "ancqmedlo": pct(min(s[1] for s in qwen)), "ancqmedhi": pct(max(s[1] for s in qwen)),
        "ancqmax": pct(max(s[2] for s in qwen)), "ancqbiaslo": pct(min(-s[3] for s in qwen)),
        "ancqbiashi": pct(max(-s[3] for s in qwen)), "ancn": str(sum(s[0] for s in qwen)),
        "ancgmed": pct(gem[1]) if gem else "--", "ancgbias": pct(-gem[3]) if gem else "--",
        "anchmed": pct(l200[1]) if l200 else "--", "anchbias": pct(-l200[3]) if l200 else "--",
    }
    (T / "predict.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote predict macros")

    from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9))
    marks = {"data-free libraries": "o", "llama.cpp plain": "s", "llama.cpp imatrix": "^"}
    colors = {"4B": "#c2733e", "8B": "#8c2d19"}
    ax = axes[0]
    for h in held:
        ax.scatter(h["pred"], h["E"], marker=marks[h["fam"]], s=22, color=colors[h["size"]], alpha=0.85,
                   edgecolors="none", zorder=3)
    for fam, m in marks.items():
        ax.scatter([], [], marker=m, color="0.4", s=20, label=fam)
    for k, c in colors.items():
        ax.scatter([], [], marker="o", color=c, s=20, label=f"Qwen3 {k}")
    ax.set_title("(a) fitted on 0.6B and 1.7B, applied to 4B and 8B", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax = axes[1]
    cols = {"Qwen3 0.6B": "#7aa6c2", "Qwen3 1.7B": "#2f6f9f", "Qwen3 4B": "#c2733e", "Qwen3 8B": "#8c2d19",
            "Gemma 3 1B": "#5b8c4a"}
    for m in by:
        pts = [p for p in anc if p["model"] == m]
        c = cols.get(m, "#555555")
        ax.scatter([p["pred"] for p in pts], [p["E"] for p in pts], s=18, color=c, alpha=0.85, zorder=3,
                   marker="D" if "lambda" in m else "o", edgecolors="none",
                   label=m.replace("Qwen3 8B, $\\lambda=200$", "Qwen3 8B, $\\lambda=200$"))
    ax.set_title("(b) anchored runs, from their unanchored twins", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    # Axis limits from the data (positive by construction): taking them from the default linear limits, which
    # include a margin below zero, once left panel (b) with an empty log axis.
    groups = ([(h["pred"], h["E"]) for h in held], [(p["pred"], p["E"]) for p in anc])
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for ax, pts in zip(axes, groups):
        vals = [v for xy in pts for v in xy if v > 0]
        lo, hi = min(vals) / 1.3, max(vals) * 1.3
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.8, ls="--", zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
            axis.set_major_formatter(fmt)
            axis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=8)
        ax.set_xlabel("predicted KL to the original (nats)", fontsize=8.5)
        ax.grid(alpha=0.25, which="both", lw=0.5)
    axes[0].set_ylabel("measured KL to the original (nats)", fontsize=8.5)
    fig.tight_layout(w_pad=3.0)
    fig.savefig(FIG / "predict.pdf")
    print("wrote figure predict")
    prediction_detail(held, fit, anc)


def _bits_class(fmt: str) -> str:
    f = fmt.replace("-imat", "")
    if f.startswith(("Q2", "Q3", "IQ2", "IQ3", "IQ1")):
        return "low"
    if f.startswith(("Q4", "IQ4")):
        return "four"
    return "high"


def prediction_detail(held, fit, anc):
    """Error of the held-out-size prediction by family and size, against a baseline that carries each exporter's
    advantage over from 0.6B and 1.7B; and the anchor prediction against copying the unanchored error. Relative
    errors use the measured value as the denominator throughout."""
    from statistics import median
    S = sizes()
    small = {}
    for k in ("0.6B", "1.7B"):
        for p in share_points(S[k]):
            small.setdefault(p["row"], []).append(p["E0"] / p["E"])
    gm = lambda v: math.exp(sum(math.log(x) for x in v) / len(v))
    for h in held:
        h["base"] = h["E0"] / gm(small[h["row"]]) if h["row"] in small else NAN
    lab = {**dict(REAL_ROWS), **{r: tex_fmt(r) for r in PLAIN_ROWS + IMAT_ROWS}}
    rows, mac = [], {}
    fams = [("data-free libraries", "Libraries"), ("llama.cpp plain", "llama.cpp plain"),
            ("llama.cpp imatrix", "llama.cpp imatrix")]
    for size in ("4B", "8B"):
        for fam, flab in fams:
            hs = [h for h in held if h["size"] == size and h["fam"] == fam]
            if not hs:
                continue
            err = [(h["pred"] - h["E"]) / h["E"] for h in hs]
            berr = [(h["base"] - h["E"]) / h["E"] for h in hs if h["base"] == h["base"]]
            worst = max(hs, key=lambda h: abs(h["pred"] - h["E"]) / h["E"])
            right = sum((h["pred"] < h["E0"]) == (h["E"] < h["E0"]) for h in hs)
            bright = sum((h["base"] < h["E0"]) == (h["E"] < h["E0"]) for h in hs if h["base"] == h["base"])
            rows.append(f"{size} & {flab} & {len(hs)} & {100 * median(map(abs, err)):.1f}\\% & "
                        f"{100 * (worst['pred'] - worst['E']) / worst['E']:+.0f}\\% ({lab[worst['row']]}) & "
                        f"{right}/{len(hs)} & {100 * median(map(abs, berr)):.1f}\\% & {bright}/{len(berr)} \\\\")
    allerr = [abs(h["pred"] - h["E"]) / h["E"] for h in held]
    ball = [abs(h["base"] - h["E"]) / h["E"] for h in held if h["base"] == h["base"]]
    bright_all = sum((h["base"] < h["E0"]) == (h["E"] < h["E0"]) for h in held if h["base"] == h["base"])
    worst = max(held, key=lambda h: abs(h["pred"] - h["E"]) / h["E"])
    common = [h for h in held if h["base"] == h["base"]]
    cerr = [abs(h["pred"] - h["E"]) / h["E"] for h in common]
    cright = sum((h["pred"] < h["E0"]) == (h["E"] < h["E0"]) for h in common)
    mac |= {"heldcommonmed": f"{100 * median(cerr):.1f}", "heldcommonright": str(cright)}
    print("common set", len(common), "eq7 median", median(cerr), "right", cright)
    mac |= {"heldbasemed": f"{100 * median(ball):.1f}", "heldbaseright": str(bright_all),
            "heldbasen": str(len(ball)), "heldmax": f"{100 * (worst['pred'] - worst['E']) / worst['E']:.0f}",
            "heldmaxwhere": f"{worst['size']} {lab[worst['row']]}",
            "heldmean": f"{100 * sum(allerr) / len(allerr):.1f}"}
    print("held-out baseline median", median(ball), "right", bright_all, "/", len(ball), "worst", worst)
    # anchor prediction: exchange the drift, or copy the unanchored error unchanged
    arows = []
    groups = [("Qwen3, $\\lambda=50$", lambda m: m.startswith("Qwen3") and "lambda" not in m),
              ("Qwen3 8B, $\\lambda=200$", lambda m: "lambda" in m), ("Gemma 3 1B", lambda m: m == "Gemma 3 1B")]
    mae = lambda v: sum(map(abs, v)) / len(v)
    for glab, sel in groups:
        first = True
        for cls, clab in (("low", "3 bits and below"), ("four", "4 bits"), ("high", "5 and 6 bits"), (None, "all")):
            ps = [p for p in anc if sel(p["model"]) and (cls is None or _bits_class(p["fmt"]) == cls)]
            if not ps:
                continue
            ex = [p["pred"] - p["E"] for p in ps]
            cp = [p["Eu"] - p["E"] for p in ps]
            mrel = lambda v: median(abs(d) / p["E"] for d, p in zip(v, ps))
            arows.append(f"{glab if first else ''} & {clab} & {len(ps)} & {mae(ex):.4f} & {100 * mrel(ex):.1f}\\% & "
                         f"{mae(cp):.4f} & {100 * mrel(cp):.1f}\\% & \\\\")
            first = False
            if glab.startswith("Qwen3, "):
                key = {"low": "lo", "four": "four", "high": "hi", None: "all"}[cls]
                mac |= {f"anc{key}n": str(len(ps)), f"anc{key}exmae": f"{mae(ex):.4f}",
                        f"anc{key}exrel": f"{100 * mrel(ex):.1f}", f"anc{key}cpmae": f"{mae(cp):.4f}",
                        f"anc{key}cprel": f"{100 * mrel(cp):.1f}"}
            print("anchor", glab, clab, len(ps), "exchange", round(mae(ex), 4), round(mrel(ex), 3),
                  "copy", round(mae(cp), 4), round(mrel(cp), 3))
        arows.append("\\midrule")
    arows = arows[:-1]
    with open(T / "predict.tex", "a") as f:
        f.write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    write("predict_detail", r"""\begin{table}[t]
\centering
\caption{Retrospective held-out-size validation of Eq.~\ref{eq:model} by family and size: the number of exporters,
the median and the largest relative error of the prediction (measured value as denominator, positive when the
prediction is too high) and how many winners it names correctly, beside a baseline that carries each exporter's
geometric-mean advantage at 0.6B and 1.7B over unchanged. Below, the anchor test: each anchored checkpoint's
llama.cpp errors predicted from its unanchored twin by exchanging the drift, or by copying the unanchored error,
with the mean absolute error in nats and the median relative error.}
\label{tab:predict-detail}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llcccccc}
\toprule
 & & & \multicolumn{3}{c}{Eq.~\ref{eq:model}, fitted shares} & \multicolumn{2}{c}{advantage carried over} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-8}
Size & Family & $n$ & Median & Largest & Winners & Median & Winners \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
 & & & \multicolumn{2}{c}{exchange the drift} & \multicolumn{2}{c}{copy unanchored} & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Checkpoints & Formats & $n$ & MAE & Median & MAE & Median & \\
\midrule
""" + "\n".join(arows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    prediction()
    share_table()


# ------------------------------------------------------------------ Figure 1: where each checkpoint wins
def heatmap_figure():
    """Advantage over each checkpoint's own original model for every exporter of the fixed roster, all from the pinned
    llama.cpp build and the library harness: Google's QAT releases and anchored FRD on Gemma, FRD and Pre-SINQ on Qwen3,
    and FRD on Qwen3.5. Blue cells are exporters where the prepared checkpoint is closer to the original, red cells
    where the original's own quant is closer."""
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import revision as V
    sets = {"g3": V.Set(["llama/rg1.json"], [], "real/rg1", "orig1b"),
            "g4": V.Set(["llama/rg4e2.json"], [], "real/rg4e2", "orig_e2b"),
            "q17": V.Set(["llama/r17.json"], [], "real/r17", "stock17"),
            "q8": V.Set(["llama/r8.json"], [], "real/r8", "stock8b"),
            "q35": V.Set(["llama/r35_4b.json"], [], "real/r35_4b", "stock35_4b")}
    cols = [("Gemma 3 1B\nGoogle QAT", "g3", "qat1b"), ("Gemma 3 1B\nFRD", "g3", "RA"),
            ("Gemma 4 E2B\nGoogle QAT", "g4", "qat_e2b"), ("Gemma 4 E2B\nFRD", "g4", "RA"),
            ("Qwen3 1.7B\nFRD", "q17", "FRDa_s0"), ("Qwen3 1.7B\nPre-SINQ", "q17", "presinq17"),
            ("Qwen3 8B\nFRD", "q8", "RA200"), ("Qwen3 8B\nPre-SINQ", "q8", "presinq8"),
            ("Qwen3.5 4B\nFRD", "q35", "RA200")]
    rows = [(k, s) for k, s, _, _ in V.ROSTER]
    M = []
    for key, src in rows:
        line = []
        for _, s, n in cols:
            st = sets[s]
            e0, e = st.E(st.ref, key, src), st.E(n, key, src)
            line.append(e0 / e if (e0 == e0 and e == e and e > 0) else NAN)
        M.append(line)
    names = {"bitsandbytes nf4": "bnb NF4", "bitsandbytes nf4 double-quant": "bnb NF4 (dq)",
             "bitsandbytes fp4": "bnb FP4", "bitsandbytes fp4 double-quant": "bnb FP4 (dq)",
             "hqq 4-bit g64": "HQQ 4-bit", "hqq 3-bit g64": "HQQ 3-bit", "mlx affine 4-bit g64": "MLX 4-bit",
             "mlx affine 3-bit g64": "MLX 3-bit"}
    labels = [names.get(k, k.replace("-imat", " (im.)")) for k, _ in rows]
    cmap = LinearSegmentedColormap.from_list("adv", ["#b2452f", "#f0efec", "#2f6f9f"])
    fig, ax = plt.subplots(figsize=(8.4, 7.8))
    Z = [[math.log2(v) if v == v else NAN for v in r] for r in M]
    im = ax.imshow(Z, cmap=cmap, vmin=-2, vmax=2, aspect="auto")
    for i, r in enumerate(M):
        for j, v in enumerate(r):
            if v == v:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.0,
                        color="white" if abs(math.log2(v)) > 1.25 else "#1a1a19")
            else:
                ax.text(j, i, "--", ha="center", va="center", fontsize=6.0, color="#8a8a86")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[0] for c in cols], fontsize=6.6)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=7)
    for y in (11.5, 21.5):
        ax.axhline(y, color="white", lw=2.5)
    for x in (1.5, 3.5, 5.5, 7.5):
        ax.axvline(x, color="white", lw=2.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"], fontsize=7)
    cb.set_label("advantage over the original (log scale)", fontsize=7)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "heatmap.pdf")
    print("wrote figure heatmap")


if __name__ == "__main__":
    heatmap_figure()


# ------------------------------------------------------------------ SLQ's allocation on the original and on FRD
def slq_results():
    """KL and EAR against the original for uniform GPTQ and for SLQ's allocations under both estimators, applied to
    the original and to the anchored FRD checkpoint, with a paired bootstrap interval of the KL ratio over windows."""
    import random
    out = {}
    for est, suf in (("linear", ""), ("shapley", "_shapley")):
        a, f = load(f"slq/stock17{suf}.json"), load(f"slq/FRDa_s0{suf}.json")
        if not a or not f:
            continue
        out[est] = (a, f)
    if "linear" not in out:
        return None

    def ratio(ra, rf):
        ka, kf = ra["kl_seq"], rf["kl_seq"]
        rng, rs = random.Random(0), []
        for _ in range(2000):
            ii = [rng.randrange(len(ka)) for _ in ka]
            rs.append(sum(ka[i] for i in ii) / sum(kf[i] for i in ii))
        rs.sort()
        return ra["kl"] / rf["kl"], (rs[50], rs[1949])
    a, f = out["linear"]
    return dict(sets=out, ratio=ratio, over=a.get("meta", {}).get("group_overhead_bits", 0.25),
                drift=f["bf16"]["kl"], drift_ear=f["bf16"]["ear"])


def slq_table_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = slq_results()
    if not res:
        return
    sets, ratio, over = res["sets"], res["ratio"], res["over"]
    budgets = sorted({v["budget"] for a, _ in sets.values() for k, v in a.items() if k.startswith("slq")})

    import random

    def cell(a, f, key):
        if key not in a or key not in f:
            return "--"
        r, (lo, hi) = ratio(a[key], f[key])
        t = f"{a[key]['kl']:.3f} / {f[key]['kl']:.3f} ({r:.2f}$\\times$)"
        return rf"\textbf{{{t}}}" if lo > 1 else t

    def ear_cell(a, f, key):
        """Full-vocabulary EAR of the original's deployment / the prepared one's: bold where the paired interval of
        the difference lies above zero (prepared better), italic where it lies below (original better)."""
        if key not in a or key not in f:
            return "--"
        ea, ef = a[key]["ear_seq"], f[key]["ear_seq"]
        rng, ds = random.Random(0), []
        for _ in range(2000):
            ii = [rng.randrange(len(ea)) for _ in ea]
            ds.append(sum(ef[i] - ea[i] for i in ii) / len(ii))
        ds.sort()
        t = f"{a[key]['ear']:.3f} / {f[key]['ear']:.3f}".replace("0.", ".")
        return rf"\textbf{{{t}}}" if ds[50] > 0 else (rf"\emph{{{t}}}" if ds[1949] < 0 else t)
    lines = []
    for b in budgets:
        key = f"slq{b:.2f}"
        ua, uf = sets["linear"]
        u = f"uniform{int(b)}" if float(b).is_integer() else None
        cells = [f"{b + over:.2f}", cell(ua, uf, u) if u else "--", ear_cell(ua, uf, u) if u else "--"]
        for est in ("linear", "shapley"):
            cells += [cell(*sets[est], key), ear_cell(*sets[est], key)] if est in sets else ["--", "--"]
        lines.append(" & ".join(cells) + r" \\")
    write("slq", r"""\begin{table}[t]
\centering
\caption{GPTQ deployments of the original Qwen3-1.7B and of the anchored \method{} checkpoint, both judged against
the original on 48 held-out FineWeb-Edu windows. KL: the original's deployment / the prepared checkpoint's, and
their ratio (bold where its 95\% paired-bootstrap interval lies above one). EAR: full-vocabulary EAR of the two
deployments (bold where the paired interval of the difference favours the prepared checkpoint, italic where it
favours the original). Bits per weight include each group's scale and zero point. Uniform GPTQ uses one width
throughout; the SLQ columns use SLQ's allocation with its linear or Shapley sensitivity estimates, both at reduced
cost (\S\ref{sec:slq}). The prepared checkpoint's own drift is """ +
          f"{res['drift']:.4f} nats (EAR {res['drift_ear']:.3f})." + r"""}
\label{tab:slq}
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Uniform GPTQ} & \multicolumn{2}{c}{SLQ, linear estimates} & \multicolumn{2}{c}{SLQ, Shapley estimates} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Bits & KL & EAR & KL & EAR & KL & EAR \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    styles = {"linear": "-", "shapley": "--"}
    for est, (a, f) in sets.items():
        for d, color, who in ((a, "#8c2d19", "original"), (f, "#2f6f9f", "FRD")):
            pts = sorted((v["bits"] + over, v["kl"]) for k, v in d.items() if k.startswith("slq"))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], styles[est], color=color, lw=1.3, marker="o", ms=3,
                    label=f"SLQ ({est}) on the {who}")
    for d, color in ((sets["linear"][0], "#8c2d19"), (sets["linear"][1], "#2f6f9f")):
        pts = sorted((v["bits"] + over, v["kl"]) for k, v in d.items() if k.startswith("uniform"))
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], color=color, marker="s", s=22, zorder=3)
    ax.axhline(res["drift"], color="#2f6f9f", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("average bits per weight")
    ax.set_ylabel("KL to the original (nats)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "slq.pdf")
    print("wrote figure slq")


if __name__ == "__main__":
    slq_table_figure()


# ------------------------------------------------------------------ task accuracy with paired per-item intervals
def paired_task_rows(d: dict, ref: str, name: str, fm: list[str], b: int = 2000) -> list[str]:
    """Accuracy of the original and the prepared checkpoint after each export, with the paired difference and its
    95% bootstrap interval over items (both models answer the same items)."""
    import random
    lines = []
    for task, disp in (("mmlu", "MMLU"), ("hellaswag", "HellaSwag"), ("arc", "ARC")):
        cells = [disp]
        for f in fm:
            a = d.get(f"{ref}/{f}", {}).get("tasks", {}).get(task, {})
            p = d.get(f"{name}/{f}", {}).get("tasks", {}).get(task, {})
            ia, ip = a.get("items", ""), p.get("items", "")
            n = min(len(ia), len(ip))
            if not n:
                cells.append("--")
                continue
            rng, ds = random.Random(0), []
            for _ in range(b):
                ii = [rng.randrange(n) for _ in range(n)]
                ds.append(100 * sum(int(ip[i]) - int(ia[i]) for i in ii) / n)
            ds.sort()
            dlt = 100 * (sum(map(int, ip[:n])) - sum(map(int, ia[:n]))) / n
            s = f"{p['acc']:.1f} ({dlt:+.1f})"
            cells.append(rf"\textbf{{{s}}}" if ds[int(0.025 * b)] > 0 else (rf"\underline{{{s}}}" if ds[int(0.975 * b) - 1] < 0 else s))
        lines.append(" & ".join(cells) + r" \\")
    return lines


def confirm_tasks_table():
    d = load("llama/r8.json")
    if not d.get("RA200/Q4_K_M", {}).get("tasks"):
        return
    fm = ["BF16", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K", "Q4_K_M-imat", "IQ3_XXS-imat"]
    orig = []
    for task, disp in (("mmlu", "MMLU"), ("hellaswag", "HellaSwag"), ("arc", "ARC")):
        orig.append(" & ".join([disp] + [num(d.get(f"stock8b/{f}", {}).get("tasks", {}).get(task, {}).get("acc", NAN), 1)
                                         for f in fm]) + r" \\")
    head = " & ".join(tex_fmt(f).replace(" (imatrix)", " im.") for f in fm)
    rows = paired_task_rows(d, "stock8b", "RA200", fm)
    none_below = "" if any("underline" in r for r in rows) else " (no cell is)"
    write("confirm_tasks", r"""\begin{table}[t]
\centering
\caption{Zero-shot multiple-choice accuracy (\%) of the original Qwen3-8B and of the retrained $\lambda=200$
checkpoint after each llama.cpp export, scored on the same items with the same build in llama.cpp's multiple-choice
mode (ARC pools the Easy and Challenge validation sets; MMLU is scored without few-shot examples, so values are not
comparable to leaderboard figures). In parentheses, the paired
difference in points; bold where its 95\% bootstrap interval over items lies above zero, underlined where it lies
below""" + none_below + r""".}
\label{tab:confirm-tasks}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccc}
\toprule
 & """ + head + r""" \\
\midrule
\multicolumn{8}{l}{\emph{Original}} \\
""" + "\n".join(orig) + r"""
\midrule
\multicolumn{8}{l}{\emph{$\lambda=200$ checkpoint (paired difference)}} \\
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    confirm_tasks_table()


# ------------------------------------------------------------------ preparation by training against Pre-SINQ
def presinq_table():
    """Anchored FRD, Pre-SINQ and (when measured) Pre-SINQ applied to the FRD checkpoint, against the original at 1.7B
    and 8B: drift, geometric-mean advantage by exporter group, regressions and the worst exporter."""
    import revision as V
    sets = [("Qwen3 1.7B", V.Set(["llama/r17.json"], [], "real/r17", "stock17"),
             [("FRDa_s0", r"\method{}, $\lambda=50$"), ("presinq17", "Pre-SINQ"),
              ("presinqFRD_s0", r"Pre-SINQ on \method{}")]),
            ("Qwen3 8B", V.Set(["llama/r8.json"], [], "real/r8", "stock8b"),
             [("RA200", r"\method{}, $\lambda=200$"), ("presinq8", "Pre-SINQ")])]
    groups = (("plain", lambda k, s: s == "llama" and not k.endswith("-imat")),
              ("imat", lambda k, s: s == "llama" and k.endswith("-imat")),
              ("libs", lambda k, s: s == "real"))
    lines = []
    for label, st, arms in sets:
        first = True
        for n, disp in arms:
            if not st.l.get(f"{n}/Q4_K_M"):
                continue
            cells = [label if first else "", disp, num(st.D(n, "llama"), 4)]
            first = False
            for _, sel in groups:
                cells.append(f"{V.summary(st, n, select=lambda k, s, t, nv: sel(k, s))['all']['adv']:.2f}$\\times$")
            s = V.summary(st, n)
            worst = min(((st.E(st.ref, k, src) / st.E(n, k, src), k) for k, src, t, nv in V.ROSTER
                         if st.E(n, k, src) == st.E(n, k, src)), default=(NAN, ""))
            cells += [f"{s['unseen']['adv']:.2f}$\\times$", str(s["unseen"]["regress"]),
                      f"{worst[0]:.2f}$\\times$ ({tex_fmt(worst[1]).replace(' (imatrix)', ' im.').replace('bitsandbytes', 'bnb')})"]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    write("presinq", r"""\begin{table}[t]
\centering
\caption{Preparation by training against Pre-SINQ's function-preserving rescaling and, at 1.7B, Pre-SINQ applied to
the \method{} checkpoint, all scored against the original on the 30-exporter roster: drift, geometric-mean advantage over llama.cpp types without and with an importance
matrix and over the data-free libraries, over the unseen exporters with the number that regress, and the worst
exporter.}
\label{tab:presinq}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccccccl}
\toprule
Model & Preparation & Drift & Plain & Imatrix & Libraries & Unseen & Regressions & Worst \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    presinq_table()


# ------------------------------------------------------------------ inference speed (llama-bench, one H100)
def speed_table():
    d = load("speed/r8.json")
    if not d:
        return
    st = merged("llama/r8.json")
    lines = []
    for k in [k.split("/", 1)[1] for k in d if k.startswith("stock8b/")]:
        o, p = d.get(f"stock8b/{k}"), d.get(f"RA200/{k}")
        e0, e = kld(st, "stock8b", k) if k != "BF16" else 0.0, kld(st, "RA200", k)
        lines.append(" & ".join([tex_fmt(k).replace(" (imatrix)", " im."), f"{o['file_bytes'] / 1e9:.2f}",
                                 f"{o['pp512']['tok_s']:,.0f}".replace(",", "{,}"), f"{o['tg128']['tok_s']:.0f}",
                                 "--" if not p else f"{p['tg128']['tok_s']:.0f}", num(e0), num(e)]) + r" \\")
    write("speed", r"""\begin{table}[t]
\centering
\caption{Size and speed of llama.cpp exports of Qwen3-8B on one H100 (llama-bench, 512-token prompt, 128 generated
tokens, five repetitions), with KL to the original. The prepared checkpoint's exports have the same sizes and
formats; its generation speed was measured for four of them.}
\label{tab:speed}
\footnotesize
\begin{tabular}{lcccccc}
\toprule
 & & \multicolumn{3}{c}{Tokens per second} & \multicolumn{2}{c}{KL to the original} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}
Export & GB & Prompt & Generation & Generation, prepared & Original & Prepared \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


PRESINQ8, PRESINQ8_FILE = "presinq8", "llama/r8.json"


def frontier_figure():
    """(a) KL to the original against file size for every llama.cpp export of the roster, original and prepared 8B, with
    the best KL available at or below each size; (b) against generation speed for the exports whose speed was measured,
    the prepared checkpoint's speed measured for four of them (filled) and taken as the original's for the rest
    (hollow). Prints the movement of the storage frontier."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    d, st = load("speed/r8.json"), merged("llama/r8.json")
    if not d:
        return
    ps = PRESINQ8  # the Pre-SINQ checkpoint shown on the storage panel (no speed was measured for it)
    st.update({k: v for k, v in load(PRESINQ8_FILE).items() if k.startswith(ps + "/")})
    fmts = sorted({k.split("/", 1)[1] for k in st if k.startswith("stock8b/")} - {"BF16"})
    names = ("stock8b", "RA200", ps)
    size = {n: [(f, st[f"{n}/{f}"]["file_bytes"] / 1e9, st[f"{n}/{f}"]["kld"]) for f in fmts if f"{n}/{f}" in st]
            for n in names}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    style = {"stock8b": ("#8c2d19", "original", "o"), "RA200": ("#2f6f9f", r"\method{} ($\lambda=200$)".replace(
        r"\method{}", "FRD"), "D")}
    pstyle = ("#6b8e23", "Pre-SINQ", "s")
    P = size[ps]
    if P:
        axes[0].scatter([q[1] for q in P], [q[2] for q in P], s=14, color=pstyle[0], marker=pstyle[2], label=pstyle[1],
                        zorder=2, alpha=0.85)
        xs = sorted(set(q[1] for q in P))
        env = [(x, min(q[2] for q in P if q[1] <= x)) for x in xs]
        axes[0].step([e[0] for e in env], [e[1] for e in env], where="post", color=pstyle[0], lw=0.8, ls="--")
    # which checkpoint gives the most faithful export at each storage budget
    for x in sorted(set(q[1] for q in size["stock8b"])):
        best = {n: min((q for q in size[n] if q[1] <= x + 0.02), key=lambda q: q[2], default=None) for n in names}
        win = min((n for n in names if best[n]), key=lambda n: best[n][2])
        print(f"three-way frontier {x:.2f} GB: " + ", ".join(f"{n} {best[n][0]} {best[n][2]:.4f}" for n in names
                                                             if best[n]) + f" -> {win}")
    for n, (c, lab, m) in style.items():
        P = size[n]
        axes[0].scatter([q[1] for q in P], [q[2] for q in P], s=16, color=c, marker=m, label=lab, zorder=3)
        xs = sorted(set(q[1] for q in P))
        env = [(x, min(q[2] for q in P if q[1] <= x)) for x in xs]
        axes[0].step([e[0] for e in env], [e[1] for e in env], where="post", color=c, lw=0.9)
    # frontier movement at each size where the original's frontier steps down
    out, prev = [], None
    for x in sorted(set(q[1] for q in size["stock8b"])):
        b0 = min((q for q in size["stock8b"] if q[1] <= x + 1e-6), key=lambda q: q[2])
        b1 = min((q for q in size["RA200"] if q[1] <= x + 1e-6), key=lambda q: q[2])
        if prev != b0[0]:
            out.append((x, b0, b1))
            print(f"storage frontier {x:.2f} GB: original {b0[0]} {b0[2]:.4f}, prepared {b1[0]} {b1[2]:.4f} "
                  f"({100 * (b1[2] / b0[2] - 1):+.0f}%)")
        prev = b0[0]
    show = {"IQ2_M-imat": (-4, -9, "right"), "IQ3_XXS-imat": (-4, -9, "right"), "IQ4_XS-imat": (-4, -9, "right"),
            "Q5_K_M": (4, 3, "left"), "Q8_0": (-4, 3, "right")}
    for x, b0, _ in out:
        if b0[0] in show:
            dx, dy, ha = show[b0[0]]
            axes[0].annotate(tex_fmt(b0[0]).replace(" (imatrix)", " im.").replace("\\_", "_"), (b0[1], b0[2]),
                             fontsize=6, xytext=(dx, dy), textcoords="offset points", color="0.35", ha=ha)
    # speed panel: measured exports only
    measured = {k.split("/", 1)[1] for k in d if k.startswith("RA200/")} - {"BF16"}
    for n, (c, lab, m) in style.items():
        pts = []
        for k in [k.split("/", 1)[1] for k in d if k.startswith("stock8b/")]:
            if k == "BF16":
                continue
            own = d.get(f"{n}/{k}") if n == "RA200" else d[f"stock8b/{k}"]
            tg = (own or d[f"stock8b/{k}"])["tg128"]["tok_s"]
            pts.append((k, tg, kld(st, n, k), n == "stock8b" or k in measured))
        for filled in (True, False):
            q = [p for p in pts if p[3] == filled]
            axes[1].scatter([p[1] for p in q], [p[2] for p in q], s=16, marker=m, zorder=3,
                            facecolors=c if filled else "none", edgecolors=c)
        xs = sorted(set(p[1] for p in pts))
        env = [(x, min(p[2] for p in pts if p[1] >= x)) for x in xs]
        axes[1].step([e[0] for e in env], [e[1] for e in env], where="pre", color=c, lw=0.9)
    for ax in axes:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(alpha=0.25, which="both", lw=0.5)
        ax.tick_params(labelsize=8)
    axes[0].set_xlabel("file size (GB), all 22 llama.cpp exports", fontsize=8.5)
    axes[1].set_xlabel("generation speed on one H100 (tokens/s), measured exports", fontsize=8.5)
    axes[0].set_ylabel("KL to the original (nats)", fontsize=8.5)
    axes[0].set_title("(a) fidelity against storage", fontsize=9)
    axes[1].set_title("(b) fidelity against speed", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG / "frontier8b.pdf")
    print("wrote figure frontier8b")


if __name__ == "__main__":
    speed_table()
    frontier_figure()


# ------------------------------------------------------------------ Gemma 4: lock-in and the head-to-head at E2B
def gemma4_sets():
    import revision as V
    return [("E2B", V.Set(["llama/rg4e2.json"], ["llama/rg4e2_self.json"], "real/rg4e2", "orig_e2b"),
             [("qat_e2b", r"Google QAT (Q4\_0)"), ("RA", r"\method{}, $\lambda=50$")]),
            ("E4B", V.Set(["llama/rg4e4.json"], ["llama/rg4e4_self.json"], "real/rg4e4", "orig_e4b"),
             [("qat_e4b", r"Google QAT (Q4\_0)")])]


def gemma4_lockin():
    """Per-format divergence from the original for Google's Gemma 4 Q4_0 QAT checkpoints, with their self error."""
    fm = ["BF16", "Q8_0", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_1", "Q4_0", "IQ4_NL", "IQ4_XS", "Q3_K_M", "Q2_K"]
    sets = {g: (load(f"llama/rg4{g}.json"), load(f"llama/rg4{g}_self.json")) for g in ("e2", "e4")}
    if not all(sets[g][0] for g in sets):
        return
    rows = []
    for f in fm:
        cells = [tex_fmt(f)]
        for g in ("e2", "e4"):
            c, sf = sets[g]
            o, q, qs = kld(c, f"orig_{g}b", f), kld(c, f"qat_{g}b", f), kld(sf, f"qat_{g}b", f)
            if f == "BF16":
                o, qs = 0.0, 0.0
            pair = bold_min([o, q]) if f != "BF16" else [num(o), num(q)]
            cells += pair + [num(qs)]
        rows.append(" & ".join(cells) + r" \\")
    write("gemma4_lockin", r"""\begin{table}[t]
\centering
\caption{Gemma~4 Q4\_0 QAT checkpoints, published unquantized, against the original models through llama.cpp on the
pinned build (100 WikiText-2 windows). Each entry is $E_f$ against the original bf16 model (lower is better), the
better of original and QAT in bold; ``self'' is the QAT checkpoint's error against its own bf16 weights.}
\label{tab:gemma4-lockin}
\small
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{3}{c}{Gemma 4 E2B-it} & \multicolumn{3}{c}{Gemma 4 E4B-it} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Format & Original & QAT & QAT self & Original & QAT & QAT self \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def gemma4_table():
    """Roster summary for Gemma 4: drift, geometric-mean advantage over the original by exporter group and overall,
    regressions and the worst exporter, for Google's QAT checkpoints and the anchored FRD run at E2B."""
    import revision as V
    groups = (("plain", lambda k, s: s == "llama" and not k.endswith("-imat")),
              ("imat", lambda k, s: s == "llama" and k.endswith("-imat")),
              ("libs", lambda k, s: s == "real"))
    lines = []
    for label, st, arms in gemma4_sets():
        first = True
        for n, disp in arms:
            if not st.l.get(f"{n}/Q4_K_M"):
                continue
            cells = [f"Gemma 4 {label}" if first else "", disp, num(st.D(n, "llama"), 4)]
            first = False
            for _, sel in groups:
                v = V.summary(st, n, select=lambda k, s, t, nv: sel(k, s))["all"]["adv"]
                cells.append(f"{v:.2f}$\\times$")
            s = V.summary(st, n)
            advs = [(st.E(st.ref, k, src) / st.E(n, k, src), k) for k, src, t, nv in V.ROSTER
                    if st.E(n, k, src) == st.E(n, k, src) and st.E(st.ref, k, src) == st.E(st.ref, k, src)]
            worst = min(advs, default=(NAN, ""))
            cells += [f"{s['all']['adv']:.2f}$\\times$", f"{sum(a < 1 for a, _ in advs)}/{len(advs)}",
                      f"{worst[0]:.2f}$\\times$ ({tex_fmt(worst[1]).replace(' (imatrix)', ' im.').replace('bitsandbytes', 'bnb')})"]
            lines.append(" & ".join(cells) + r" \\")
        if not first:
            lines.append(r"\midrule")
    if not lines:
        return
    write("gemma4", r"""\begin{table}[t]
\centering
\caption{Gemma~4 on the 30-exporter roster, scored against each original model: drift, geometric-mean advantage over
the original's own quants in llama.cpp without and with an importance matrix, through the data-free libraries and
overall, the number of exporters under which the checkpoint is further from the original than the original's own
quant, and the worst exporter.}
\label{tab:gemma4}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccccll}
\toprule
Model & Checkpoint & Drift & Plain & Imatrix & Libraries & All & Regressions & Worst \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def gemma4_dsc():
    import revision as V
    sets = {label: st for label, st, _ in gemma4_sets()}
    if not all(st.l.get(f"qat_{l.lower()}/Q4_0") and st.s for l, st in sets.items()):
        return
    dsc_figure([(sets["E2B"], "qat_e2b", "Gemma 4 E2B QAT"), (sets["E4B"], "qat_e4b", "Gemma 4 E4B QAT")],
               out="dsc_gemma4")


if __name__ == "__main__":
    gemma4_lockin()
    gemma4_table()
    gemma4_dsc()


# ------------------------------------------------------------------ Qwen3.5: the hybrid architecture
def qwen35_table():
    """Anchored FRD (lambda = 200, fixed in advance) on the Qwen3.5 base models against each original, on the 30-exporter
    roster: drift, geometric-mean advantage by group, over the unseen exporters (with its paired interval) and overall,
    the regressions and the worst exporter."""
    import revision as V
    groups = (("plain", lambda k, s: s == "llama" and not k.endswith("-imat")),
              ("imat", lambda k, s: s == "llama" and k.endswith("-imat")),
              ("libs", lambda k, s: s == "real"))
    lines = []
    for size, label in (("08b", "0.8B"), ("2b", "2B"), ("4b", "4B"), ("9b", "9B")):
        st = V.Set([f"llama/r35_{size}.json"], [f"llama/r35_{size}_self.json"], f"real/r35_{size}", f"stock35_{size}")
        if not st.l.get("RA200/Q4_K_M"):
            continue
        cells = [label, num(st.D("RA200", "llama"), 4)]
        for _, sel in groups:
            cells.append(f"{V.summary(st, 'RA200', select=lambda k, s, t, nv: sel(k, s))['all']['adv']:.2f}$\\times$")
        bu = V.bootstrap(st, "RA200", [(k, s) for k, s, t, nv in V.ROSTER if nv == "unseen"])
        s = V.summary(st, "RA200")
        advs = [(st.E(st.ref, k, src) / st.E("RA200", k, src), k) for k, src, t, nv in V.ROSTER
                if st.E("RA200", k, src) == st.E("RA200", k, src)]
        worst = min(advs, default=(NAN, ""))
        cells += [f"{bu['geo']['adv']:.2f}$\\times$ [{bu['geo']['ci'][0]:.2f}, {bu['geo']['ci'][1]:.2f}]",
                  f"{s['all']['adv']:.2f}$\\times$", f"{sum(a < 1 for a, _ in advs)}/{len(advs)}",
                  f"{worst[0]:.2f}$\\times$ ({tex_fmt(worst[1]).replace(' (imatrix)', ' im.')})"]
        lines.append(" & ".join(cells) + r" \\")
    if not lines:
        return
    write("qwen35", r"""\begin{table}[t]
\centering
\caption{Anchored \method{} on the Qwen3.5 base models, whose layers mix linear and full attention, with the
configuration fixed before any Qwen3.5 result ($\lambda = 200$, as in the 8B confirmation), scored against each
original on the 30-exporter roster: drift, geometric-mean advantage in llama.cpp without and with an importance matrix
and through the data-free libraries, over the unseen exporters with its paired 95\% interval and overall, the number
of exporters that regress and the worst one.}
\label{tab:qwen35}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccll}
\toprule
Size & Drift & Plain & Imatrix & Libraries & Unseen & All & Regressions & Worst \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    qwen35_table()

# ------------------------------------------------------------------ Qwen3.5: what training through formats reaches
def qwen35_coverage_table():
    rows = load("qwen35/coverage.json")
    if not rows:
        return
    lines = []
    for r in rows:
        lab = r["model"].split("/")[1].replace("-Base", "").replace("Qwen3.5-", "Qwen3.5 ").replace("Qwen3-", "Qwen3 ")
        tot, lin = r["total"], r["decoder_linear"]
        miss = r["decoder_linear_not_reached"]
        lines.append(" & ".join([
            lab, f"{tot / 1e9:.2f}", f"{100 * r['embedding'] / tot:.0f}\\%" + ("" if r["tied_embeddings"] else "$^\\dagger$"),
            f"{100 * lin / tot:.0f}\\%", f"{r['layers_linear_attention']}/{r['layers_full_attention']}",
            f"{100 * r['linear_attention'] / lin:.0f}\\%" if r["linear_attention"] else "--",
            f"{100 * r['trained_through_formats'] / lin:.2f}\\%",
            f"{miss / 1e6:.1f}M" if miss else "--"]) + r" \\")
    write("qwen35_coverage", r"""\begin{table}[t]
\centering
\caption{What training through formats reaches in Qwen3 and Qwen3.5 (text model only; vision tower and
multi-token-prediction head excluded): parameters; the share in the input embedding table, which is tied to the output
head except where marked $\dagger$, in which case the column counts the embedding and the separate output head of the
same size together (for Qwen3-8B, about 7.6\% each); no training format quantizes these, but llama.cpp and MLX do; the share in the decoder's linear
layers, which every exporter quantizes, the number of linear-attention and full-attention layers, the linear-attention
share of the decoder's linear weights, and how much of them the training formats reach. The only decoder weights not
reached are the 16- or 32-row gate projections of the linear-attention layers (\texttt{in\_proj\_a},
\texttt{in\_proj\_b}), whose row count of 16 or 32 is not divisible by 128.}
\label{tab:qwen35-coverage}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}
\toprule
Model & Params (B) & Embedding (+head$^\dagger$) & Decoder linear & Layers (lin./full) & Linear attention & Reached & Not reached \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    qwen35_coverage_table()

# ------------------------------------------------------------------ IFEval after native llama.cpp exports
def _paired_diff(a: dict, b: dict, col: int = 0, nb: int = 2000, seed: int = 0):
    """Mean of b - a over the prompts both scored (column 0: strict prompt-level accuracy), with a paired bootstrap
    95% interval; returned in percentage points."""
    import random
    docs = sorted(set(a) & set(b), key=int)
    d = [b[k][col] - a[k][col] for k in docs]
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(nb))
    return 100 * sum(d) / len(d), (100 * boots[int(0.025 * nb)], 100 * boots[int(0.975 * nb) - 1])


def ifeval_gguf_table():
    fams = [("Gemma 3 1B", "ifeval_gguf/gemma3_1b.json", "orig1b", "qat1b", "RArt"),
            ("Gemma 4 E2B", "ifeval_gguf/gemma4_e2b.json", "orig_e2b", "qat_e2b", "RArt")]
    fmts = [("BF16", "BF16"), ("Q4_0", "Q4\\_0"), ("Q4_K_M-imat", "Q4\\_K\\_M im.")]
    lines, out = [], {}
    ci = lambda v: f"{v[0]:+.1f} [{v[1][0]:+.1f}, {v[1][1]:+.1f}]"
    for fam, path, o, q, r in fams:
        d = load(path)
        if not d:
            continue
        first = True
        ref = d.get(f"{o}/BF16", {}).get("items")
        for f, flab in fmts:
            O, Q, R = (d.get(f"{n}/{f}", {}) for n in (o, q, r))
            if not (O and Q and R):
                continue
            acc = lambda x: f"{100 * x['prompt_level_strict_acc']:.1f}"
            cells = [fam if first else "", flab, acc(O), acc(Q), acc(R),
                     ci(_paired_diff(O["items"], Q["items"])), ci(_paired_diff(O["items"], R["items"])),
                     ci(_paired_diff(Q["items"], R["items"]))]
            out[f"{fam}/{f}"] = {"orig": O["prompt_level_strict_acc"], "qat": Q["prompt_level_strict_acc"],
                                 "frd": R["prompt_level_strict_acc"],
                                 "qat_vs_orig": _paired_diff(O["items"], Q["items"]),
                                 "frd_vs_orig": _paired_diff(O["items"], R["items"]),
                                 "frd_vs_qat": _paired_diff(Q["items"], R["items"]),
                                 "frd_vs_origbf16": _paired_diff(ref, R["items"]) if ref else None,
                                 "qat_vs_origbf16": _paired_diff(ref, Q["items"]) if ref else None}
            first = False
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    for k, v in out.items():
        print("ifeval", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    if not lines:
        return
    write("ifeval_gguf", r"""\begin{table}[t]
\centering
\caption{Instruction following after native llama.cpp exports: IFEval strict prompt-level accuracy (\%) of the
original, Google's QAT checkpoint and anchored \method{}, each exported to BF16, Q4\_0 and Q4\_K\_M with an
importance matrix, served by llama-server with the chat template stored in the file and scored by the evaluation
harness; then paired differences in points over the 541 prompts, with 95\% bootstrap intervals, against the
original's export in the same format and between \method{} and QAT. The \method{} checkpoints are retrained with
the recorded commands (Appendix~\ref{app:compute}).}
\label{tab:ifeval-gguf}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccclll}
\toprule
 & & \multicolumn{3}{c}{Accuracy} & \multicolumn{3}{c}{Paired difference (points)} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Model & Export & Original & QAT & \method{} & QAT $-$ original & \method{} $-$ original & \method{} $-$ QAT \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    ifeval_gguf_table()

# ------------------------------------------------------------------ matched drift: FRD against moment-matched noise
SWEEP = [("FRD", [("FRDa25_s0", 25), ("FRDa_s0", 50), ("FRDa_s1", 50), ("FRDa_s2", 50), ("FRDu_s0", 0)]),
         ("RN", [("RNa_s0", 50), ("RNa_s1", 50), ("RNa100_s0", 100), ("RNa200_s0", 200), ("RNu_s0", 0)])]


def sweep_set():
    import revision as V
    return V.Set(["llama/r17.json", "llama/r17_sweep.json"], ["llama/r17_self.json", "llama/r17_sweep_self.json"],
                 "real/r17_sweep", "stock17")


def sweep_points():
    """Drift and tier advantages of every FRD and moment-matched-noise run at 1.7B, unanchored or anchored at any
    strength. Library results live in two folders (the matched controls' and the sweep's)."""
    import revision as V
    st = sweep_set()
    pts = []
    for fam, runs in SWEEP:
        for n, lam in runs:
            if not st.l.get(f"{n}/Q4_K_M"):
                continue
            real = "real/r17_sweep" if load(f"real/r17_sweep/{n}.json") else "real/r17"
            s2 = V.Set(["llama/r17.json", "llama/r17_sweep.json"], [], real, "stock17")
            s2.rref = "stock17"
            sm = V.summary(s2, n)
            libs = V.summary(s2, n, select=lambda k, s, t, nv: s == "real").get("all", {}).get("adv", NAN)
            # llama.cpp-only tiers, so that each aggregate comes from one evaluation text (WikiText-2) and can be
            # set against the drift measured on that text; the libraries are scored on held-out web text
            lc = V.summary(s2, n, select=lambda k, s, t, nv: s == "llama")
            Dweb = load(f"{real}/{n}.json").get("fp", {}).get("kl", NAN)
            pts.append(dict(fam=fam, name=n, lam=lam, D=st.D(n, "llama"), Dweb=Dweb, four=lc["four"]["adv"],
                            low=lc["low"]["adv"], unseen=lc["unseen"]["adv"], all=sm["all"]["adv"], libs=libs,
                            regress=sm["all"]["regress"]))
    return pts


def _interp_log(pts, D, key):
    """Advantage at drift D by linear interpolation in (log drift, log advantage) between the two runs of one family
    that bracket D; None if no pair brackets it."""
    ps = sorted((p["D"], p[key]) for p in pts)
    for (d0, a0), (d1, a1) in zip(ps, ps[1:]):
        if d0 <= D <= d1 and d1 > d0:
            w = (math.log(D) - math.log(d0)) / (math.log(d1) - math.log(d0))
            return math.exp(math.log(a0) + w * (math.log(a1) - math.log(a0)))
    return None


def matched_drift():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = sweep_points()
    if not any(p["name"] == "RNa100_s0" for p in pts):
        return
    for p in pts:
        print("sweep", p["fam"], p["name"], p["lam"], round(p["D"], 4), {k: round(p[k], 3) for k in ("four", "low", "unseen", "libs", "all")}, p["regress"])
    fr = [p for p in pts if p["fam"] == "FRD"]
    rn = [p for p in pts if p["fam"] == "RN"]
    keys = [("four", "llama.cpp 4 bits"), ("low", "llama.cpp 3 bits and below"), ("unseen", "llama.cpp unseen"),
            ("libs", "libraries"), ("all", "all 30")]
    mac = {}
    for tag, D in (("frd", sum(p["D"] for p in fr if p["lam"] == 50) / 3), ("rn", sum(p["D"] for p in rn if p["lam"] == 50) / 2)):
        for k, _ in keys:
            a, b = _interp_log(fr, D, k), _interp_log(rn, D, k)
            print(f"at drift {D:.4f} ({tag} lambda=50): {k} FRD {a} RN {b}")
            if a and b:
                mac[f"md{tag}{k}"] = f"{a / b:.2f}"
                mac[f"md{tag}{k}frd"] = f"{a:.2f}"
                mac[f"md{tag}{k}rn"] = f"{b:.2f}"
        mac[f"md{tag}drift"] = f"{D:.4f}"
    (T / "matched_drift_macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    lines = []
    for p in sorted(pts, key=lambda p: (p["fam"], -p["lam"] if p["lam"] else -1e9, p["name"])):
        lab = (r"\method{}" if p["fam"] == "FRD" else "moment-matched noise")
        lam = "none" if p["lam"] == 0 else str(p["lam"])
        seed = p["name"].rsplit("_s", 1)[1]
        lines.append(" & ".join([lab, lam, seed, f"{p['D']:.4f}", f"{p['Dweb']:.4f}"] + [f"{p[k]:.2f}$\\times$" for k, _ in keys]
                                + [str(p["regress"])]) + r" \\")
    write("matched_drift", r"""\begin{table}[t]
\centering
\caption{\method{} and the moment-matched noise control at Qwen3-1.7B across anchor strengths ($\lambda$; ``none''
is unanchored), everything else as in Table~\ref{tab:matched}. Drift is measured on WikiText-2, the text of the
llama.cpp scores, and on the held-out web text of the library scores; the web-text drift comes from the library
harness's published path, whose self-KL for the original is 0.0021 nats (Appendix~\ref{app:numerics}). The next
three columns are geometric-mean advantages over the original across llama.cpp exporters only (4 bits, 3 bits and
below, and the 19 unseen llama.cpp types), all scored on WikiText-2; then the eight data-free library settings, scored
on web text; and, as a summary that pools both texts, the whole 30-exporter roster and its regressions.}
\label{tab:matched-drift}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccccccc}
\toprule
 & & & \multicolumn{2}{c}{Drift} & \multicolumn{3}{c}{llama.cpp, WikiText-2} & & & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-8}
Training & $\lambda$ & Seed & wiki & web & 4 bits & $\le$3 bits & Unseen & Libraries & All 30 & Regressions \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7))
    panels = [("four", "D", "llama.cpp, 4 bits"), ("low", "D", "llama.cpp, 3 bits and below"),
              ("unseen", "D", "llama.cpp, unseen types"), ("libs", "Dweb", "data-free libraries")]
    for ax, (k, dk, lab) in zip(axes, panels):
        for fam, c, m in (("FRD", "#2f6f9f", "o"), ("RN", "#c2733e", "s")):
            ps = sorted(((p[dk], p[k], p["lam"]) for p in pts if p["fam"] == fam and p[dk] == p[dk]))
            ax.plot([q[0] for q in ps], [q[1] for q in ps], marker=m, color=c, lw=0.9, ms=3.5,
                    label="FRD" if fam == "FRD" else "moment-matched noise")
            for x, y, lam in ps:
                ax.annotate("none" if lam == 0 else str(lam), (x, y), fontsize=5.5, color=c, xytext=(2, 2),
                            textcoords="offset points")
        ax.set_title(lab, fontsize=8.5)
        ax.set_xlabel("drift, " + ("web text" if dk == "Dweb" else "WikiText-2") + " (nats)", fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel(r"advantage over the original ($\times$)", fontsize=8)
    axes[3].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG / "matched_drift.pdf")
    print("wrote figure matched_drift")


if __name__ == "__main__":
    matched_drift()

# ------------------------------------------------------------------ retrained checkpoints against the first runs
def retrain_table():
    """The FRD checkpoints evaluated after native export are retrained with the recorded commands; compare each with
    the first run on the formats both were scored on: drift and advantage over the original (each against the
    original scored on the same machine), and whether the weights are bit-identical."""
    cases = [("Gemma 3 1B", "llama/rg1.json", "llama/rg1_rt.json", "orig1b", "RA", "RArt", "g1r_RA", "g1r_RA_rt"),
             ("Gemma 4 E2B", "llama/rg4e2.json", "llama/rg4e2_rt.json", "orig_e2b", "RA", "RArt", "g4e2_RA",
              "g4e2_RA_rt")]
    fm = ["BF16", "Q8_0", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K", "Q4_K_M-imat", "IQ4_XS-imat", "IQ3_XXS-imat"]
    lines = []
    for lab, f0, f1, o, a, b, t0, t1 in cases:
        d0, d1 = load(f0), load(f1)
        if not d1.get(f"{b}/Q4_0"):
            continue
        h0 = load(f"{t0}_train.json").get("ckpt_sha256", {})
        h1 = load(f"{t1}_train.json").get("ckpt_sha256", {})
        same = "identical" if h0 and h0 == h1 else "different"
        cells = []
        for f in fm:
            e0a, ea, e0b, eb = kld(d0, o, f), kld(d0, a, f), kld(d1, o, f), kld(d1, b, f)
            if f == "BF16":
                cells.append(f"{ea:.3f} / {eb:.3f}")
            elif all(v == v and v > 0 for v in (e0a, ea, e0b, eb)):
                cells.append(f"{e0a / ea:.2f} / {e0b / eb:.2f}")
            else:
                cells.append("--")
        lines.append(" & ".join([lab, same] + cells) + r" \\")
        print("retrain", lab, same, cells)
    if not lines:
        return
    write("retrain", r"""\begin{table}[t]
\centering
\caption{The anchored \method{} checkpoints retrained for the native-export IFEval runs, against the first runs:
drift (KL of the BF16 export to the original) and advantage over the original's own export in each format, first run
/ retrain, each measured against the original scored on the same machine, and whether the weights are bit-identical.}
\label{tab:retrain}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llccccccccc}
\toprule
Model & Weights & Drift & Q8\_0 & Q4\_K\_M & Q4\_0 & Q3\_K\_M & Q2\_K & Q4\_K\_M im. & IQ4\_XS im. & IQ3\_XXS im. \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    retrain_table()

# ------------------------------------------------------------------ bitsandbytes double quantization on Pre-SINQ at 8B
def dq_table():
    o, s = load("dq_diag/r8/stock8b.json"), load("dq_diag/r8/presinq8.json")
    if not (o and s):
        return
    rows = [("transformers, plain scales", lambda d, q: d[f"library {q}"]["kl"]),
            ("transformers, double quantization", lambda d, q: d[f"library {q} double-quant"]["kl"]),
            ("library's double-quantized weights, dequantized directly", lambda d, q: d[q]["direct double-quant"]["kl"]),
            (r"double quantization, one tensor with plain scales$^\ast$", lambda d, q: d[q]["double-quant, 1 worst tensors with plain scales"]["kl"]),
            ("scales compressed without the offset", lambda d, q: d[q]["offset none"]["kl"]),
            ("scales compressed with one offset per 256 scales", lambda d, q: d[q]["offset per block"]["kl"])]
    lines = []
    for lab, f in rows:
        lines.append(" & ".join([lab] + [f"{f(d, q):.4f}" for d in (o, s) for q in ("nf4", "fp4")]) + r" \\")
    w = s["nf4"]["worst"][0]
    T = s["nf4"]["tensors"][w]
    print("dq worst tensor", w, {k: T[k] for k in ("absmax_min", "absmax_median", "absmax_max", "offset", "frac_rel_err_gt_50pct", "frac_nonpositive")})
    write("dq", r"""\begin{table}[t]
\centering
\caption{bitsandbytes 4-bit quantization of the original Qwen3-8B and of the regenerated Pre-SINQ checkpoint, KL to
the original on the library harness's 24 held-out windows. The 4-bit codes are identical with and without double
quantization; only the stored block scales differ. $^\ast$The tensor whose double-quantized scales are furthest off,
the up projection of layer 2 for Pre-SINQ.}
\label{tab:dq}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Original} & \multicolumn{2}{c}{Pre-SINQ} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Weights & NF4 & FP4 & NF4 & FP4 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    dq_table()


# ------------------------------------------------------------------ resampling unit of the paired bootstrap
def uncertainty_table():
    """The intervals the strongest claims rest on, recomputed with the evaluation windows resampled independently
    (as in the main tables), in circular blocks of contiguous windows, and as whole WikiText-2 articles."""
    import revision as V
    if not load("wiki_windows_qwen3.json"):
        return
    below8 = [k for k, t, n in V.LLAMA if k != "Q8_0"]
    four = [k for k, t, n in V.LLAMA if t == "four"]
    low = [k for k, t, n in V.LLAMA if t == "low"]
    uns = [k for k, t, n in V.LLAMA if n == "unseen"]
    r8 = V.Set(["llama/r8.json"], [], "real/r8", "stock8b")
    fresh = V.Set(["llama/r8_fresh.json"], [], "real/r8", "stock8b")
    c2k = V.Set(["llama/r8_ctx2048b.json"], [], "real/r8", "stock8b")
    r4 = V.Set(["llama/r4.json"], [], "real/r4", "stock4b")
    sw = sweep_set()
    k2k = sorted(k.split("/")[1] for k in c2k.l if k.startswith("RA200/") and not k.endswith("BF16"))
    a100, a25 = V.wiki_articles(100), V.wiki_articles(25, 2048)
    rows = [  # label, set, model, reference, keys, which statistic, block length, article groups
        ("8B $\\lambda{=}200$, WikiText-2: 21 formats, geometric mean", r8, "RA200", None, below8, "geo", 10, a100),
        ("\\quad importance-matrix Q4\\_K\\_M", r8, "RA200", None, below8, "Q4_K_M-imat", 10, a100),
        ("\\quad importance-matrix IQ4\\_XS", r8, "RA200", None, below8, "IQ4_XS-imat", 10, a100),
        ("\\quad smallest lower bound of the 21", r8, "RA200", None, below8, "min", 10, a100),
        ("8B, fresh FineWeb-Edu: 21 formats, geometric mean", fresh, "RA200", None, below8, "geo", 10, None),
        ("\\quad importance-matrix Q4\\_K\\_M", fresh, "RA200", None, below8, "Q4_K_M-imat", 10, None),
        ("\\quad smallest lower bound of the 21", fresh, "RA200", None, below8, "min", 10, None),
        ("8B, 2048-token windows: 8 formats, geometric mean", c2k, "RA200", None, k2k, "geo", 5, a25),
        ("\\quad importance-matrix Q4\\_K\\_M", c2k, "RA200", None, k2k, "Q4_K_M-imat", 5, a25),
        ("4B $\\lambda{=}200$: importance-matrix IQ4\\_XS", r4, "RA200", None, below8, "IQ4_XS-imat", 10, a100),
        ("\\quad importance-matrix Q4\\_K\\_M", r4, "RA200", None, below8, "Q4_K_M-imat", 10, a100),
        ("1.7B, \\method{} against noise at matched drift: llama.cpp 4 bits", sw, "FRDa_s0", "RNa200_s0", four, "geo", 10, a100),
        ("\\quad llama.cpp 3 bits and below", sw, "FRDa_s0", "RNa200_s0", low, "geo", 10, a100),
        ("\\quad llama.cpp unseen types", sw, "FRDa_s0", "RNa200_s0", uns, "geo", 10, a100),
    ]
    mac, lines = {}, []
    for lab, st, name, ref, keys, stat, L, arts in rows:
        cells = []
        point = None
        for sch in (("window",), ("block", L), ("cluster", arts) if arts else None):
            if sch is None:
                cells.append("--")
                continue
            r = V.bootstrap_scheme(st, name, [(k, "llama") for k in keys], {"llama": sch}, ref=ref)
            if stat == "geo":
                point, (lo, hi) = r["geo"]["adv"], r["geo"]["ci"]
                cells.append(f"[{lo:.3f}, {hi:.3f}]")
            elif stat == "min":
                lo, k = r["min_lower"]
                cells.append(f"{lo:.3f} ({tex_fmt(k.split('|')[0]).replace(' (imatrix)', ' im.')})")
            else:
                v = r[f"{stat}|llama"]
                point, (lo, hi) = v["adv"], v["ci"]
                cells.append(f"[{lo:.3f}, {hi:.3f}]")
        lines.append(" & ".join([lab, "--" if stat == "min" else f"{point:.3f}$\\times$"] + cells) + r" \\")
    write("uncertainty", r"""\begin{table}[t]
\centering
\caption{The paired-bootstrap 95\% intervals behind the strongest claims, with three resampling units: evaluation
windows drawn independently (as in the main tables), circular blocks of contiguous windows (10 windows of 512 tokens,
or 5 of 2048), and whole WikiText-2 articles. The 100 WikiText-2 windows of 512 tokens come from 9 articles, the 25
windows of 2048 tokens from 8; the fresh FineWeb-Edu windows span many short documents and are resampled in blocks
only. The pairing between checkpoints and exporters is kept in every scheme. For the claim that every format improves,
the smallest lower bound over the formats is shown. All intervals are conditional on one trained checkpoint and one
execution configuration.}
\label{tab:uncertainty}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
Claim & Estimate & Windows & Blocks & Articles \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    uncertainty_table()


# ------------------------------------------------------------------ numerical controls of the evaluation paths
def numerics_table():
    """Self-KL of the original under each execution configuration, and the drift of retrained 1.7B checkpoints under
    the published library-harness path and under consistent bf16 and fp32 paths, next to their llama.cpp drift."""
    c = load("numerics/r5_controls17.json").get("controls")
    if not c:
        return
    def g(d, ctx, cfg, ref):
        return d.get(ctx, {}).get(cfg, {}).get(ref, {}).get("kl", NAN)
    def f(x):
        return "--" if x != x else ("0" if abs(x) < 5e-8 else f"{x:.5f}")
    rows = [("bf16 weights, bf16 autocast (the reference path)", "bf16 weights, bf16 autocast"),
            ("\\quad saved in bf16 and reloaded", "bf16 weights saved and reloaded, bf16 autocast"),
            ("\\quad batch of 1 instead of 4", "bf16 weights, bf16 autocast, batch 1"),
            ("fp32 weights, bf16 autocast (published drift, HQQ and MLX path)", "fp32 weights, bf16 autocast"),
            ("fp32 weights, fp32 arithmetic", "fp32 weights, fp32")]
    lines = [r"\multicolumn{6}{l}{\emph{Original Qwen3-1.7B scored against itself}} \\"]
    for lab, cfg in rows:
        lines.append(" & ".join([lab, f(g(c, "web", cfg, "Rpub")), f(g(c, "web", cfg, "R")), f(g(c, "web", cfg, "F")),
                                 f(g(c, "wiki", cfg, "R")), f(g(c, "wiki", cfg, "F"))]) + r" \\")
    dr = {}
    for fn in ("numerics/r5_frdu17.json", "numerics/r5_anchored17.json"):
        dr.update(load(fn).get("drift", {}))
    lab = {"FRDu_r5": r"\method{}, no anchor", "FRDa_r5": r"\method{}, $\lambda=50$", "RNa100_r5": r"noise, $\lambda=100$"}
    if dr:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{6}{l}{\emph{Drift of retrained checkpoints}} \\")
        for n in ("FRDu_r5", "FRDa_r5", "RNa100_r5"):
            if n not in dr:
                continue
            d = dr[n]
            for plab, cfg in (("published path", "fp32 weights, bf16 autocast"), ("bf16 release", "bf16 weights, bf16 autocast"),
                              ("fp32", "fp32 weights, fp32")):
                lines.append(" & ".join([f"{lab[n]}, {plab}", f(g(d, "web", cfg, "Rpub")), f(g(d, "web", cfg, "R")),
                                         f(g(d, "web", cfg, "F")), f(g(d, "wiki", cfg, "R")), f(g(d, "wiki", cfg, "F"))]) + r" \\")
    write("numerics", r"""\begin{table}[t]
\centering
\caption{Numerical controls (KL in nats). Each row is one execution configuration, scored against three references on
the 24 held-out FineWeb-Edu windows of the library harness and against two on WikiText-2 windows and positions that
match llama-perplexity's: the library harness's published reference (bf16 weights under bf16 autocast, log-probabilities
stored in bf16), the same reference with log-probabilities kept in fp32, and a forward pass in fp32 throughout. The
lower block gives the drift of retrained 1.7B checkpoints, which are stored in fp32, under the published path, with the
weights rounded to bf16 as a bf16 release stores them, and in fp32.}
\label{tab:numerics}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccc}
\toprule
 & \multicolumn{3}{c}{Web text, reference} & \multicolumn{2}{c}{WikiText-2, reference} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Configuration & published & bf16 & fp32 & bf16 & fp32 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    numerics_table()


# ------------------------------------------------------------------ interpolation in bf16 and in fp32
R5_INTERP = [("FRDu_r5_a025", 0.25), ("FRDu_r5_a050", 0.5), ("FRDu_r5_a075", 0.75), ("FRDu_r5_a090", 0.9),
             ("FRDu_r5", 1.0)]


def r5_llama(precision: str):
    """llama.cpp results of the retrained 1.7B checkpoints, converted to bf16 or to f32 before quantization; the
    original's scores always come from its bf16 export (the reference) on the same build."""
    import revision as V
    files = ["llama/r5_bf16.json"] + (["llama/r5_f32.json"] if precision == "f32" else [])
    st = V.Set(files, [], "real/none", "stock17")
    if precision == "f32":  # the f32 file holds the prepared checkpoints; the original comes from the bf16 file
        st.l.update({k: v for k, v in load("llama/r5_f32.json").items()})
    return st


def r5_llama_row(st, name):
    import revision as V
    sm = V.summary(st, name, select=lambda k, s, t, nv: s == "llama")
    if not sm.get("all"):
        return None
    return dict(D=st.D(name, "llama"), four=sm["four"]["adv"], low=sm["low"]["adv"], unseen=sm["unseen"]["adv"],
                all=sm["all"]["adv"], regress=sm["all"]["regress"])


def interp_precision():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = load("numerics/q17r_FRDu_r5i.json").get("interp")
    if not d:
        return
    mac = {}
    bins = d["spacing_bins"]
    mac["ipsub"] = f"{100 * bins[0]['frac_weights']:.0f}"            # |Delta| < half a bf16 step
    mac["ipone"] = f"{100 * bins[1]['frac_weights']:.0f}"            # about one step
    mac["ipsubsq"] = f"{100 * bins[0]['frac_sq_displacement']:.0f}"
    mac["iponesq"] = f"{100 * bins[1]['frac_sq_displacement']:.0f}"
    mv = d["frac_weights_moved_in_bf16"]
    for a in ("0.25", "0.5", "1.0"):
        mac["ipmoved" + {"0.25": "a", "0.5": "b", "1.0": "c"}[a]] = f"{100 * mv[a]:.0f}"
    curve = d["curve"]
    al = sorted(float(a) for a in curve)
    def dr(a, mode, ctx="web"):
        return curve[str(a) if str(a) in curve else repr(a)][ctx][mode]["kl"]
    for a in al:
        for mode, tag in (("fp32", "f"), ("bf16 release", "b"), ("published path", "p")):
            mac[f"ip{tag}{int(round(a * 1000)):04d}"] = f"{dr(a, mode):.4f}"
    # rows of llama.cpp results
    rows = []
    for prec in ("bf16", "f32"):
        st = r5_llama(prec)
        for name, a in R5_INTERP + [("FRDa_r5", None)]:
            r = r5_llama_row(st, name)
            if r:
                rows.append((prec, name, a, r))
                key = f"ip{prec}{name.replace('_', '').replace('FRDur5', 'u').replace('FRDar5', 'anch')}"
                mac[key + "D"] = f"{r['D']:.4f}"
                for k in ("four", "low", "unseen"):
                    mac[key + k] = f"{r[k]:.2f}"
    lines = []
    for prec, name, a, r in rows:
        lab = (r"\method{}, $\lambda=50$" if a is None else (r"\method{}, no anchor" if a == 1.0 else f"$\\alpha={a:g}$"))
        lines.append(" & ".join([prec.upper() if prec == "f32" else "BF16", lab, f"{r['D']:.4f}", f"{r['four']:.2f}$\\times$",
                                 f"{r['low']:.2f}$\\times$", f"{r['unseen']:.2f}$\\times$", str(r["regress"])]) + r" \\")
    if lines:
        write("interp_precision", r"""\begin{table}[t]
\centering
\caption{Post-training interpolation of a retrained unanchored 1.7B checkpoint, $\theta_\alpha = \theta_0 +
\alpha(\theta - \theta_0)$, through llama.cpp with the interpolated weights converted to BF16 before quantization (as
in Table~\ref{tab:matched}) or kept in F32, next to a retrained anchored checkpoint treated the same way. Drift is the
KL of the unquantized export to the original on 100 WikiText-2 windows; the advantages are geometric means over
llama.cpp exporters only (4 bits, 3 bits and below, and the 19 unseen types), and regressions count the 22 llama.cpp
exporters. The original is always scored from its own BF16 export.}
\label{tab:interp-precision}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccccc}
\toprule
Source & Checkpoint & Drift & 4 bits & $\le$3 bits & Unseen & Regressions \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0))
    ax = axes[0]
    for mode, c, m, lab in (("fp32", "#2f6f9f", "o", "fp32 weights and arithmetic"),
                            ("bf16 release", "#c2733e", "s", "weights rounded to bf16"),
                            ("published path", "#7a7a7a", "^", "published path (bf16 matmuls)")):
        ax.plot(al, [dr(a, mode) for a in al], marker=m, color=c, lw=0.9, ms=3.5, label=lab)
    a0 = al[0]
    d0 = dr(a0, "fp32")
    xs = [a for a in al if a <= 0.25]
    ax.plot(xs, [d0 * (a / a0) ** 2 for a in xs], ls="--", color="#2f6f9f", lw=0.7, alpha=0.6,
            label=rf"quadratic from $\alpha={a0:g}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"interpolation weight $\alpha$", fontsize=8)
    ax.set_ylabel("drift on web text (nats)", fontsize=8)
    ax.set_title("(a) drift along the line", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.3)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.tick_params(labelsize=7)
    ax = axes[1]
    for prec, c, m in (("bf16", "#c2733e", "s"), ("f32", "#2f6f9f", "o")):
        pts = [(r["D"], r["unseen"], a) for p, n, a, r in rows if p == prec and a is not None]
        pts.sort()
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=m, color=c, lw=0.9, ms=3.5,
                    label=f"interpolation, {prec.upper()} export")
            for x, y, a in pts:
                ax.annotate(f"{a:g}", (x, y), fontsize=5.5, color=c, xytext=(2, 2), textcoords="offset points")
        an = [(r["D"], r["unseen"]) for p, n, a, r in rows if p == prec and a is None]
        if an:
            ax.scatter([an[0][0]], [an[0][1]], marker="*", s=60, color=c, zorder=3,
                       label=f"anchored, {prec.upper()} export")
    ax.set_xlabel("drift, WikiText-2 (nats)", fontsize=8)
    ax.set_ylabel(r"advantage, unseen llama.cpp types ($\times$)", fontsize=8)
    ax.set_title("(b) fidelity against drift", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.3)
    ax.grid(alpha=0.25, lw=0.5)
    ax.tick_params(labelsize=7)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG / "interp_precision.pdf")
    print("wrote interp_precision", mac)


if __name__ == "__main__":
    interp_precision()


# ------------------------------------------------------------------ exporter family against evaluation text
def crossed_table():
    """Normalized residuals of the retrained unanchored 1.7B checkpoint by exporter family on both evaluation texts:
    llama.cpp on WikiText-2 and on held-out FineWeb-Edu (its own engine), the libraries on both texts through one
    consistent bf16 PyTorch path. Each residual uses the drift measured on the same text and path."""
    from statistics import median
    lw, lf = load("llama/r5_bf16.json"), load("llama/r5_web.json")
    lib = load("numerics/r5_frdu17.json").get("libs", {})
    if not (lw.get("FRDu_r5/Q4_K_M") and lf.get("FRDu_r5/Q4_K_M") and lib.get("FRDu_r5")):
        return
    out = {}
    for ctx, ld in (("wiki", lw), ("web", lf)):
        Dl = ld["FRDu_r5/BF16"]["kld"]
        for fam, rws in (("llama.cpp plain", PLAIN_ROWS), ("llama.cpp imatrix", IMAT_ROWS)):
            rs = [(ld[f"FRDu_r5/{r}"]["kld"] - Dl) / ld[f"stock17/{r}"]["kld"] for r in rws]
            ad = [ld[f"stock17/{r}"]["kld"] / ld[f"FRDu_r5/{r}"]["kld"] for r in rws]
            out[(fam, ctx)] = (rs, ad, Dl)
        Db = lib["FRDu_r5"][ctx]["unquantized"]["kl"]
        rws = [r for r, _ in REAL_ROWS]
        rs = [(lib["FRDu_r5"][ctx][r]["kl"] - Db) / lib["original"][ctx][r]["kl"] for r in rws]
        ad = [lib["original"][ctx][r]["kl"] / lib["FRDu_r5"][ctx][r]["kl"] for r in rws]
        out[("data-free libraries", ctx)] = (rs, ad, Db)
    import revision as V
    mac = {}
    lines = []
    for fam in ("data-free libraries", "llama.cpp plain", "llama.cpp imatrix"):
        cells = [fam]
        for ctx in ("wiki", "web"):
            rs, ad, D = out[(fam, ctx)]
            cells += [f"{D:.4f}", f"{median(rs):.2f} ({min(rs):.2f}--{max(rs):.2f})", f"{V.geo(ad):.2f}$\\times$"]
            mac[f"cr{fam.split()[0][:4].replace('.', '')}{fam.split()[-1][:4]}{ctx}"] = f"{median(rs):.2f}"
        lines.append(" & ".join(cells) + r" \\")
    write("crossed", r"""\begin{table}[t]
\centering
\caption{Exporter family and evaluation text crossed, for a retrained unanchored Qwen3-1.7B checkpoint. Each family is
scored on WikiText-2 (100 windows of 512 tokens, second halves scored, as llama-perplexity scores them) and on the
held-out FineWeb-Edu region: llama.cpp in its own engine, on 100 windows of that region scored the same way, and the
libraries through one PyTorch path with every model in bf16, on the 24 windows of the library harness with every
position scored. For each, the drift on that text and path, the median (range) normalized residual $\rho_f$ over the
family's six exporters of Table~\ref{tab:share}, and the geometric-mean advantage over those six.}
\label{tab:crossed}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{WikiText-2} & \multicolumn{3}{c}{FineWeb-Edu} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Family & Drift & $\rho_f$ & Advantage & Drift & $\rho_f$ & Advantage \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    print("crossed", {k: (round(median(v[0]), 3), round(v[2], 4)) for k, v in out.items()})


if __name__ == "__main__":
    crossed_table()
