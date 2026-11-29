"""Analyses added in the revision: the exact decomposition E = D + S + C, fixed exporter tiers labelled by their
relation to training, paired bootstrap intervals over evaluation contexts, and size/quality trade-offs.

Every function reads results/ directly and returns plain numbers; build.py turns them into tables and figures.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
NAN = float("nan")

# ------------------------------------------------------------------ the exporter roster
# tier: high (8 and 5 bits), four (4 bits), low (3 bits and below).
# relation to FRD training: seen = the same family, width and group size appear in training; near = the same family
# with a different width, parameter fitting or metadata; unseen = a function or structure training never used.
LLAMA = [
    ("Q8_0", "high", "near"), ("Q5_K_M", "high", "unseen"),
    ("Q4_K_M", "four", "unseen"), ("Q4_K_S", "four", "unseen"), ("Q4_1", "four", "near"), ("Q4_0", "four", "seen"),
    ("IQ4_NL", "four", "unseen"), ("IQ4_XS", "four", "unseen"),
    ("Q3_K_L", "low", "unseen"), ("Q3_K_M", "low", "unseen"), ("Q3_K_S", "low", "unseen"), ("Q2_K", "low", "unseen"),
    ("Q4_K_M-imat", "four", "unseen"), ("Q4_K_S-imat", "four", "unseen"), ("IQ4_XS-imat", "four", "unseen"),
    ("Q3_K_M-imat", "low", "unseen"), ("Q3_K_S-imat", "low", "unseen"), ("IQ3_M-imat", "low", "unseen"),
    ("IQ3_XS-imat", "low", "unseen"), ("IQ3_XXS-imat", "low", "unseen"), ("Q2_K-imat", "low", "unseen"),
    ("IQ2_M-imat", "low", "unseen"),
]
REAL = [
    ("bitsandbytes nf4", "four", "seen"), ("bitsandbytes nf4 double-quant", "four", "near"),
    ("bitsandbytes fp4", "four", "unseen"), ("bitsandbytes fp4 double-quant", "four", "unseen"),
    ("hqq 4-bit g64", "four", "near"), ("hqq 3-bit g64", "low", "near"),
    ("mlx affine 4-bit g64", "four", "seen"), ("mlx affine 3-bit g64", "low", "seen"),
]
ROSTER = [(k, "llama", t, n) for k, t, n in LLAMA] + [(k, "real", t, n) for k, t, n in REAL]


def load(rel: str) -> dict:
    p = R / rel
    return json.loads(p.read_text()) if p.exists() else {}


class Set:
    """One model's results: llama.cpp files (KL to the original and self error) and a real-library folder."""

    def __init__(self, llama: list[str], self_llama: list[str], real: str, ref: str, rref: str | None = None):
        self.l = {}
        for f in llama:
            self.l.update(load(f))
        self.s = {}
        for f in self_llama:
            self.s.update(load(f))
        self.real, self.ref, self.rref = real, ref, rref or ref

    def rec(self, name: str, key: str, src: str) -> dict:
        if src == "llama":
            return self.l.get(f"{name}/{key}", {})
        return load(f"{self.real}/{name}.json").get(key, {})

    def E(self, name, key, src):
        r = self.rec(self.rref if (src == "real" and name == self.ref) else name, key, src)
        return r.get("kld", r.get("kl", NAN))

    def D(self, name, src):
        """Drift on the same contexts as the exporter: llama.cpp BF16 export, or the unquantized model in Python."""
        if src == "llama":
            return self.l.get(f"{name}/BF16", {}).get("kld", NAN)
        return load(f"{self.real}/{name}.json").get("fp", {}).get("kl", NAN)

    def S(self, name, key, src):
        if src == "llama":
            return self.s.get(f"{name}/{key}", {}).get("kld", NAN)
        return self.rec(name, key, "real").get("kl_self", NAN)

    def EAR(self, name, key, src):
        """Full-vocabulary expected acceptance rate against the original (1 for the original in bf16)."""
        r = self.rec(self.rref if (src == "real" and name == self.ref) else name, key, src)
        return r.get("ear", NAN)

    def ear_chunks(self, name, key, src):
        r = self.rec(self.rref if (src == "real" and name == self.ref) else name, key, src)
        return r.get("ear_chunks") or r.get("ear_seq")

    def chunks(self, name, key, src):
        r = self.rec(self.rref if (src == "real" and name == self.ref) else name, key, src)
        return r.get("kld_chunks") or r.get("kl_seq")


def ok(x: float) -> bool:
    return x == x


def geo(vals):
    v = [x for x in vals if ok(x) and x > 0]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else NAN


# ------------------------------------------------------------------ decomposition
def dsc(st: Set, name: str, roster=ROSTER) -> list[dict]:
    """E = D + S + C for every exporter in the roster with all three terms measured on the same contexts."""
    out = []
    for key, src, tier, nov in roster:
        E, D, S = st.E(name, key, src), st.D(name, src), st.S(name, key, src)
        if ok(E) and ok(D) and ok(S):
            out.append({"key": key, "src": src, "tier": tier, "novelty": nov, "E": E, "D": D, "S": S,
                        "C": E - D - S, "E0": st.E(st.ref, key, src)})
    return out


# ------------------------------------------------------------------ tiers, regressions and paired bootstrap
def summary(st: Set, name: str, roster=ROSTER, select=None) -> dict:
    """Per tier and per relation to training: geometric-mean advantage, number of exporters that regress,
    and the largest excess KL over the original."""
    rows = []
    for key, src, tier, nov in roster:
        e0, e = st.E(st.ref, key, src), st.E(name, key, src)
        if ok(e0) and ok(e) and e > 0 and (select is None or select(key, src, tier, nov)):
            rows.append((key, src, tier, nov, e0, e))
    res = {}
    groups = {"all": rows}
    for t in ("high", "four", "low"):
        groups[t] = [r for r in rows if r[2] == t]
    for n in ("seen", "near", "unseen"):
        groups[n] = [r for r in rows if r[3] == n]
    for g, rs in groups.items():
        if rs:
            res[g] = {"n": len(rs), "adv": geo([r[4] / r[5] for r in rs]),
                      "regress": sum(r[5] > r[4] for r in rs), "max_excess": max(r[5] - r[4] for r in rs)}
    return res


def bootstrap(st: Set, name: str, keys: list[tuple[str, str]], b: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over evaluation contexts (llama.cpp chunks or Python sequences): the same resampled
    contexts for the original and the prepared model and across every exporter of one source. Returns the
    point estimate and 95% interval of each exporter's advantage and of their geometric mean."""
    rng = random.Random(seed)
    per = {}
    for key, src in keys:
        a, p = st.chunks(st.ref, key, src), st.chunks(name, key, src)
        if a and p and len(a) == len(p):
            per[(key, src)] = (a, p)
    if not per:
        return {}
    n = {src: len(next(v for (k, s), v in per.items() if s == src)[0]) for _, src in per}
    draws = {k: [] for k in per}
    gm = []
    for _ in range(b):
        idx = {src: [rng.randrange(m) for _ in range(m)] for src, m in n.items()}
        advs = []
        for (key, src), (a, p) in per.items():
            ii = idx[src]
            v = sum(a[i] for i in ii) / max(1e-12, sum(p[i] for i in ii))
            draws[(key, src)].append(v)
            advs.append(v)
        gm.append(geo(advs))

    def ci(xs):
        xs = sorted(xs)
        return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]

    out = {f"{k}|{s}": {"adv": sum(a) / sum(p), "ci": ci(draws[(k, s)])} for (k, s), (a, p) in per.items()}
    out["geo"] = {"adv": geo([sum(a) / sum(p) for a, p in per.values()]), "ci": ci(gm)}
    return out


def wiki_articles(n: int, ctx: int = 512) -> list[list[int]]:
    """The first n llama-perplexity windows of WikiText-2 (Qwen3 tokenizer) grouped by the article they score
    (scripts/wiki_docs.py)."""
    arts = load("wiki_windows_qwen3.json")["windows"][str(ctx)][:n]
    groups: dict[int, list[int]] = {}
    for i, a in enumerate(arts):
        groups.setdefault(a, []).append(i)
    return list(groups.values())


def resample(n: int, rng: random.Random, scheme) -> list[int]:
    """Indices of one bootstrap draw over n evaluation windows. ("window",): windows independently, as in the
    paper's main intervals. ("block", L): circular blocks of L contiguous windows, which keeps the dependence between
    neighbouring windows of one document. ("cluster", groups): whole documents, each a list of window indices."""
    if scheme[0] == "window":
        return [rng.randrange(n) for _ in range(n)]
    if scheme[0] == "block":
        out: list[int] = []
        while len(out) < n:
            s = rng.randrange(n)
            out += [(s + j) % n for j in range(scheme[1])]
        return out[:n]
    if scheme[0] == "cluster":
        groups = scheme[1]
        out = []
        for _ in range(len(groups)):
            out += groups[rng.randrange(len(groups))]
        return out
    raise ValueError(scheme)


def bootstrap_scheme(st: Set, name: str, keys: list[tuple[str, str]], schemes: dict, b: int = 2000, seed: int = 0,
                     ref: str | None = None) -> dict:
    """bootstrap() with a choice of resampling unit per source (schemes: {"llama": scheme, "real": scheme}), and
    optionally another prepared model as the reference. Pairing is kept: one draw of windows serves both models and
    every exporter of a source. Also returns, for the claim that every listed exporter improves, the smallest lower
    bound over the exporters."""
    ref = ref or st.ref
    rng = random.Random(seed)
    per = {}
    for key, src in keys:
        a, p = st.chunks(ref, key, src), st.chunks(name, key, src)
        if a and p and len(a) == len(p):
            per[(key, src)] = (a, p)
    if not per:
        return {}
    n = {src: len(next(v for (k, s), v in per.items() if s == src)[0]) for _, src in per}
    draws = {k: [] for k in per}
    gm = []
    for _ in range(b):
        idx = {src: resample(m, rng, schemes.get(src, ("window",))) for src, m in n.items()}
        advs = []
        for (key, src), (a, p) in per.items():
            ii = idx[src]
            v = sum(a[i] for i in ii) / max(1e-12, sum(p[i] for i in ii))
            draws[(key, src)].append(v)
            advs.append(v)
        gm.append(geo(advs))

    def ci(xs):
        xs = sorted(xs)
        return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]

    out = {f"{k}|{s}": {"adv": sum(a) / sum(p), "ci": ci(draws[(k, s)])} for (k, s), (a, p) in per.items()}
    out["geo"] = {"adv": geo([sum(a) / sum(p) for a, p in per.values()]), "ci": ci(gm)}
    lows = [(v["ci"][0], k) for k, v in out.items() if k != "geo"]
    out["min_lower"] = min(lows)
    return out


def bootstrap_ear(st: Set, name: str, keys: list[tuple[str, str]], b: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap of the EAR difference (prepared minus original) per exporter and averaged over exporters,
    resampling the same contexts for both models and every exporter of one source."""
    rng = random.Random(seed)
    per = {}
    for key, src in keys:
        a, p = st.ear_chunks(st.ref, key, src), st.ear_chunks(name, key, src)
        if a and p and len(a) == len(p):
            per[(key, src)] = (a, p)
    if not per:
        return {}
    n = {src: len(next(v for (k, s), v in per.items() if s == src)[0]) for _, src in per}
    draws = {k: [] for k in per}
    avg = []
    for _ in range(b):
        idx = {src: [rng.randrange(m) for _ in range(m)] for src, m in n.items()}
        ds = []
        for (key, src), (a, p) in per.items():
            ii = idx[src]
            d = sum(p[i] - a[i] for i in ii) / len(ii)
            draws[(key, src)].append(d)
            ds.append(d)
        avg.append(sum(ds) / len(ds))

    def ci(xs):
        xs = sorted(xs)
        return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]

    out = {f"{k}|{s}": {"diff": (sum(p) - sum(a)) / len(a), "ci": ci(draws[(k, s)])} for (k, s), (a, p) in per.items()}
    out["mean"] = {"diff": sum(v["diff"] for v in out.values()) / len(per), "ci": ci(avg)}
    return out


def bits_per_weight(st: Set, name: str) -> dict:
    """Effective bits per parameter of each llama.cpp export (file size over the parameter count of the bf16 file)."""
    bf = st.l.get(f"{name}/BF16", {}).get("file_bytes") or st.l.get(f"{st.ref}/BF16", {}).get("file_bytes")
    if not bf:
        return {}
    n = bf / 2
    return {k: st.l[f"{name}/{k}"]["file_bytes"] * 8 / n for k, _, _ in LLAMA if f"{name}/{k}" in st.l
            and "file_bytes" in st.l[f"{name}/{k}"]}


# ------------------------------------------------------------------ the anchor test (residual stability)
def residual_test(st_u: Set, u: str, st_a: Set, a: str, roster=ROSTER) -> dict:
    """If anchoring changes only the drift, then E_anchored = E_unanchored - D_unanchored + D_anchored.
    Returns the relative prediction errors and, where self errors exist, the split of the change into
    drift, self error and interaction."""
    errs, parts = [], []
    for key, src, tier, nov in roster:
        Eu, Ea = st_u.E(u, key, src), st_a.E(a, key, src)
        Du, Da = st_u.D(u, src), st_a.D(a, src)
        if not all(map(ok, (Eu, Ea, Du, Da))) or key == "Q8_0":
            continue
        errs.append((Eu - Du + Da - Ea) / Ea)
        Su, Sa = st_u.S(u, key, src), st_a.S(a, key, src)
        if ok(Su) and ok(Sa):
            parts.append({"key": key, "dD": Da - Du, "dS": Sa - Su, "dC": (Ea - Da - Sa) - (Eu - Du - Su), "dE": Ea - Eu})
    if not errs:
        return {}
    ae = sorted(abs(x) for x in errs)
    return {"n": len(errs), "median_abs": ae[len(ae) // 2], "max_abs": ae[-1], "bias": sum(errs) / len(errs),
            "parts": parts}
