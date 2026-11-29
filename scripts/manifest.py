"""Provenance manifest: for every table and figure that paper/build.py produces, the result files it was computed from
(with their SHA-256), the checkpoints named in those files with the weight hashes recorded at the end of training,
the original models with their published hashes where we verified them, and the evaluation settings stored with the
results (llama.cpp commit, text, context, number of windows). The file list is recorded by running each builder with
its reads traced, so it cannot drift from what the builders actually use.

  python scripts/manifest.py            writes results/MANIFEST.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper"))
import build as B  # noqa: E402
import build_zd as Z  # noqa: E402
import revision as V  # noqa: E402

R = ROOT / "results"

# Builders and the labels of what they write. Builders that write several artifacts are listed once.
BUILDERS = [
    ("heatmap_figure", ["fig:overview"]), ("gemma_lockin", ["tab:gemma-lockin"]), ("lockin_figure", ["fig:lockin"]),
    ("dsc_figure", ["fig:dsc"]), ("gemma4_lockin", ["tab:gemma4-lockin"]), ("gemma4_dsc", ["fig:dsc-gemma4"]),
    ("roster_table", ["tab:roster"]), ("matched_table", ["tab:matched"]),
    ("matched_drift", ["tab:matched-drift", "fig:matched-drift"]), ("confirm_table", ["tab:confirm8b"]),
    ("confirm_tasks_table", ["tab:confirm-tasks"]), ("r4_table", ["tab:r4"]), ("presinq_table", ["tab:presinq"]),
    ("dq_table", ["tab:dq"]), ("slq_table_figure", ["tab:slq", "fig:slq"]), ("gemma_h2h_table", ["tab:gemma-h2h"]),
    ("gemma4_table", ["tab:gemma4"]), ("ifeval_gguf_table", ["tab:ifeval-gguf"]), ("qwen35_table", ["tab:qwen35"]),
    ("qwen35_coverage_table", ["tab:qwen35-coverage"]), ("prediction", ["fig:predict", "tab:predict-detail"]),
    ("share_table", ["tab:share"]), ("speed_table", ["tab:speed"]), ("frontier_figure", ["fig:frontier"]),
    ("retrain_table", ["tab:retrain"]), ("main_table", ["tab:main"]), ("baseline_table", ["tab:baselines"]),
    ("drift_table", ["tab:drift"]), ("anchor_scale_table", ["tab:anchor-scale"]), ("tasks_table", ["tab:tasks"]),
    ("uncertainty_table", ["tab:uncertainty"]), ("numerics_table", ["tab:numerics"]),
    ("interp_precision", ["tab:interp-precision", "fig:interp-precision"]), ("crossed_table", ["tab:crossed"]),
]

# The zero-drift builders (paper/build_zd.py) and the labels of what they write.
ZD_BUILDERS = [
    ("zd_macros", ["macros:zd"]), ("r9_table", ["tab:zd-ablation"]), ("r9_short", ["tab:zd-short"]),
    ("roster_table", ["tab:zd-roster"]), ("summary_figure", ["fig:overview"]), ("roster_figure", ["fig:zd-heat"]),
    ("ifeval_table", ["tab:zd-ifeval"]),
    ("presinq8b_table", ["tab:zd-presinq8b"]),
]

# Summaries the zero-drift builders read, with the script that computes each and the raw results it reads
SUMMARIES = {
    "r9_summary.json": ("scripts/analyze_r9.py", ["llama/r9.json", "llama/r7_stock.json", "llama/r17.json"],
                        ["real/r9", "real/r7", "real/r17"]),
    "r10_summary.json": ("scripts/analyze_r10.py", ["llama/r10.json", "llama/r10ref.json", "llama/r8_orig.json"],
                         ["real/r10", "real/r10ref", "real/r8_orig"]),
    "r10_uncertainty.json": ("scripts/zd_uncertainty.py", ["llama/r10.json", "llama/r10ref.json", "llama/r8_orig.json"],
                             ["real/r10", "real/r10ref", "real/r8_orig"]),
}

# Training records of the checkpoints named in the result files, by result-file stem: model name -> record.
RECORDS = {
    "r17": lambda n: f"q17r_{n}_train.json", "r17_self": lambda n: f"q17r_{n}_train.json",
    "r17_sweep": lambda n: f"q17r_{n}_train.json", "r17_sweep_self": lambda n: f"q17r_{n}_train.json",
    "r8": lambda n: {"RA200": "q8r_RA200_train.json"}.get(n), "r8_self": lambda n: {"RA200": "q8r_RA200_train.json"}.get(n),
    "r4": lambda n: f"q4r_{n}_train.json", "r4_self": lambda n: f"q4r_{n}_train.json",
    "rg1": lambda n: {"RA": "g1r_RA_train.json"}.get(n), "rg1_self": lambda n: {"RA": "g1r_RA_train.json"}.get(n),
    "rg1_rt": lambda n: {"RArt": "g1r_RA_rt_train.json"}.get(n),
    "rg4e2": lambda n: {"RA": "g4e2_RA_train.json"}.get(n), "rg4e2_self": lambda n: {"RA": "g4e2_RA_train.json"}.get(n),
    "rg4e2_rt": lambda n: {"RArt": "g4e2_RA_rt_train.json"}.get(n),
    "gemma3_1b": lambda n: {"RArt": "g1r_RA_rt_train.json"}.get(n),
    "gemma4_e2b": lambda n: {"RArt": "g4e2_RA_rt_train.json"}.get(n),
}
R5 = {"FRDu_r5": "q17r_FRDu_s0_r5_train.json", "FRDa_r5": "q17r_FRDa_s0_r5_train.json",
      "RNa100_r5": "q17r_RNa100_s0_r5_train.json"}
for stem in ("r5_bf16", "r5_f32", "r5_web"):
    # interpolated checkpoints (FRDu_r5_aXXX) are computed from the FRDu_r5 weights and the original's
    RECORDS[stem] = lambda n: R5.get(n) or (R5["FRDu_r5"] if n.startswith("FRDu_r5_a") else None)
# private Hugging Face repositories holding the retrained weights (their hub LFS hashes match the training records)
HUB = {"q17r_FRDu_s0_r5_train.json": "NoemaAI-labs/qres-qwen3-1.7b-frd-noanchor-r5",
       "q17r_FRDa_s0_r5_train.json": "NoemaAI-labs/qres-qwen3-1.7b-frd-lambda50-r5",
       "q17r_RNa100_s0_r5_train.json": "NoemaAI-labs/qres-qwen3-1.7b-noise-lambda100-r5"}
# numerics/<stem>.json files hold models by key rather than by "model/format" entries
NUMERICS = {"r5_frdu17": ["FRDu_r5"], "q17r_FRDu_r5i": ["FRDu_r5"], "r5_anchored17": ["FRDa_r5", "RNa100_r5"]}
# zero-drift preparations: round 9 on Qwen3-1.7B and round 10 on the roster; the factors of the released models are
# in factors/, and every factor archive's hash is in results/factor_archives.json
for stem in ("r9", "r9_keep"):
    RECORDS[stem] = lambda n: f"q17_{n}_train.json"
for stem in ("r10", "r10_keep", "r10c", "r10c_keep", "r10d", "r10d_keep"):
    RECORDS[stem] = lambda n, s=stem: f"{s.split('_')[0]}_{n}_train.json"
for size in ("08b", "2b", "4b"):
    RECORDS[f"r35_{size}"] = (lambda s: lambda n: {"RA200": f"q35b_{s}_RA200_train.json"}.get(n))(size)
    RECORDS[f"r35_{size}_self"] = RECORDS[f"r35_{size}"]

# zero-drift checkpoints published as Noema QuantReady releases
RELEASED = {"r10_qwen35_2b_zd": "Qwen3.5-2B-Base-QuantReady", "r10_gemma4_e2b_zd": "gemma-4-E2B-QuantReady",
            "r10d_gemma4_e2b_it_zd": "gemma-4-E2B-it-QuantReady"}

RETRAINED = {"g1r_RA_rt_train.json": "retrain of g1r_RA with the recorded command and seed (native-export IFEval)",
             "g4e2_RA_rt_train.json": "retrain of g4e2_RA with the recorded command and seed (native-export IFEval)",
             "q17r_FRDu_s0_rt_train.json": "retrain of q17r_FRDu_s0 (interpolation check)",
             "q17r_FRDu_s0_r5_train.json": "second retrain of q17r_FRDu_s0 with the recorded command and seed "
                                           "(numerical controls, fp32 interpolation, crossed exporter-by-text check)",
             "q17r_FRDa_s0_r5_train.json": "retrain of q17r_FRDa_s0 with the recorded command and seed (numerical controls)",
             "q17r_RNa100_s0_r5_train.json": "retrain of q17r_RNa100_s0 with the recorded command and seed "
                                             "(numerical controls)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def traced(fn):
    reads = set()
    orig_b, orig_v, orig_z = B.load, V.load, Z.load

    def lb(rel):
        reads.add(rel)
        return orig_b(rel)

    def lv(rel):
        reads.add(rel)
        return orig_v(rel)
    def lz(rel):
        reads.add(rel)
        return orig_z(rel)
    B.load, V.load, Z.load = lb, lv, lz
    try:
        fn()
    finally:
        B.load, V.load, Z.load = orig_b, orig_v, orig_z
    return {r for r in reads if (R / r).exists()}


def describe(rel: str) -> dict:
    path = R / rel
    d = json.loads(path.read_text())
    out = {"file": f"results/{rel}", "sha256": sha256(path)}
    if isinstance(d, dict):
        names = sorted({k.split("/", 1)[0] for k in d if "/" in k and not k.startswith("_")})
        if names:
            out["models"] = names
            first = next((v for k, v in d.items() if "/" in k and isinstance(v, dict)), {})
            out["evaluation"] = {k: first[k] for k in ("llama_commit", "text", "ctx", "chunks") if k in first}
    return out


def records_for(rel: str) -> dict:
    stem = Path(rel).stem
    parent = Path(rel).parent.name
    out = {}
    if parent == "numerics":
        names = NUMERICS.get(stem, [])
        key = "r5_bf16"
    elif parent and parent not in ("llama", "ifeval_gguf", "") and not rel.startswith("llama/"):
        names = [stem]
        key = parent
    else:
        d = json.loads((R / rel).read_text())
        names = sorted({k.split("/", 1)[0] for k in d if "/" in k and not k.startswith("_")}) if isinstance(d, dict) else []
        key = stem
    fn = RECORDS.get(key)
    for n in names:
        rec = fn(n) if fn else None
        if rec and (R / rec).exists():
            r = json.loads((R / rec).read_text())
            out[n] = {"training_record": f"results/{rec}", "weights_sha256": r.get("ckpt_sha256") or "not recorded",
                      "args": {k: r.get("args", {}).get(k) for k in ("model", "arm", "anchor", "steps", "seed", "optim", "comps", "formats", "fps_bound", "dro", "scale_grad", "init", "awq_alpha", "teacher", "base_ckpt") if k in r.get("args", {})}}
            if rec in RETRAINED:
                out[n]["note"] = RETRAINED[rec]
            if rec in HUB:
                key = "computed_from_weights_at" if n.startswith("FRDu_r5_a") else "weights_archived_at"
                out[n][key] = f"https://huggingface.co/{HUB[rec]} (private)"
            if n.startswith("FRDu_r5_a"):
                out[n]["note"] = (f"theta_0 + {int(n[-3:]) / 100:g} (theta - theta_0) between the original and FRDu_r5, "
                                  "saved in fp32 by qres.numerics --modes interp")
    return out


def main():
    expected = json.loads((ROOT / "qres/expected_hashes.json").read_text())
    manifest = {"generated_by": "scripts/manifest.py", "artifacts": {},
                "original_models_with_verified_hashes": expected,
                "notes": ["Weight hashes are recorded for the checkpoints trained after the hashing was added (the matched "
                          "controls, the confirmations, Gemma, Qwen3.5 and the retrains); earlier exploratory checkpoints "
                          "have none.",
                          "The native-export IFEval results (tab:ifeval-gguf) use retrained FRD checkpoints; the KL results "
                          "for the same models (tab:gemma4, tab:gemma-h2h, fig:overview) use the first runs. tab:retrain "
                          "compares the two.",
                          "Pre-SINQ checkpoints are produced by its official search; their weight hashes were not recorded.",
                          "Results whose model names end in _r5 (tab:numerics, tab:interp-precision, fig:interp-precision, "
                          "tab:crossed) come from 1.7B checkpoints retrained from their recorded commands after the "
                          "originals had been deleted; every other 1.7B table uses the first runs.",
                          "llama.cpp conversions are cached under a key derived from the SHA-256 of every weight file and "
                          "the conversion settings (qres/llama_eval.py: content_id, cache_key)."]}
    for fname, labels in BUILDERS:
        fn = getattr(B, fname, None)
        if fn is None:
            continue
        reads = traced(fn)
        files = [describe(r) for r in sorted(reads)]
        ckpts = {}
        for r in sorted(reads):
            ckpts.update(records_for(r))
        for lab in labels:
            manifest["artifacts"][lab] = {"builder": f"paper/build.py:{fname}", "results": files, "checkpoints": ckpts}
    for fname, labels in ZD_BUILDERS:
        fn = getattr(Z, fname)
        reads = traced((lambda f=fn: f(Z.RECIPE)) if fname in ("roster_figure", "summary_figure") else fn)
        derived = {}
        for r in list(reads):  # a summary stands for the raw results its analysis script reads
            if r in SUMMARIES:
                script, files, dirs = SUMMARIES[r]
                raw = [f for f in files if (R / f).exists()]
                raw += sorted(str(q.relative_to(R)) for d in dirs if (R / d).is_dir() for q in (R / d).glob("*.json"))
                derived[r] = script
                reads |= set(raw)
        files = [describe(r) for r in sorted(reads)]
        ckpts = {}
        for r in sorted(reads):
            ckpts.update(records_for(r))
        archives = json.loads((R / "factor_archives.json").read_text())["archives"]
        for n, c in ckpts.items():  # a zero-drift checkpoint is its original with these factors folded in
            tag = Path(c["training_record"]).name.replace("_train.json", "")
            if tag in archives:
                c["factors"] = {"archive_sha256": archives[tag]["sha256"]}
                if tag in RELEASED:
                    name = RELEASED[tag]
                    c["factors"].update({"file": f"factors/{name}.npz", "sha256": sha256(ROOT / "factors" / f"{name}.npz"),
                                         "release": f"https://huggingface.co/NoemaAI-labs/{name}",
                                         "rebuild": f"python -m qres.rebuild --factors factors/{name}.npz --out DIR --compare"})
        for lab in labels:
            manifest["artifacts"][lab] = {"builder": f"paper/build_zd.py:{fname}", "results": files, "checkpoints": ckpts,
                                          "summaries_computed_by": derived}
    (R / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print("wrote results/MANIFEST.json with", len(manifest["artifacts"]), "artifacts")


if __name__ == "__main__":
    main()
