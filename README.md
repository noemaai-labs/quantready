# Noema QuantReady

This repository accompanies the paper **[One Checkpoint for Every Quantizer: Format Lock-In and Zero-Drift Preparation
of Open-Weight Releases](https://doi.org/10.5281/zenodo.24665150)** by Armin Stamate and Jacob Aronow (NoemaAI, 2026),
together with the Noema QuantReady models released alongside it. It holds what you need to check the paper's results
and the released models for yourself: the
evaluation harness behind every measurement, the per-window results with the scripts that turn them into the paper's
tables and figures, and a tool that rebuilds each released model from its original and confirms that it matches the
published weights.

Noema QuantReady is the name under which NoemaAI releases models prepared with the method the paper calls zero-drift
format-randomized distillation (ZD-FRD). A QuantReady model computes the same function as its original in full
precision, and when it is quantized, by llama.cpp, MLX, bitsandbytes or HQQ, the result stays measurably closer to the
original model than quantizing the original does.

## The paper

The paper is open access on Zenodo: [doi.org/10.5281/zenodo.24665150](https://doi.org/10.5281/zenodo.24665150).

> Users frequently compress open-weight language models using third-party quantization frameworks, resulting in
> behaviors that deviate from the original model. Google's quantization-aware Gemma 3 release is optimized for a single
> format; under 20 of our 30 compression settings, its compressed variants deviate more from the original than those of
> the unprepared model. An exact error decomposition reveals that this preparation alters the behavior of the
> uncompressed model itself, and only the target format cancels this shift. A universally robust release should
> instead preserve the model's original output distribution.
>
> We introduce zero-drift format-randomized distillation (ZD-FRD), a method that learns weight rescalings which cancel
> exactly. This allows the uncompressed model to retain its original functionality, up to negligible floating-point
> differences, while rendering the weights more amenable to high-fidelity quantization. Preparation takes hours on a
> single GPU. Across these settings, ZD-FRD yields compressed variants that are on average closer to the original than
> the unprepared model's for all 13 models tested, reducing error by up to 2.1x. It outperforms Google's Gemma releases
> across most settings. On an 8B-parameter model, it achieves a 1.84x error reduction, compared to 1.47x for Pre-SINQ,
> the strongest baseline method. At 3-bit precision, its compressed model scores two percentage points higher on a
> standard knowledge benchmark than the unprepared baseline. Because ZD-FRD introduces no deliberate change to what the
> model computes, developers can adopt it without compromising the model's trusted baseline behavior.

```bibtex
@techreport{stamate2026checkpoint,
  title       = {One Checkpoint for Every Quantizer: Format Lock-In and Zero-Drift Preparation of Open-Weight Releases},
  author      = {Stamate, Armin and Aronow, Jacob},
  institution = {NoemaAI},
  year        = {2026},
  doi         = {10.5281/zenodo.24665150},
  url         = {https://doi.org/10.5281/zenodo.24665150}
}
```

## Released models

Every release is in the [Noema QuantReady collection](https://huggingface.co/collections/NoemaAI-labs/noema-quantready-6b0b0a4cf109cb84340614f8)
on Hugging Face, as bf16 weights and as GGUF files (Q8\_0, Q5\_K\_M, Q4\_K\_M and Q3\_K\_M). The last column is the
KL divergence of each quantized model from the original, against the original quantized the same way, in geometric
mean over the paper's 30 exporters.

| Model | Weights | GGUF | Across 30 exporters |
|---|---|---|---|
| Gemma 4 E2B-it | [`gemma-4-E2B-it-QuantReady`](https://huggingface.co/NoemaAI-labs/gemma-4-E2B-it-QuantReady) | [`-GGUF`](https://huggingface.co/NoemaAI-labs/gemma-4-E2B-it-QuantReady-GGUF) | 1.26× lower, closer under 29 of 30 |
| Gemma 4 E2B | [`gemma-4-E2B-QuantReady`](https://huggingface.co/NoemaAI-labs/gemma-4-E2B-QuantReady) | [`-GGUF`](https://huggingface.co/NoemaAI-labs/gemma-4-E2B-QuantReady-GGUF) | 1.47× lower, closer under 30 of 30 |
| Qwen3.5 2B Base | [`Qwen3.5-2B-Base-QuantReady`](https://huggingface.co/NoemaAI-labs/Qwen3.5-2B-Base-QuantReady) | [`-GGUF`](https://huggingface.co/NoemaAI-labs/Qwen3.5-2B-Base-QuantReady-GGUF) | 1.15× lower, closer under 29 of 30 |

## Check a released model

A QuantReady model is its original with per-channel rescalings folded into the weights: some rows or columns of a
weight are multiplied by a factor, and whatever reads them, or the normalization in front of them, is divided by the
same factor, so the network computes the same function. Each file in `factors/` holds those factors for one release,
and `qres/rebuild.py` folds them into the original:

```sh
pip install -r requirements.txt
python -m qres.rebuild --factors factors/Qwen3.5-2B-Base-QuantReady.npz --out rebuilt/qwen35 --compare
```

This downloads the original at the revision recorded in the factor file, folds the factors into it in fp32, casts the
result to bf16 as the release was, and compares every tensor with the published release; a release checks out when
every tensor is identical. With `--check` it also measures the rebuilt model's KL divergence from the original, which
sits at the level of floating-point noise. The fold is short enough to read in one sitting, and
`tests/test_rebuild.py` confirms on small random models that it leaves the function unchanged. The rebuild holds the
model in fp32, which takes about 13 GB of memory for Qwen3.5 2B and about 21 GB for Gemma 4 E2B (on a 16 GB machine it
also runs with swap, in about five minutes).

`results/quantready/` keeps the record made when each release was built: the weight statistic checked against the
evaluated checkpoint, the sizes of the GGUF files against the evaluated ones, and, for Qwen3.5 2B, a repeat of the
Q4\_K\_M measurement.

## Evaluate a checkpoint

The paper's 30 exporters are 22 llama.cpp formats at a pinned build (12 plain and 10 with an importance matrix) and 8
library settings: bitsandbytes NF4 and FP4, each with and without double quantization, and HQQ and MLX at 4 and 3 bits.
Each quantized model is scored by its KL divergence from the original full-precision model, on 100 WikiText-2 windows
of 512 tokens for llama.cpp and on held-out FineWeb-Edu text for the libraries. To score a QuantReady model and its
original the same way:

```sh
export QRES_AUTO_CLASS=image-text-to-text   # Gemma 4 and Qwen3.5 load as image-text-to-text models
python -m qres.llama_eval --base Qwen/Qwen3.5-2B-Base --base_name qwen35_2b --chunks 100 \
  --models NoemaAI-labs/Qwen3.5-2B-Base-QuantReady Qwen/Qwen3.5-2B-Base --names quantready original \
  --formats Q8_0 Q5_K_M Q4_K_M Q4_K_S Q4_1 Q4_0 IQ4_NL IQ4_XS Q3_K_L Q3_K_M Q3_K_S Q2_K \
  --imat_formats Q4_K_M Q4_K_S IQ4_XS Q3_K_M Q3_K_S IQ3_M IQ3_XS IQ3_XXS Q2_K IQ2_M --tag llama/mine
python -m qres.real_exporters --base Qwen/Qwen3.5-2B-Base \
  --ckpts NoemaAI-labs/Qwen3.5-2B-Base-QuantReady Qwen/Qwen3.5-2B-Base --names quantready original --tag real/mine
```

`llama_eval` builds llama.cpp at the paper's commit with the two small changes in `third-party/` (the running KL
divergence printed with more decimals, so that per-window values can be recovered, and the full-vocabulary EAR
accumulated beside it), and writes per-window results to `results/llama/mine.json`; `real_exporters` writes to
`results/real/mine.json`. llama.cpp's CUDA kernels differ slightly between GPU models, so compare checkpoints scored on
the same type of GPU, as the paper does. `qres/chat_kl.py`, `qres/ifeval_gguf.py` and `qres/std_tasks.py` give KL
divergence on chat-formatted text, instruction following of native GGUF exports, and multiple-choice accuracy under
the standard protocol.

## Regenerate the paper's tables

```sh
python scripts/analyze_r9.py; python scripts/analyze_r10.py; python scripts/zd_uncertainty.py
python paper/build.py; python paper/build_zd.py
python scripts/manifest.py
```

The analysis scripts recompute the summaries in `results/` from the per-window results, with paired bootstrap
intervals; the builders write every table to `paper/tables/` and every figure to `paper/figures/`; and the manifest,
`results/MANIFEST.json`, ties each table and figure to the result files it was computed from (with their SHA-256), the
checkpoints those results name, and the weight hashes recorded when each checkpoint was trained.

## Contents

| Path | Contents |
|---|---|
| `qres/rebuild.py`, `factors/` | The rebuild and comparison tool, and the factors of each released model. |
| `qres/llama_eval.py`, `qres/real_exporters.py` | The 30 exporters: llama.cpp formats at the pinned build, and bitsandbytes, HQQ and MLX through their own libraries. |
| `qres/chat_kl.py`, `qres/ifeval_gguf.py`, `qres/ifeval_hf.py`, `qres/std_tasks.py` | Chat-text KL divergence, IFEval of GGUF exports and of unquantized models, and multiple-choice accuracy. |
| `qres/numerics.py`, `qres/dq_diag.py`, `qres/speed_bench.py`, `qres/slq_compare.py` | Numerical controls of the harnesses, the bitsandbytes double-quantization diagnosis, inference speed, and the comparison with SLQ's bit allocation. |
| `results/` | Per-window results behind every table and figure, the summaries computed from them, the training records with their weight hashes, and the compute used (`compute.json`). |
| `paper/` | The builders of the paper's tables and figures, and their output. |
| `scripts/` | The analyses that compute the summaries, and the manifest. |
| `third-party/` | The changes our evaluation makes to llama.cpp's perplexity tool, as a diff against the pinned commit. |

This repository covers verification: it lets anyone confirm what the released models are and reproduce the
measurements in the paper. The preparation code that produces new QuantReady models is not part of it. To have a model
prepared, reach NoemaAI through [noemaai.com](https://noemaai.com).

## License

The code, results and factor files are released under the Apache License 2.0 (`LICENSE`). The released models carry
the Apache 2.0 license of their originals.
