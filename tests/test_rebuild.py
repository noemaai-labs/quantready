"""The fold in qres/rebuild.py preserves a model's function: random scales folded into small random models leave their
logits unchanged up to fp32 rounding, for a Llama-style model with grouped-query attention and for a Gemma-style
model whose norms multiply by (1 + weight).

  python -m pytest tests/test_rebuild.py      (or: python tests/test_rebuild.py)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qres.rebuild import decoder_layers, fold  # noqa: E402


def random_scales(model, families, seed=0):
    g = torch.Generator().manual_seed(seed)
    cfg = model.config.get_text_config()
    out = {f: {} for f in families}
    for li, layer in enumerate(decoder_layers(model)):
        width = {"mlp": layer.mlp.up_proj.weight.shape[0], "norm_mlp": cfg.hidden_size, "norm_attn": cfg.hidden_size,
                 "vo": layer.self_attn.v_proj.weight.shape[0]}
        for f in families:
            out[f][li] = torch.exp(0.7 * torch.randn(width[f], generator=g))
    return out


def max_logit_change(model, families):
    torch.manual_seed(0)
    x = torch.randint(0, model.config.vocab_size, (2, 24))
    with torch.no_grad():
        for p in model.parameters():  # move norm weights away from their initial value so the fold has work to do
            if p.dim() == 1:
                p.add_(0.1 * torch.randn_like(p))
        ref = model(input_ids=x).logits
        used = fold(model, random_scales(model, families))
        out = model(input_ids=x).logits
    assert all(used[f] == model.config.num_hidden_layers for f in families), used
    return (out - ref).abs().max().item() / ref.abs().max().item()


def test_llama_gqa():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=101, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    model = LlamaForCausalLM(cfg).float().eval()
    assert max_logit_change(model, ("mlp", "norm_mlp", "norm_attn", "vo")) < 1e-5


def test_gemma_offset_norms():
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    cfg = Gemma3TextConfig(vocab_size=101, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
                           sliding_window=16)
    model = Gemma3ForCausalLM(cfg).float().eval()
    assert max_logit_change(model, ("mlp", "norm_mlp", "norm_attn")) < 1e-5


if __name__ == "__main__":
    test_llama_gqa()
    test_gemma_offset_norms()
    print("fold preserves the function on both test models")
