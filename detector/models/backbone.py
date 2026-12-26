"""Qwen3.5 text tower, three-way readout and prefix supervision. Only the text backbone is needed."""

from __future__ import annotations

from types import MethodType

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

from ..artifacts import BASE, BASE_SHARD


def _conv(x, weight, bias, activation, seq_idx=None):
    from fla.modules.conv.causal_conv1d import causal_conv1d

    assert seq_idx is None
    return causal_conv1d(x.transpose(1, 2), weight, bias, activation=activation)[
        0
    ].transpose(1, 2)


def _mlp(self, x):
    from fla.modules.activations import swiglu_linear

    return swiglu_linear(
        self.gate_proj(x), self.up_proj(x), self.down_proj.weight, None
    )


def _rms(self, x):
    from fla.modules.layernorm import rms_norm

    return rms_norm(x, self.weight.float() + 1, None, eps=self.eps)


def tower(accel=True):
    config = q35.Qwen3_5TextConfig.from_pretrained(str(BASE), local_files_only=True)
    assert (config.hidden_size, config.num_hidden_layers) == (1024, 24)
    config._attn_implementation = "sdpa"
    config.use_cache = False
    with torch.device("meta"):
        model = q35.Qwen3_5TextModel(config)
    model.rotary_emb = q35.Qwen3_5TextRotaryEmbedding(config)
    pref = "model.language_model."
    with safe_open(str(BASE / BASE_SHARD), framework="pt") as src:
        params = {
            n[len(pref) :]: src.get_tensor(n) for n in src.keys() if n.startswith(pref)
        }
    model.load_state_dict(params, assign=True, strict=True)
    if accel:
        accelerate(model)
    return model


def accelerate(model):
    assert q35.chunk_gated_delta_rule is not None
    for m in model.modules():
        if isinstance(m, q35.Qwen3_5GatedDeltaNet):
            m.causal_conv1d_fn = _conv
        if isinstance(m, q35.Qwen3_5MLP):
            m.forward = MethodType(_mlp, m)
        if isinstance(m, q35.Qwen3_5RMSNorm):
            m.forward = MethodType(_rms, m)


class DigitReadout(nn.Module):
    def __init__(self, accel=True):
        super().__init__()
        self.backbone = tower(accel)
        self.backbone.requires_grad_(False)

    def states(self, ids):
        m = self.backbone
        x = m.embed_tokens(ids)
        p = torch.arange(x.size(1), device=ids.device).view(1, 1, -1).expand(3, 1, -1)
        rope = m.rotary_emb(x, p)
        for layer in m.layers:
            x = layer(x, position_embeddings=rope, attention_mask=None, use_cache=False)
        return x

    def forward(self, ids, last, body_end=None):
        ix = torch.arange(len(ids), device=ids.device)
        h = self.backbone.norm(self.states(ids)[ix, last])
        return F.linear(h, self.backbone.embed_tokens.weight[15:18]).float()

    def read(self, output):
        return output, output
