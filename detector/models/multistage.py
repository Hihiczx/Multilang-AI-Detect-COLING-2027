"""Multi-stage classifier from a Qwen tower with prefix supervision."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from .backbone import tower
from .batches import pack, samples


@dataclass
class Config:
    freeze: int
    aux_layer: int
    aux_count: int
    prompt: str


class MultiStageClassifier(nn.Module):
    def __init__(self, c: Config, accel=True):
        super().__init__()
        self.c = c
        self.backbone = m = tower(accel)
        m.embed_tokens.requires_grad_(False)
        for layer in m.layers[: c.freeze]:
            layer.requires_grad_(False)
        self.answer = nn.Linear(1024, 3, bias=True)
        with torch.no_grad():
            self.answer.weight.copy_(m.embed_tokens.weight[15:18])
            self.answer.bias.zero_()
        self.local = nn.Sequential(
            nn.LayerNorm(1024), nn.Linear(1024, 256), nn.SiLU(), nn.Linear(256, 3)
        )
        self.origin = nn.Sequential(
            nn.LayerNorm(1024), nn.Linear(1024, 128), nn.SiLU(), nn.Linear(128, 4)
        )
        self.subtype = nn.Sequential(
            nn.LayerNorm(1024), nn.Linear(1024, 320), nn.SiLU(), nn.Linear(320, 15)
        )
        self.register_buffer(
            "sample", torch.arange(1, c.aux_count + 1), persistent=False
        )

    def forward(self, ids, last, body_end):
        # Right padded, strictly causal. No pad can contribute to earlier positions.
        m = self.backbone
        x = m.embed_tokens(ids)
        pos = torch.arange(x.size(1), device=x.device).view(1, 1, -1).expand(3, 1, -1)
        rope = m.rotary_emb(x, pos)
        b = torch.arange(ids.size(0), device=ids.device)
        positions = (body_end[:, None] * self.sample[None, :]) // self.c.aux_count
        for i, layer in enumerate(m.layers):
            x = layer(x, position_embeddings=rope, attention_mask=None, use_cache=False)
            if i + 1 == self.c.aux_layer:
                features = x[b[:, None], positions].float()
        state = x[b, last].float()
        out = self.answer(m.norm(state).float())
        aux = self.local(features)
        return out, aux, self.subtype(state)

    def read(self, preds):
        out, aux = preds[:2]
        ew = (self.sample.float() / self.c.aux_count) ** 1.5
        loc = (aux * ew[None, :, None]).sum(1) / ew.sum()
        return out, loc

    @classmethod
    def restore(cls, path, accel=True):
        with safe_open(str(path), framework="pt") as s:
            meta = json.loads(s.metadata()["config"])
        c = Config(
            **{k: meta[k] for k in ("freeze", "aux_layer", "aux_count", "prompt")}
        )
        net = cls(c, accel)
        sd = load_file(str(path))
        assert sd.keys() == {n for n, p in net.named_parameters() if p.requires_grad}
        net.load_state_dict(sd, strict=False)
        return net


def prompt(style, tk):
    if style != "reader":
        raise ValueError("Expected the Reader prompt.")
    pre = "<|im_start|>user\nIdentify the writing process. 0 = human, 1 = AI, 2 = human edited by AI.\n\n"
    post = "\n\nAnswer with one digit.<|im_end|>\n<|im_start|>assistant\n"
    parts = tk.encode(pre).ids, tk.encode(post).ids
    assert sum(map(len, parts)) + 1482 <= 1536
    return parts


@torch.inference_mode()
def forward(model, data, index, tk):
    pre, post = prompt(model.c.prompt, tk)
    blocks = pack(index, data.length[index], pre, post)
    rows = []
    result = []
    for block in blocks:
        values = model(*samples(data, block, pre, post))
        main, aux = model.read(values)
        out = torch.cat([main, aux, values[2]], 1)
        result.append(out[: len(block)])
        rows.append(block.ix)
    ids = np.concatenate(rows)
    order = np.argsort(ids)[np.argsort(np.argsort(index))]
    assert np.array_equal(ids[order], index)
    scores = torch.cat(result, 0).cpu().numpy()[order]
    assert np.isfinite(scores).all() and scores.shape == (len(index), 21)
    return scores


def collapse(z):
    return 0.82 * z[:, :3] + 0.18 * z[:, 3:6]
