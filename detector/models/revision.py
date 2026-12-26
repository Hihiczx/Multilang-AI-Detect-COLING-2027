"""Revision verification with two prompt contexts for the same passage."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from .backbone import tower
from .batches import SHAPES, pack

SHAPE = [*SHAPES, (3, 1792), (3, 2048), (2, 2304), (2, 2560), (2, 2816), (2, 3072)]


def edit_prompt(tk):
    pre = "<|im_start|>user\nPolish this passage. Keep the meaning and language. Output only the passage.\n\n"
    mid = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    post = "<|im_end|>\n<|im_start|>user\nWas the original already revised by an AI editor? Answer 0 for an untouched human draft or 2 for an AI revision.<|im_end|>\n<|im_start|>assistant\n"
    out = [tk.encode(x, add_special_tokens=False).ids for x in (pre, mid, post)]
    assert sum(map(len, out)) + 2 * 1482 <= 3072
    return out


def plan(ix, lens, render):
    length = 2 * lens + sum(map(len, render))
    micro = pack(np.arange(len(ix)), length, [], [], shapes=SHAPE)
    for mb in micro:
        p = mb.ix
        mb.ix = ix[p]
        mb.sizes = lens[p]
    return micro


def expand(data, mb, render):
    pre, mid, post = render
    arr = np.zeros((mb.b, mb.t), np.int32)
    arr[:, : len(pre)] = pre
    lengths = np.zeros(mb.b, dtype=np.int64)
    for i, (k, length) in enumerate(zip(mb.ix, mb.sizes)):
        body = data[k][:length]
        a = len(pre)
        b = a + length
        d = b + len(mid)
        e = d + length
        arr[i, a:b] = body
        arr[i, b:d] = mid
        arr[i, d:e] = body
        arr[i, e : e + len(post)] = post
        lengths[i] = length
    if len(mb) < mb.b:
        arr[len(mb) :] = arr[0]
        lengths[len(mb) :] = lengths[0]
    return torch.from_numpy(arr).cuda(), torch.from_numpy(lengths).cuda()


@dataclass
class Config:
    pre: int
    mid: int
    post: int
    freeze: int = 5
    sample: int = 128


class RevisionVerifier(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.backbone = m = tower()
        m.embed_tokens.requires_grad_(False)
        m.layers[: c.freeze].requires_grad_(False)
        self.answer = nn.Linear(1024, 2)
        with torch.no_grad():
            self.answer.weight.copy_(m.embed_tokens.weight[[15, 17]])
            self.answer.bias.zero_()
        self.edit = nn.Sequential(
            nn.LayerNorm(3 * 1024), nn.Linear(3072, 224), nn.SiLU(), nn.Linear(224, 3)
        )
        self.probe = nn.Sequential(
            nn.LayerNorm(2048),
            nn.Linear(2048, 192),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(192, 2),
        )
        self.register_buffer("frac", torch.arange(1, c.sample + 1), persistent=False)

    def forward(self, ids, lengths):
        c = self.c
        m = self.backbone
        x = m.embed_tokens(ids)
        b, t = ids.shape
        rope = m.rotary_emb(
            x, torch.arange(t, device=x.device).view(1, 1, -1).expand(3, 1, -1)
        )
        row = torch.arange(b, device=x.device)
        p = row[:, None]
        before = c.pre + ((lengths[:, None] - 1) * self.frac[None]) // c.sample
        after = before + lengths[:, None] + c.mid
        end = c.pre + lengths * 2 + c.mid + c.post - 1

        def pick(locs):
            return F.normalize(x[p, locs].float(), dim=2, eps=1.0e-6) * 32

        for i, layer in enumerate(m.layers, 1):
            x = layer(x, position_embeddings=rope, attention_mask=None, use_cache=False)
            if i == 20:
                local = self.probe(torch.cat([pick(before), pick(after)], dim=-1))
        main = self.answer(m.norm(x[row, end].float()).float())
        return main, local

    def read(self, out):
        context = out[0][:, 1] - out[0][:, 0]
        w = (self.frac / self.c.sample) ** 0.5
        local = (out[1][:, :, 1] - out[1][:, :, 0]) @ w / w.sum()
        return torch.stack([context, local], 1)

    @classmethod
    def restore(cls, path):
        with safe_open(str(path), framework="pt") as f:
            cfg = Config(**json.loads(f.metadata()["mirror"]))
        net = cls(cfg)
        sd = load_file(str(path))
        assert set(sd) == {n for n, p in net.named_parameters() if p.requires_grad}
        net.load_state_dict(sd, strict=False)
        return net


@torch.inference_mode()
def forward(net, data, index, tk):
    net.eval()
    render = edit_prompt(tk)
    assert list(map(len, render)) == [net.c.pre, net.c.mid, net.c.post]
    rows = []
    results = []
    for mb in plan(index, data.length[index], render):
        y = net.read(net(*expand(data, mb, render)))
        rows.append(mb.ix)
        results.append(y[: len(mb)])
    ids = np.concatenate(rows)
    sort = np.argsort(ids)[np.argsort(np.argsort(index))]
    assert np.array_equal(ids[sort], index)
    raw = torch.cat(results, 0).cpu().numpy()[sort]
    assert np.isfinite(raw).all()
    return raw


def collapse(raw):
    return 0.80 * raw[:, 0] + 0.20 * raw[:, 1]
