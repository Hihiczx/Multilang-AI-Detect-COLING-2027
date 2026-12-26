"""Task, prefix, and provenance heads of the provenance classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from .backbone import tower
from .batches import pack, samples

AI = [1, 2, 3, 4, 9, 10, 11, 14]
EDIT = [5, 6, 7, 8, 12, 13]


def question(tk):
    a = "<|im_start|>user\n"
    b = "\n\nWhich best describes the author? 0: human author, 1: AI author, 2: human author with AI editing. Give the number.<|im_end|>\n<|im_start|>assistant\n"
    c, d = [tk.encode(s, add_special_tokens=False).ids for s in (a, b)]
    assert len(c) + len(d) <= 54
    return c, d


@dataclass
class Options:
    start: int
    freeze: int = 2
    k: int = 48


class ProvenanceClassifier(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.backbone = m = tower()
        m.embed_tokens.requires_grad_(False)
        m.layers[: c.freeze].requires_grad_(False)
        self.answer = nn.Linear(1024, 3)
        with torch.no_grad():
            self.answer.weight.copy_(m.embed_tokens.weight[15:18])
            self.answer.bias.zero_()
        self.front = nn.Sequential(
            nn.LayerNorm(2048), nn.Linear(2048, 320), nn.SiLU(), nn.Dropout(0.07)
        )
        self.part = nn.Linear(320, 3)
        self.kind = nn.Linear(320, 15)
        self.task = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 256),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(256, 15),
        )
        self.register_buffer("frac", torch.arange(1, c.k + 1), persistent=False)

    def forward(self, ids, last, body):
        m = self.backbone
        x = m.embed_tokens(ids)
        b, t = ids.shape
        rope = m.rotary_emb(
            x, torch.arange(t, device=x.device).view(1, 1, -1).expand(3, 1, -1)
        )
        row = torch.arange(b, device=x.device)
        where = (
            self.c.start
            + ((body[:, None] - self.c.start) * self.frac[None]) // self.c.k
        )
        depth = []
        for j, layer in enumerate(m.layers, 1):
            x = layer(x, position_embeddings=rope, attention_mask=None, use_cache=False)
            if j in (15, 20):
                depth.append(F.normalize(x[row[:, None], where].float(), dim=-1) * 32.0)
        h = self.front(torch.cat(depth, -1))
        last_hidden = x[row, last].float()
        main = self.answer(m.norm(last_hidden).float())
        return main, self.part(h), self.task(last_hidden), self.kind(h)

    def extract(self, out):
        main, local, task, aux = out
        w = (self.frac.float() / self.c.k) ** 1.15

        def pool(x):
            return (x * w[None, :, None]).sum(1) / w.sum()

        return torch.cat([main, pool(local), task, pool(aux)], 1)

    @classmethod
    def restore(cls, path):
        with safe_open(str(path), framework="pt") as f:
            cfg = Options(**json.loads(f.metadata()["compass"]))
        model = cls(cfg)
        sd = load_file(str(path))
        assert sd.keys() == {k for k, p in model.named_parameters() if p.requires_grad}
        model.load_state_dict(sd, strict=False)
        return model


def primary(z):
    return z[:, :3] * 0.80 + 0.20 * z[:, 3:6]


def source(z):
    return 0.73 * z[:, 6:21] + 0.27 * z[:, 21:]


def grouped(z):
    scores = source(z)
    return np.stack(
        [
            scores[:, 0],
            np.logaddexp.reduce(scores[:, AI], 1),
            np.logaddexp.reduce(scores[:, EDIT], 1),
        ],
        1,
    )


def combine(z, cfg):
    return (
        0.77 * primary(z) / cfg["task_scale"] + 0.23 * grouped(z) / cfg["kind_scale"]
    ) * cfg["unit"]


@torch.inference_mode()
def forward(model, docs, index, tk):
    model.eval()
    pre, post = question(tk)
    pred = []
    order = []
    for b in pack(index, docs.length[index], pre, post):
        out = model.extract(model(*samples(docs, b, pre, post)))
        pred.append(out[: len(b)])
        order.append(b.ix)
    ids = np.concatenate(order)
    values = torch.cat(pred, 0).cpu().numpy()
    ix = np.argsort(ids)[np.argsort(np.argsort(index))]
    assert (
        np.array_equal(ids[ix], index)
        and np.isfinite(values).all()
        and values.shape == (len(index), 36)
    )
    return values[ix]


def margin(z, which):
    src = source(z)
    return np.logaddexp.reduce(src[:, which], 1) - np.logaddexp.reduce(
        np.delete(src, which, axis=1), 1
    )
