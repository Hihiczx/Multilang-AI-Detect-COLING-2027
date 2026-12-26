"""Bucket independent inputs by length and restore the requested row order."""

import gc
from dataclasses import dataclass

import numpy as np
import torch


@torch.inference_mode()
def predict(net, corpus, index, pre, post):
    net.eval()
    micro = pack(index, corpus.length[index], pre, post)
    indices = []
    outputs = []
    for batch in micro:
        out, loc = net.read(net(*samples(corpus, batch, pre, post)))
        outputs.append(torch.cat([out, loc], dim=-1)[: len(batch)])
        indices.append(batch.ix)
    both = torch.cat(outputs, dim=0).cpu().numpy()
    assert np.isfinite(both).all()
    order = np.argsort(np.concatenate(indices))[np.argsort(np.argsort(index))]
    assert np.array_equal(np.concatenate(indices)[order], index)
    return both[order, :3], both[order, 3:]


def clear():
    gc.collect()
    torch.cuda.empty_cache()


# Limit padding and avoid frequent recompilation of kernels. Common microbatches
# have exactly 6144 padded tokens. The final partial batch is filled with dummy
# rows that are discarded before returning the scores.
SHAPES = [
    (48, 128),
    (32, 192),
    (24, 256),
    (19, 320),
    (16, 384),
    (13, 448),
    (12, 512),
    (10, 576),
    (9, 640),
    (8, 768),
    (7, 832),
    (6, 1024),
    (5, 1216),
    (4, 1536),
]


@dataclass
class Batch:
    ix: np.ndarray
    sizes: np.ndarray
    b: int
    t: int

    def __len__(self):
        return len(self.ix)


def pack(index, lengths, prefix, suffix, *, shapes=SHAPES):
    lengths = np.asarray(lengths)
    padded = lengths + len(prefix) + len(suffix)
    assert np.min(lengths) > 0 and padded.max() <= shapes[-1][1], (
        lengths.min(),
        padded.max(),
    )
    bins = np.searchsorted([s[1] for s in shapes], padded)
    micro = []
    for slot, (b, t) in enumerate(shapes):
        pos = np.flatnonzero(bins == slot)
        for start in range(0, len(pos), b):
            p = pos[start : start + b]
            micro.append(Batch(index[p], lengths[p], b, t))
    return micro


def samples(corpus, batch, pre, post):
    b, t = batch.b, batch.t
    n = len(batch)
    arr = np.zeros((b, t), np.int32)
    arr[:, : len(pre)] = pre
    body = np.zeros(b, np.int64)
    body[:n] = len(pre) + batch.sizes - 1
    for row, (ix, size) in enumerate(zip(batch.ix, batch.sizes)):
        a = len(pre) + size
        arr[row, len(pre) : a] = corpus[ix][:size]
        arr[row, a : a + len(post)] = post
    if n < b:
        arr[n:] = arr[0]
        body[n:] = body[0]
    positions = torch.as_tensor(body, device="cuda")
    return torch.as_tensor(arr, device="cuda"), positions + len(post), positions
