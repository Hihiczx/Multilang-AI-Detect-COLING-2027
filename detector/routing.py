"""Length-normalized affinity to training vocabulary. No cross-document statistics."""

import numpy as np
from safetensors.numpy import load_file
from scipy import sparse
from sklearn.preprocessing import normalize

VOCAB = 248320


def matrix(data, alphabet):
    x = sparse.csr_matrix(
        (np.ones(len(data.ids), np.float32), data.ids.copy(), data.offsets.copy()),
        shape=(len(data), VOCAB),
    )
    x.sum_duplicates()
    x.data *= alphabet[x.indices]
    x.eliminate_zeros()
    np.sqrt(x.data, out=x.data)
    return normalize(x, copy=False)


def relative(sim, length):
    threshold = (0.45 + 0.19 * np.clip((length - 96) / 240, 0, 1)) * np.sqrt(
        length / (length + 196)
    )
    return sim.max(axis=1) / threshold


def affinity(docs, file):
    r = load_file(str(file))
    s = matrix(docs, r["alphabet"]) @ r["centers"].T
    return relative(s / r["reference"], docs.length)
