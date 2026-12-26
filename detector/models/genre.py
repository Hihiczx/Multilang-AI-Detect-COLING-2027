"""Two answer orders for one genre question on the same passage."""

import numpy as np

from detector.tokenization import Documents, tokenizer

from .backbone import DigitReadout
from .batches import clear, predict


def rendering(tk, inverse):
    pre = "<|im_start|>user\nIdentify the genre of the passage below.\n\nPassage:\n"
    narrative = "Literary fiction, a novel, a short story or a fictional scene"
    nonfiction = "Nonfiction, including articles, reports, descriptions, reference works and advertising"
    a, b = (nonfiction, narrative) if inverse else (narrative, nonfiction)
    post = (
        f"\n\nChoose one genre.\n0. {a}\n1. {b}\nAnswer with a single digit."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return tk.encode(pre, add_special_tokens=False).ids, tk.encode(
        post, add_special_tokens=False
    ).ids


def literary(data, idx):
    output = np.zeros(len(data), np.float32)
    if len(idx) == 0:
        return output
    tk = tokenizer()
    net = DigitReadout().cuda().eval()
    short = Documents.join(data[i][:768] for i in idx)
    logits = []
    for inv in [False, True]:
        pre, post = rendering(tk, inv)
        s, _ = predict(net, short, np.arange(len(short)), pre, post)
        logits.append(s[:, int(inv)] - s[:, int(not inv)])
    # Zero evidence receives no correction. The new term is bounded by the
    # transfer margin, including at extreme confidence.
    output[idx] = np.tanh((logits[0] + logits[1]) * 0.25).clip(0.0, 1.0)
    del net
    clear()
    return output
