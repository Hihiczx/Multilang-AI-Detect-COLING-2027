"""Expansion-Augmented SFT uses its own chat template, vocabulary and truncation procedure."""

import numpy as np
from safetensors.torch import load_file
from transformers import AutoTokenizer

from detector.tokenization import Documents

from .backbone import DigitReadout
from .batches import clear, predict

START = "<|im_start|>user\nText:\n<text>\n"
END = "\n</text>\nPlease determine whether the text is AI generated, output 0 for human-written, output 1 for AI-generated, output 2 for AI-refined.<|im_end|>\n<|im_start|>assistant\n"


def ref_tokenizer(ref):
    t = AutoTokenizer.from_pretrained(str(ref), local_files_only=True).backend_tokenizer
    assert [t.encode(str(i), add_special_tokens=False).ids for i in range(3)] == [
        [15],
        [16],
        [17],
    ]
    assert t.encode(START).ids[-1] == 198 and t.encode(END).ids[-1] == 198
    return t


def ref_encode(texts, tk):
    for start in range(0, len(texts), 1000):
        part = texts[start : start + 1000]
        for text, enc in zip(
            part,
            tk.encode_batch([START + t + END for t in part], add_special_tokens=False),
        ):
            ids = enc.ids
            if len(ids) > 1533:
                body = tk.encode(text, add_special_tokens=False).ids
                keep = len(body) - (len(ids) - 1533)
                while True:
                    cut = tk.decode(body[:keep], skip_special_tokens=False).rstrip()
                    ids = tk.encode(START + cut + END, add_special_tokens=False).ids
                    if len(ids) <= 1533 or keep <= 1:
                        break
                    keep -= 8
            assert ids[-3:] == [248045, 74455, 198] and len(ids) <= 1533
            yield np.asarray(ids, np.int32)


def forward(texts, snapshot):
    tk = ref_tokenizer(snapshot.tokenizer_dir)
    docs = Documents.join(ref_encode(texts, tk))
    net = DigitReadout()
    net.backbone.load_state_dict(
        load_file(str(snapshot.weights("expansion_sft"))), strict=True
    )
    net.cuda().eval()
    result, _ = predict(net, docs, np.arange(len(docs)), [], [])
    del net
    clear()
    return result
