"""Qwen tokenization and passage length limits for LACE."""

import numpy as np

from detector.artifacts import BASE

BODY = 1482


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(BASE), local_files_only=True
    ).backend_tokenizer


def encode(texts, tk):
    for start in range(0, len(texts), 1024):
        for enc in tk.encode_batch(
            texts[start : start + 1024], add_special_tokens=False
        ):
            yield np.asarray(enc.ids[:BODY], np.int32)


class Documents:
    """A contiguous token array indexed by the boundaries of each independent text."""

    def __init__(self, ids, offsets):
        self.ids = ids
        self.offsets = offsets
        self.length = np.diff(self.offsets)
        if not len(self.length) or self.length.min() < 1:
            raise ValueError("Empty input")

    def __getitem__(self, i):
        return self.ids[self.offsets[i] : self.offsets[i + 1]]

    def __len__(self):
        return len(self.length)

    @classmethod
    def join(cls, rows):
        z = list(rows)
        return cls(
            np.concatenate(z), np.cumsum([0] + list(map(len, z)), dtype=np.int64)
        )

    @classmethod
    def from_text(cls, texts, tk):
        return cls.join(encode(texts, tk))


def text_rows(rows, tk):
    """Preserve short texts verbatim and decode the first BODY tokens of longer ones."""
    for start in range(0, len(rows), 1024):
        text = rows[start : start + 1024]
        ids = tk.encode_batch(text, add_special_tokens=False)
        for t, enc in zip(text, ids):
            yield (
                t
                if len(enc.ids) <= BODY
                else tk.decode(enc.ids[:BODY], skip_special_tokens=False).rstrip()
            )
