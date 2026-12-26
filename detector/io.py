"""Competition I/O. Model inputs contain no IDs or knowledge of other documents."""

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

PHASE2_SHA256 = "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139"


def read(path, strict=False):
    buf = Path(path).read_bytes()
    if strict and sha256(buf).hexdigest() != PHASE2_SHA256:
        raise ValueError("Expected the official task1-phase2-v1 testp2.json file.")
    raw = buf.decode("utf-8-sig")
    rows = (
        json.loads(raw)
        if raw.strip().startswith("[")
        else [json.loads(x) for x in raw.splitlines() if x.strip()]
    )
    if not isinstance(rows, list) or not rows or (strict and len(rows) != 1000):
        raise ValueError("Expected a nonempty array of records of the requested size.")
    expected = {"id", "text"}
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != expected
            or not isinstance(row["text"], str)
            or not row["text"].strip()
        ):
            raise ValueError(
                "Each input must have only id and text, with nonempty text."
            )
        if not isinstance(row["id"], str) or not row["id"].strip():
            raise ValueError("IDs must be nonempty strings.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate IDs.")
    return rows


def check(pred, records):
    if not isinstance(pred, list) or len(pred) != len(records):
        raise ValueError("Record count mismatch.")
    if any(
        not isinstance(r, dict)
        or set(r) != {"id", "label"}
        or type(r["label"]) is not int
        or not 0 <= r["label"] <= 2
        for r in pred
    ):
        raise ValueError("Unexpected output keys or label values.")
    if [r["id"] for r in pred] != [r["id"] for r in records]:
        raise ValueError("Output ID mismatch.")


def save(records, labels, path):
    path = Path(path)
    if path.suffix.lower() not in (".json", ".jsonl"):
        raise ValueError("Use .json or .jsonl for predictions.")
    pred = [
        {"id": r["id"], "label": int(t)} for r, t in zip(records, labels, strict=True)
    ]
    check(pred, records)
    path.parent.mkdir(parents=True, exist_ok=True)

    def encode(d):
        return json.dumps(d, separators=(",", ":"), ensure_ascii=False)

    text = (
        encode(pred)
        if path.suffix.lower() == ".json"
        else "\n".join(map(encode, pred)) + "\n"
    )
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        tmp = Path(f.name)
        f.write(text)
    try:
        if path.suffix.lower() == ".json":
            check(json.loads(tmp.read_bytes()), records)
        os.link(
            tmp, path
        )  # Atomic creation. Existing predictions are never overwritten.
    finally:
        tmp.unlink(missing_ok=True)
