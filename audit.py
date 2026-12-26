"""Measure rule triggers on official training texts or score the validation split."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

TRAIN_SHA256 = "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b"
KEYS = ("human_written_text", "llm_generated_text", "llm_refined_text")
VALIDATION = Path(__file__).resolve().parent / "configs/validation_groups.json"


def read_split(path, fold):
    """Select triples by position, with labels in HWT, LGT, HLT order."""
    buf = path.read_bytes()
    if hashlib.sha256(buf).hexdigest() != TRAIN_SHA256:
        raise ValueError("Expected the official task1-training-v1 train.json.")
    records = json.loads(buf)
    if fold == "validation":
        groups = json.loads(VALIDATION.read_bytes())
        if (
            len(groups) != 600
            or groups != sorted(set(groups))
            or not all(type(i) is int and 0 <= i < len(records) for i in groups)
        ):
            raise ValueError("Invalid validation group positions.")
    elif fold == "all":
        groups = range(len(records))
    else:
        raise ValueError(f"Unknown audit fold {fold}.")
    texts = [records[i][key] for i in groups for key in KEYS]
    labels = np.tile(np.arange(3, dtype=np.int32), len(groups))
    return texts, labels


def final_metrics(fold, labels, decisions):
    """Compute macro-F1 for the final predictions on the validation groups."""
    if fold != "validation" or "final" not in decisions:
        return {}
    pred = decisions["final"]
    matrix = np.bincount(labels * 3 + pred, minlength=9).reshape(3, 3)
    denom = matrix.sum(axis=0) + matrix.sum(axis=1)
    score = 2 * np.diag(matrix) / np.maximum(denom, 1)
    return {
        "final": dict(
            macro_f1=float(score.mean()),
            confusion=matrix.tolist(),
            right=int(matrix.trace()),
        )
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-json", type=Path, required=True)
    p.add_argument("--weights", type=Path, help="Local LACE model directory.")
    p.add_argument("--base-model", type=Path)
    p.add_argument(
        "--fold",
        choices=["all", "validation"],
        default="validation",
        help="Count rule triggers on every training text or score the validation split.",
    )
    p.add_argument(
        "--routing-only",
        action="store_true",
        help="Count low-affinity texts on CPU using the published centroids.",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or a.output.is_symlink():
        p.error("Choose a new output path.")
    if a.base_model:
        os.environ["BASE_MODEL"] = str(a.base_model)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    from detector.artifacts import (
        PROFILE_SHA256,
        Snapshot,
        bundled_weights,
        profile,
        verify,
    )
    from detector.routing import affinity
    from detector.tokenization import Documents, text_rows, tokenizer

    texts, labels = read_split(a.train_json.expanduser(), a.fold)
    weights = a.weights.expanduser() if a.weights else bundled_weights()
    if a.routing_only:
        filename = "routing/centroids.safetensors"
        centroids = weights / filename
        verify(
            centroids, profile()["files"][filename], "Check the LACE model directory."
        )
    else:
        snapshot = Snapshot.open(weights)

    # Validation used the same 1,482-token text view as the original held-out split.
    if a.fold == "validation":
        texts = list(text_rows(texts, tokenizer()))
    if a.routing_only:
        masks = {
            "unfamiliar": affinity(Documents.from_text(texts, tokenizer()), centroids)
            < 1.0
        }
        stages = {}
    else:
        from detector.pipeline import classify

        masks, stages = classify(texts, snapshot, diagnostics=True)
    report = dict(
        fold=a.fold,
        train_sha256=TRAIN_SHA256,
        profile_sha256=PROFILE_SHA256,
        groups=len(texts) // 3,
        n=len(labels),
        by_truth=np.bincount(labels).tolist(),
        counts={k: int(v.sum()) for k, v in masks.items()},
        trigger_by_truth={
            k: np.bincount(labels[v], minlength=3).tolist() for k, v in masks.items()
        },
        stages=final_metrics(a.fold, labels, stages),
    )
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(a.fold, report["counts"], report["stages"].get("final", ""))


if __name__ == "__main__":
    main()
