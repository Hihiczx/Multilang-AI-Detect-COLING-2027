"""Offline three-way text detection with five fine-tuned Qwen classifiers."""

import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model",
        type=Path,
        help="Local Qwen3.5-0.8B directory. Defaults to BASE_MODEL.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Directory containing profile.json and the five checkpoints.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify artifacts without using the GPU or reading inputs.",
    )
    parser.add_argument(
        "--phase2",
        action="store_true",
        help="Verify the official test file and output name.",
    )
    parser.add_argument(
        "--input", type=Path, help="JSON array or JSON Lines with id and text."
    )
    parser.add_argument("--output", type=Path, help="New .json or .jsonl file.")
    a = parser.parse_args()
    if a.base_model:
        os.environ["BASE_MODEL"] = str(a.base_model)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    from detector import io
    from detector.artifacts import Snapshot, bundled_weights, sha

    if a.check:
        if a.input or a.output or a.phase2:
            parser.error("--check accepts only model and weight paths.")
    else:
        if not a.input or not a.output:
            parser.error("Provide --input and --output, or use --check.")
        if a.output.exists() or a.output.is_symlink():
            parser.error(
                "Choose a new output file. Existing files are never overwritten."
            )
        if a.phase2 and a.output.name != "prediction.json":
            parser.error("--phase2 requires an output named prediction.json.")
        if a.output.suffix.lower() not in {".json", ".jsonl"}:
            parser.error("Use .json or .jsonl for the output.")
        rows = io.read(a.input, strict=a.phase2)
    try:
        snapshot = Snapshot.open(a.weights or bundled_weights())
    except ValueError as exc:
        parser.error(str(exc))
    if a.check:
        print(
            "Verified Qwen3.5-0.8B, all five LACE checkpoints, the tokenizer and routing centroids."
        )
        return
    from detector.pipeline import classify

    labels = classify([row["text"] for row in rows], snapshot)
    io.save(rows, labels, a.output)
    print(f"Checked {len(rows)} records. SHA-256 {sha(a.output)}", file=sys.stderr)


if __name__ == "__main__":
    main()
