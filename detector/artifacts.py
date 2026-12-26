"""Resolve local weight files and verify the frozen inference configuration."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    Path(os.environ.get("BASE_MODEL") or Path.home() / "checkpoints/Qwen/Qwen3.5-0.8B")
    .expanduser()
    .resolve()
)
BASE_SHARD = "model.safetensors-00001-of-00001.safetensors"
PROFILE_SHA256 = "a4e3e3ebbcdd00355513df61566b86493e0245ffdb3ad55b3c6010b4bd665ec5"
CHECKPOINTS = {
    "expansion_sft": "Expansion-Augmented Classifier",
    "multistage": "Multi-Stage Classifier",
    "provenance": "Provenance Classifier",
    "alignment": "Edit Alignment Classifier",
    "revision": "Revision Verifier",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, expected: str, hint: str) -> None:
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"Missing or altered artifact {path}. {hint}")


def bundled_weights() -> Path:
    if os.getenv("WEIGHTS"):
        return Path(os.environ["WEIGHTS"]).expanduser()
    return ROOT / "weights"


def profile():
    path = ROOT / "configs/profile.json"
    verify(path, PROFILE_SHA256, "Restore the LACE inference profile.")
    return json.loads(path.read_bytes())


@dataclass(frozen=True)
class Calibration:
    """Scales, mixing weights and the rewrite threshold for the two decisions."""

    alignment_scale: float
    delta: float
    revision_scale: float
    revision_share: float
    rewrite_threshold: float
    provenance: dict

    @classmethod
    def from_profile(cls, cfg):
        return cls(**cfg)


@dataclass(frozen=True)
class Snapshot:
    directory: Path
    parameters: Calibration

    @property
    def centroids(self):
        return self.directory / "routing/centroids.safetensors"

    @property
    def tokenizer_dir(self):
        return self.directory / "expansion_tokenizer"

    def weights(self, branch):
        if branch not in CHECKPOINTS:
            raise KeyError(branch)
        return self.directory / f"{branch}.safetensors"

    @classmethod
    def open(cls, folder):
        folder = Path(folder).expanduser().resolve()
        source = folder / "profile.json"
        spec = profile()
        if not source.is_file():
            raise ValueError(
                f"Missing {source}. Set WEIGHTS to the LACE model directory."
            )
        saved = json.loads(source.read_bytes())
        if not isinstance(saved, dict) or any(
            saved.get(key) != spec[key] for key in ("base", "parameters", "files")
        ):
            raise ValueError(f"{source} does not match the LACE inference profile.")
        base_files = saved.get("base_files")
        if (
            not isinstance(base_files, dict)
            or not spec["base_files"].items() <= base_files.items()
        ):
            raise ValueError(f"Unexpected base model hashes in {source}.")
        for key, digest in spec["base_files"].items():
            verify(
                BASE / key,
                digest,
                "Set BASE_MODEL to the matching local Qwen/Qwen3.5-0.8B directory.",
            )
        snapshot = cls(folder, Calibration.from_profile(spec["parameters"]))
        for name, digest in spec["files"].items():
            verify(folder / name, digest, "Check the downloaded LACE model files.")
        return snapshot
