"""A binary decision about generation followed by a human-versus-refined decision.

The four classifiers score the same document independently. The verifier and
the genre question run only where their results can change that decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from detector.tokenization import Documents, tokenizer

from . import routing
from .artifacts import Snapshot
from .models import alignment, expansion_sft, genre, multistage, provenance, revision
from .models.batches import clear


@dataclass
class Generation:
    familiar: np.ndarray
    generated: np.ndarray
    rewrite: np.ndarray
    draft_margin: np.ndarray
    prior: np.ndarray
    mean_predicts_generation: np.ndarray


def generation_stage(edit, expanded, staged, source, affinity, cfg):
    """Select the voters and apply the independent rewrite criterion."""
    familiar = affinity >= 1.0
    prior = cfg.delta * np.clip(1.0 - affinity, 0.0, 1.0)

    def adjust(logits):
        result = logits.copy()
        result[:, 0] += prior
        return result

    a = adjust(alignment.combine(edit, cfg.alignment_scale))
    e = adjust(expanded)
    m = adjust(multistage.collapse(staged))
    p = adjust(provenance.combine(source, cfg.provenance))
    # Keep the operation order of the inference run, including float32 additions.
    three = (e + m + p) / 3
    four = (a + e + m + p) / 4
    primary = np.where(familiar[:, None], three, four)
    cutoff = np.where(familiar, cfg.rewrite_threshold, 0.0)
    rewrite = provenance.margin(source, [14]) > cutoff
    vote = primary.argmax(1) == 1
    return Generation(
        familiar, vote | rewrite, rewrite, four[:, 2] - four[:, 0], prior, vote
    )


def revision_stage(stage, raw, cfg):
    """Compare the two remaining labels. The verifier observes the text twice."""
    binary = revision.collapse(raw) * cfg.revision_scale - stage.prior
    share = cfg.revision_share
    gap = (1.0 - share) * stage.draft_margin + share * binary
    ask = (~stage.generated) & stage.familiar & (gap > 0) & (gap <= cfg.delta)
    return gap, ask


def decide(stage, gap, ask, literary, cfg):
    correction = cfg.delta * ask * literary
    return np.where(stage.generated, 1, np.where(gap > correction, 2, 0)).astype(
        np.int32
    )


def classify(texts: list[str], snapshot: Snapshot, *, diagnostics=False):
    """Return labels in input order. Optionally return per-document decisions for the rule audit."""
    if not texts:
        raise ValueError("At least one passage is required.")
    cfg = snapshot.parameters
    tk = tokenizer()
    docs = Documents.from_text(texts, tk)
    affinity = routing.affinity(docs, snapshot.centroids)
    index = np.arange(len(docs))

    def run(branch, network, forward, rows):
        model = network.restore(snapshot.weights(branch)).cuda().eval()
        result = forward(model, docs, rows, tk)
        del model
        clear()
        return result

    edit = run("alignment", alignment.AlignmentClassifier, alignment.forward, index)
    expanded = expansion_sft.forward(texts, snapshot)
    staged = run(
        "multistage", multistage.MultiStageClassifier, multistage.forward, index
    )
    source = run(
        "provenance", provenance.ProvenanceClassifier, provenance.forward, index
    )
    if not all(
        np.isfinite(x).all() for x in (affinity, edit, expanded, staged, source)
    ):
        raise ValueError("Non-finite classifier output.")
    stage = generation_stage(edit, expanded, staged, source, affinity, cfg)
    rows = np.flatnonzero(~stage.generated)
    verified = np.zeros((len(docs), 2), np.float32)
    if len(rows):
        verified[rows] = run(
            "revision", revision.RevisionVerifier, revision.forward, rows
        )
    gap, ask = revision_stage(stage, verified, cfg)
    literary = genre.literary(docs, np.flatnonzero(ask))
    if not np.isfinite(gap).all() or not np.isfinite(literary).all():
        raise ValueError("Non-finite revision score.")
    labels = decide(stage, gap, ask, literary, cfg)
    if not diagnostics:
        return labels

    before = np.where(stage.generated, 1, np.where(stage.draft_margin > 0, 2, 0))
    reviewed = np.where(stage.generated, 1, np.where(gap > 0, 2, 0))
    masks = {
        "unfamiliar": ~stage.familiar,
        "rewrite": stage.rewrite,
        "rewrite_changed": stage.generated != stage.mean_predicts_generation,
        "verifier_queried": ~stage.generated,
        "verifier_changed": before != reviewed,
        "genre_queried": ask,
        "genre_changed": labels != reviewed,
    }
    return masks, {"generation": before, "revision": reviewed, "final": labels}
