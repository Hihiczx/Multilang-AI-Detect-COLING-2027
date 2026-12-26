"""Check validation membership and rule reports without loading a language model."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import audit
from detector import artifacts, tokenization


class AuditTests(unittest.TestCase):
    def test_validation_indices(self):
        indices = json.loads(audit.VALIDATION.read_bytes())
        self.assertEqual(len(indices), 600)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertTrue(all(type(i) is int and 0 <= i < 19200 for i in indices))

    def test_official_file_and_split_membership(self):
        records = [
            {k: str(i) + "-" + str(j) for j, k in enumerate(audit.KEYS)}
            for i in range(601)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "samples.json"
            p.write_text(json.dumps(records))
            groups = Path(tmp) / "indices.json"
            groups.write_text(json.dumps(list(range(1, 601))))
            with (
                patch.object(audit, "VALIDATION", groups),
                patch.object(
                    audit, "TRAIN_SHA256", hashlib.sha256(p.read_bytes()).hexdigest()
                ),
            ):
                texts, labels = audit.read_split(p, "validation")
                self.assertEqual(texts[:3], ["1-0", "1-1", "1-2"])
                self.assertEqual(texts[-1], "600-2")
                np.testing.assert_array_equal(labels, np.tile([0, 1, 2], 600))
                whole, _ = audit.read_split(p, "all")
                self.assertEqual(len(whole), 1803)
                self.assertEqual(whole[3:], texts)
                groups.write_text(json.dumps([2] * 600))
                with self.assertRaises(ValueError):
                    audit.read_split(p, "validation")
                p.write_text("[]")
                with self.assertRaises(ValueError):
                    audit.read_split(p, "all")

    def test_only_validation_has_performance_metrics(self):
        labels = np.array([0, 1, 2, 2])
        decisions = {"generation": labels, "final": np.array([0, 1, 2, 0])}
        self.assertEqual(audit.final_metrics("all", labels, decisions), {})
        self.assertEqual(audit.final_metrics("validation", labels, {}), {})
        scores = audit.final_metrics("validation", labels, decisions)
        self.assertEqual(set(scores), {"final"})
        self.assertEqual(scores["final"]["right"], 3)
        self.assertEqual(
            scores["final"]["confusion"], [[1, 0, 0], [0, 1, 0], [1, 0, 1]]
        )
        self.assertAlmostEqual(scores["final"]["macro_f1"], 7 / 9)

    def test_profile_file_set(self):
        spec = artifacts.profile()
        self.assertEqual(spec["name"], "LACE")
        self.assertEqual(
            {k for k in spec["files"] if "/" not in k},
            {n + ".safetensors" for n in artifacts.CHECKPOINTS},
        )
        self.assertIn("routing/centroids.safetensors", spec["files"])
        self.assertIn("expansion_tokenizer/tokenizer.json", spec["files"])
        self.assertIn(artifacts.BASE_SHARD, spec["base_files"])
        for key in ("base_files", "files"):
            for name, digest in spec[key].items():
                self.assertFalse(Path(name).is_absolute())
                self.assertNotIn("..", Path(name).parts)
                self.assertRegex(digest, "^[0-9a-f]{64}$")

    def test_profile_mismatch_precedes_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Missing"):
                artifacts.Snapshot.open(root)
            for key in ("parameters", "base_files", "files"):
                with self.subTest(key=key):
                    spec = artifacts.profile()
                    spec[key] = {}
                    (root / "profile.json").write_text(json.dumps(spec))
                    with self.assertRaisesRegex(ValueError, "profile|hashes"):
                        artifacts.Snapshot.open(root)

    def test_passage_boundaries(self):
        class CharacterTokenizer:
            def encode_batch(self, texts, *, add_special_tokens):
                if add_special_tokens:
                    raise AssertionError("Expected unwrapped documents.")
                return [SimpleNamespace(ids=list(map(ord, s))) for s in texts]

            def decode(self, ids, *, skip_special_tokens):
                return "".join(map(chr, ids))

        tk = CharacterTokenizer()
        cap = tokenization.BODY
        original = [" α ", "文" * (cap + 4), "س"]
        shortened = list(tokenization.text_rows(original, tk))
        self.assertEqual(shortened, [original[0], "文" * cap, original[2]])
        docs = tokenization.Documents.from_text(original, tk)
        self.assertEqual(docs.length.tolist(), [3, cap, 1])
        self.assertEqual(docs[2].tolist(), [ord("س")])


if __name__ == "__main__":
    unittest.main()
