"""Portable CPU tests for the input protocol, model identity and decision rules."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from detector import io, pipeline
from detector.artifacts import CHECKPOINTS, PROFILE_SHA256, ROOT, Calibration, sha
from detector.routing import relative


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "configs/profile.json"
        cls.cfg = Calibration.from_profile(json.loads(path.read_bytes())["parameters"])

    def test_identity(self):
        path = ROOT / "configs/profile.json"
        self.assertEqual(sha(path), PROFILE_SHA256)
        self.assertEqual(CHECKPOINTS["expansion_sft"], "Expansion-Augmented Classifier")
        self.assertEqual(len(CHECKPOINTS), 5)

    def test_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "in.json"
            q = Path(folder) / "out.json"
            rows = [dict(id="3", text="η"), dict(id="1", text="اختبار")]
            p.write_text(json.dumps(rows))
            self.assertEqual(io.read(p), rows)
            io.save(rows, [2, 0], q)
            self.assertEqual(
                json.loads(q.read_bytes()),
                [dict(id="3", label=2), dict(id="1", label=0)],
            )
            with self.assertRaises(FileExistsError):
                io.save(rows, [1, 0], q)
            with self.assertRaises(ValueError):
                io.read(p, strict=True)
            for case in [
                [],
                rows + rows,
                [dict(id="1", text=" ")],
                [{**rows[0], "label": 0}],
            ]:
                p.write_text(json.dumps(case))
                with self.assertRaises(ValueError):
                    io.read(p)
            with self.assertRaises(ValueError):
                io.check([dict(id="3", label=False)], rows[:1])

    def test_document_independence(self):
        rng = np.random.default_rng(9)
        n = 49
        raw = [rng.standard_normal((n, k)).astype("float32") for k in (10, 3, 21, 36)]
        affinity = rng.uniform(0.0, 1.5, n)
        edits = rng.standard_normal((n, 2)).astype("float32")
        genre = rng.uniform(0.0, 1.0, n).astype("float32")

        def run(index):
            start = pipeline.generation_stage(
                *(x[index] for x in raw), affinity[index], self.cfg
            )
            gap, ask = pipeline.revision_stage(start, edits[index], self.cfg)
            out = pipeline.decide(start, gap, ask, genre[index], self.cfg)
            self.assertTrue((out[start.generated] == 1).all())
            self.assertFalse(ask[~start.familiar].any())
            self.assertFalse(ask[start.generated].any())
            return out

        original = run(np.arange(n))
        permutation = rng.permutation(n)
        np.testing.assert_array_equal(original[permutation], run(permutation))
        np.testing.assert_array_equal(
            original, np.concatenate([run([i]) for i in range(n)])
        )

    def test_boundary_and_order(self):
        stage = pipeline.Generation(
            np.array([True, True, True, False]),
            np.array([True, False, False, False]),
            np.zeros(4, bool),
            np.array([1.0, 0.25, -0.25, 0.25]),
            np.zeros(4),
            np.zeros(4, bool),
        )
        gap, ask = pipeline.revision_stage(stage, np.zeros((4, 2)), self.cfg)
        self.assertEqual(ask.tolist(), [False, True, False, False])
        self.assertEqual(
            pipeline.decide(stage, gap, ask, np.ones(4), self.cfg).tolist(),
            [1, 0, 0, 2],
        )

    def test_affinity(self):
        sims = np.array([[0.0, 0.12, 0.19], [0.12, 0.6, 0.84]])
        lens = np.array([60, 360])
        separate = np.array(
            [relative(x[None], np.array([n]))[0] for x, n in zip(sims, lens)]
        )
        np.testing.assert_array_equal(relative(sims, lens), separate)

    def test_rewrite_gate(self):
        arrays = [np.zeros((2, k), np.float32) for k in (10, 3, 21, 36)]
        arrays[1][:, 0] = 100
        arrays[-1][:, 6 + 14] = arrays[-1][:, 21 + 14] = np.log(14) - 0.5
        stage = pipeline.generation_stage(*arrays, np.array([1.0, 0.8]), self.cfg)
        self.assertEqual(stage.mean_predicts_generation.tolist(), [False, False])
        self.assertEqual(stage.rewrite.tolist(), [True, False])
        self.assertEqual(stage.generated.tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
