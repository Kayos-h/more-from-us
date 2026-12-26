import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["VERITAS_USE_EMBEDDINGS"] = "0"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.bench.runner import (  # noqa: E402
    accuracy_at,
    auroc,
    load_dataset,
    run_bench,
    tpr_at_fpr,
)
from veritas.detector import Detector  # noqa: E402
from veritas.humanizer import Humanizer  # noqa: E402
from veritas.providers import MockProvider  # noqa: E402

DEV = ROOT / "bench" / "data" / "dev.jsonl"


def fast_detector() -> Detector:
    return Detector(use_classifier=False, use_perplexity=False)


class TestMetrics(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(auroc([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2]), 1.0)
        self.assertEqual(auroc([1, 0, 1, 0], [0.1, 0.9, 0.2, 0.8]), 0.0)
        self.assertEqual(auroc([1, 0], [0.5, 0.5]), 0.5)
        self.assertIsNone(auroc([1, 1], [0.5, 0.5]))

    def test_tpr_at_fpr(self):
        y = [1, 1, 1, 0, 0]
        s = [0.9, 0.6, 0.3, 0.8, 0.1]
        # FPR is 0 or 0.5 only: at the 1% target the only admissible threshold is 0.9 (TPR 1/3).
        self.assertAlmostEqual(tpr_at_fpr(y, s, 0.01), 1 / 3, places=4)
        self.assertAlmostEqual(tpr_at_fpr(y, s, 0.5), 1.0, places=4)
        self.assertIsNone(tpr_at_fpr([0, 0], [0.1, 0.2]))

    def test_accuracy(self):
        self.assertEqual(accuracy_at([1, 0, 1, 0], [0.9, 0.1, 0.6, 0.4]), 1.0)
        self.assertEqual(accuracy_at([1, 0], [0.1, 0.9]), 0.0)


class TestDatasetAndBench(unittest.TestCase):
    def test_load_dev_dataset(self):
        rows = load_dataset(DEV)
        self.assertEqual(len(rows), 10)
        self.assertEqual(sum(1 for r in rows if r["label"] == "ai"), 5)
        self.assertEqual(sum(1 for r in rows if r["label"] == "human"), 5)
        for r in rows:
            self.assertIn("text", r)
            self.assertIn("id", r)

    def test_load_rejects_bad_rows(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.jsonl"
            p.write_text('{"text": "x", "label": "maybe"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(p)
            p.write_text("{not json}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(p)
            p.write_text("\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(p)

    def test_run_bench_detector_only(self):
        report = run_bench(DEV, detector=fast_detector())
        det = report["detector"]
        self.assertEqual(det["n"], 10)
        self.assertIn("auroc", det)
        self.assertIn("tpr_at_fpr_1pct", det)
        self.assertNotIn("humanizer", report)

    def test_run_bench_with_mock_humanizer(self):
        h = Humanizer(MockProvider(), candidates=1, max_iterations=0)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            report = run_bench(DEV, humanizer=h, limit=2, out=out, detector=fast_detector())
            self.assertTrue(out.is_file())
        hum = report["humanizer"]
        self.assertEqual(hum["n"], 2)
        self.assertIn("mean_score_gain", hum)
        self.assertIn("pass_rate_detector", hum)
        self.assertIn("fact_preservation_rate", hum)
        self.assertEqual(len(hum["per_doc"]), 2)
        self.assertGreaterEqual(hum["mean_score_gain"], 0.0)


if __name__ == "__main__":
    unittest.main()
