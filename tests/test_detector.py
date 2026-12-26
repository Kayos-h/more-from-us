import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.detector import Detector, sentence_risk  # noqa: E402

AI_TEXT = (ROOT / "examples" / "sample_ai.txt").read_text(encoding="utf-8")
HUMAN_TEXT = (ROOT / "examples" / "sample_human.txt").read_text(encoding="utf-8")


def fast_detector() -> Detector:
    return Detector(use_classifier=False, use_perplexity=False)


class TestDetector(unittest.TestCase):
    def test_ai_text_flagged(self):
        res = fast_detector().detect(AI_TEXT)
        self.assertGreaterEqual(res.ai_probability, 0.65)
        self.assertEqual(res.verdict, "ai")
        self.assertIsNone(res.signals["classifier"])
        self.assertIsNotNone(res.signals["stylometric"])

    def test_human_text_cleared(self):
        res = fast_detector().detect(HUMAN_TEXT)
        self.assertLessEqual(res.ai_probability, 0.35)
        self.assertEqual(res.verdict, "human")

    def test_sentence_scores_cover_sentences(self):
        res = fast_detector().detect(AI_TEXT)
        self.assertGreaterEqual(len(res.sentence_scores), 5)
        for s in res.sentence_scores:
            self.assertGreaterEqual(s.risk, 0.0)
            self.assertLessEqual(s.risk, 1.0)
        self.assertEqual([s.index for s in res.sentence_scores], list(range(len(res.sentence_scores))))

    def test_reasons_and_serialization(self):
        res = fast_detector().detect(AI_TEXT)
        self.assertTrue(res.reasons)
        d = res.to_dict()
        json.dumps(d)
        self.assertIn("ai_probability", d)
        self.assertIn("sentence_scores", d)

    def test_risk_matches_detect(self):
        det = fast_detector()
        self.assertEqual(det.risk(AI_TEXT), det.detect(AI_TEXT).ai_probability)

    def test_sentence_risk_ordering(self):
        ai_like, reasons = sentence_risk("Furthermore, it is important to note that this is pivotal.")
        human_like, _ = sentence_risk("But honestly, it's just sort of a mess, you know?")
        self.assertGreater(ai_like, human_like)
        self.assertTrue(reasons)

    def test_verdict_thresholds_custom(self):
        det = Detector(use_classifier=False, use_perplexity=False, threshold_ai=0.99, threshold_human=0.0)
        self.assertEqual(det.detect(AI_TEXT).verdict, "mixed")


if __name__ == "__main__":
    unittest.main()
