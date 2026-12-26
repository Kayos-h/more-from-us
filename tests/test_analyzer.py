import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.analyzer import analyze, infer_voice, label_for  # noqa: E402
from veritas.analyzer.metrics import analyze_metrics  # noqa: E402

AI_TEXT = (ROOT / "examples" / "sample_ai.txt").read_text(encoding="utf-8")
HUMAN_TEXT = (ROOT / "examples" / "sample_human.txt").read_text(encoding="utf-8")


class TestMetrics(unittest.TestCase):
    def test_contractions(self):
        m = analyze_metrics("I don't know. It's fine. That's okay.")
        self.assertEqual(m["contraction_count"], 3)
        self.assertGreater(m["contraction_rate"], 0.9)

    def test_connectives(self):
        m = analyze_metrics("Furthermore, alpha beta. Moreover, gamma delta. Additionally, epsilon zeta.")
        self.assertGreaterEqual(m["connective_count"], 3)
        self.assertGreater(m["connective_density"], 0.0)

    def test_ai_tell_overlap_counted_once(self):
        m = analyze_metrics("This stands as a testament to teamwork and careful planning.")
        # 'stands as a testament' (3.0) should win over 'a testament to' (2.5) / 'testament to' (1.5)
        self.assertEqual(m["ai_tell_weighted"], 3.0)
        self.assertEqual(m["ai_tell_hits"][0]["phrase"], "stands as a testament")

    def test_fragments_and_starters(self):
        m = analyze_metrics("Yeah. But I stayed home. And it was fine. So we left.")
        self.assertGreaterEqual(m["fragment_count"], 1)
        self.assertGreaterEqual(m["initial_conjunction_count"], 2)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            analyze_metrics("")


class TestScore(unittest.TestCase):
    def test_ai_sample_scores_low(self):
        a = analyze(AI_TEXT)
        self.assertLess(a.score, 45.0)
        self.assertEqual(a.label, "Strongly AI-like")
        codes = {d.code for d in a.defects}
        self.assertIn("AI_TELLS", codes)
        self.assertIn("CONNECTIVES", codes)
        self.assertIn("CONTRACTIONS", codes)

    def test_human_sample_scores_high(self):
        a = analyze(HUMAN_TEXT)
        self.assertGreater(a.score, 75.0)
        self.assertEqual(a.label, "Reads human-like")

    def test_human_beats_ai(self):
        self.assertGreater(analyze(HUMAN_TEXT).score, analyze(AI_TEXT).score + 30)

    def test_voice_inference(self):
        self.assertEqual(infer_voice(AI_TEXT), "professional_blog")
        self.assertEqual(infer_voice(HUMAN_TEXT), "casual_student")
        academic = (
            "The study examined the hypothesis using a methodology drawn from prior empirical "
            "research. Participants completed surveys, and the statistical analysis of the "
            "dataset indicated significant findings across the variables we measured."
        )
        self.assertEqual(infer_voice(academic), "academic_clean")

    def test_explicit_voice_and_validation(self):
        a = analyze(AI_TEXT, voice="casual_student")
        self.assertEqual(a.voice, "casual_student")
        with self.assertRaises(ValueError):
            analyze(AI_TEXT, voice="pirate")
        with self.assertRaises(ValueError):
            analyze("   ")

    def test_labels(self):
        self.assertEqual(label_for(90), "Reads human-like")
        self.assertEqual(label_for(70), "Mostly human-like")
        self.assertEqual(label_for(50), "Mixed signals")
        self.assertEqual(label_for(10), "Strongly AI-like")

    def test_to_dict_json_serializable(self):
        d = analyze(AI_TEXT).to_dict()
        s = json.dumps(d)
        self.assertIn("score", s)
        self.assertEqual(len(d["subscores"]), 9)


if __name__ == "__main__":
    unittest.main()
