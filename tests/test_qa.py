import os
import sys
import unittest
from pathlib import Path

os.environ["VERITAS_USE_EMBEDDINGS"] = "0"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.humanizer.qa import check_qa, meaning_similarity  # noqa: E402

ORIG = (
    "The team shipped 12,000 units in 2020, mostly to schools in Berlin. "
    "Teachers said the device was easy to set up and cheap to repair."
)


class TestQA(unittest.TestCase):
    def test_identical_passes(self):
        qa = check_qa(ORIG, ORIG)
        self.assertTrue(qa.ok)
        self.assertAlmostEqual(qa.similarity, 1.0, places=2)
        self.assertEqual(qa.missing, [])
        self.assertAlmostEqual(qa.length_ratio, 1.0, places=2)
        self.assertEqual(qa.penalty, 0.0)

    def test_paraphrase_passes(self):
        rewrite = (
            "In 2020 the team shipped 12,000 units, mostly to Berlin schools. "
            "Teachers called the device easy to set up and cheap to repair."
        )
        qa = check_qa(ORIG, rewrite)
        self.assertTrue(qa.ok, qa.issues)
        self.assertGreater(qa.similarity, 0.6)

    def test_missing_fact_fails(self):
        rewrite = (
            "The team shipped units in 2020, mostly to schools in Berlin. "
            "Teachers said the device was easy to set up and cheap to repair."
        )
        qa = check_qa(ORIG, rewrite)
        self.assertFalse(qa.ok)
        self.assertLessEqual(qa.penalty, -25.0)
        self.assertTrue(any(m["item"] == "12,000" for m in qa.missing))

    def test_unrelated_text_rejected(self):
        qa = check_qa(
            ORIG,
            "Apples are tasty fruit that grow on trees in temperate climates around the world.",
        )
        self.assertFalse(qa.ok)
        self.assertLess(qa.similarity, 0.4)
        self.assertLess(qa.penalty, -25.0)

    def test_length_ratio_guard(self):
        qa = check_qa(ORIG, ORIG + " " + "Extra words added here. " * 12)
        self.assertFalse(qa.ok)
        self.assertTrue(any("length ratio" in i for i in qa.issues))

    def test_empty_rewrite(self):
        qa = check_qa(ORIG, "   ")
        self.assertFalse(qa.ok)
        self.assertEqual(qa.penalty, -60.0)

    def test_similarity_ordering(self):
        close = meaning_similarity(ORIG, ORIG)
        far = meaning_similarity(ORIG, "Quantum chromodynamics describes gluon interactions.")
        self.assertGreater(close, far)

    def test_to_dict(self):
        d = check_qa(ORIG, ORIG).to_dict()
        self.assertIn("similarity", d)
        self.assertIn("issues", d)


if __name__ == "__main__":
    unittest.main()
