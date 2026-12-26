import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.humanizer.extractive import (  # noqa: E402
    ExtractiveHumanizer,
    load_corpus,
)

CORPUS = [
    {"text": "Parks give city residents shade on hot days. Green spaces help cool neighbourhoods. "
             "Children play in parks and older people walk there.", "source": "test-corpus"},
    {"text": "Morning is the period between sunrise and noon. Many people drink coffee in the morning.",
     "source": "test-corpus"},
]


class TestExtractive(unittest.TestCase):
    def test_self_match_replaces_everything(self):
        ex = ExtractiveHumanizer(CORPUS)
        src = "Parks give city residents shade on hot days."
        res = ex.rewrite(src)
        self.assertEqual(res.coverage, 1.0)
        self.assertEqual(len(res.replacements), 1)
        self.assertEqual(res.replacements[0]["selected"], src)
        self.assertEqual(res.orig_char_share, 0.0)
        self.assertEqual(res.corpus_size, len(ex.sentences))
        self.assertGreaterEqual(res.corpus_size, 5)
        json.dumps(res.to_dict())

    def test_partial_coverage_and_cap(self):
        ex = ExtractiveHumanizer(CORPUS, max_orig_share=0.10)
        src = (
            "Parks give city residents shade on hot days. "
            "Quantum computers use qubits that can be zero and one at once."
        )
        res = ex.rewrite(src)
        self.assertGreaterEqual(res.coverage, 0.5)
        self.assertEqual(res.kept_original, [])
        # an existing replacement means the uncovered original is dropped to respect the cap
        self.assertEqual(len(res.dropped_original), 1)
        self.assertIn("Quantum computers", res.dropped_original[0])
        self.assertNotIn("Quantum", res.text)
        self.assertLessEqual(res.orig_char_share, 0.10)
        self.assertIn("shade", res.text)

    def test_cap_not_enforced_without_replacements(self):
        ex = ExtractiveHumanizer(CORPUS, max_orig_share=0.10)
        src = "Quantum entanglement links particles across long distances."
        res = ex.rewrite(src)
        self.assertEqual(res.coverage, 0.0)
        self.assertEqual(res.text, src)
        self.assertEqual(res.orig_char_share, 1.0)
        self.assertIn("nothing was replaced", res.note)

    def test_corpus_loader_jsonl_and_folder(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c.jsonl"
            p.write_text(
                json.dumps({"text": "First human sentence here.", "source": "a"}) + "\n"
                + json.dumps({"not_text": "ignored"}) + "\n"
                + "not json\n",
                encoding="utf-8",
            )
            rows = load_corpus(p)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["source"], "a")
            d = Path(td) / "docs"
            d.mkdir()
            (d / "one.txt").write_text("Hello human text.", encoding="utf-8")
            rows2 = load_corpus(d)
            self.assertEqual(rows2[0]["source"], "one.txt")

    def test_empty_text_raises(self):
        ex = ExtractiveHumanizer(CORPUS)
        with self.assertRaises(ValueError):
            ex.rewrite("   ")

    def test_selector_json_is_valid(self):
        sel = json.loads((ROOT / "veritas" / "humanizer" / "selector.json").read_text(encoding="utf-8"))
        self.assertIn("weights", sel)
        self.assertIn("bias", sel)
        for f in ("cosine", "jaccard", "len_fit"):
            self.assertIn(f, sel["weights"])


class TestCriticFixes(unittest.TestCase):
    def test_cap_half_is_respected(self):
        ex = ExtractiveHumanizer(CORPUS, max_orig_share=0.5)
        res = ex.rewrite("Parks give city residents shade on hot days. "
                         "Quantum entanglement links particles across long distances.")
        self.assertLessEqual(res.orig_char_share, 0.5)
        self.assertNotIn("Quantum", res.text)
        self.assertEqual(len(res.dropped_original), 1)

    def test_duplicate_originals_dropped_by_position(self):
        ex = ExtractiveHumanizer(CORPUS, max_orig_share=0.15)
        res = ex.rewrite("Parks give city residents shade on hot days. Zebra. Zebra.")
        # only one of the two identical kept sentences is needed to meet the budget
        self.assertEqual(len(res.dropped_original), 1)
        self.assertIn("Zebra.", res.text)
        self.assertLessEqual(res.orig_char_share, 0.15)

    def test_guards_applied_before_argmax(self):
        class Ex(ExtractiveHumanizer):
            def features(self, st, ct, ss, cs):
                if "zzz" in cs:
                    return [0.2, 0.1, 0.9]     # would fail min_jaccard / min_cosine
                return [0.5, 0.5, 0.9]
            def _score(self, f):
                return 0.99 if f[1] < 0.4 else 0.7   # higher score on the BAD one

        corpus = [{"text": "Alpha beta gamma delta omega. Alpha beta zzz yyy xxx www.", "source": "t"}]
        ex = Ex(corpus, min_score=0.40, min_jaccard=0.30, min_cosine=0.30)
        res = ex.rewrite("Alpha beta gamma delta.")
        self.assertEqual(res.coverage, 1.0)
        self.assertIn("omega", res.replacements[0]["selected"])

    def test_max_orig_share_validation(self):
        with self.assertRaises(ValueError):
            ExtractiveHumanizer(CORPUS, max_orig_share=1.5)
        with self.assertRaises(ValueError):
            ExtractiveHumanizer(CORPUS, max_orig_share=-0.1)


if __name__ == "__main__":
    unittest.main()
