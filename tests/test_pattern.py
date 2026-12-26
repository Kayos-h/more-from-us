import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.humanizer.pattern import (  # noqa: E402
    CLF_PATH,
    PATTERN_PATH,
    HumanLikenessClassifier,
    HumanPatternModel,
    WordChoiceHumanizer,
)

DATA = {
    "unigrams": {"they": 100, "begin": 50, "start": 60, "work": 100, "ideas": 40, "here": 30},
    "bigrams": {"they begin": 1, "begin work": 1, "they start": 30, "start work": 30},
    "vocab_size": 6,
    "total": 380,
}


class _StubClf:
    def p_human(self, text):
        return 0.5


class TestPattern(unittest.TestCase):
    def test_logprob_prefers_attested_bigram(self):
        m = HumanPatternModel(data=DATA)
        lp_start = m.logprob(["they", "start", "work"])
        lp_begin = m.logprob(["they", "begin", "work"])
        self.assertGreater(lp_start, lp_begin)

    def test_improve_selects_attested_synonym(self):
        m = HumanPatternModel(data=DATA)
        out = m.improve("They begin work.")
        self.assertEqual(out["text"], "They start work.")
        self.assertEqual(out["edits"][0]["from"], "begin")
        self.assertEqual(out["edits"][0]["to"], "start")
        self.assertGreater(out["logprob_after"], out["logprob_before"])

    def test_no_change_when_candidate_unattested(self):
        data = dict(DATA)
        data["bigrams"] = {"they begin": 1, "begin work": 1}  # no "they start" / "start work"
        m = HumanPatternModel(data=data)
        out = m.improve("They begin work.")
        self.assertEqual(out["text"], "They begin work.")
        self.assertEqual(out["edits"], [])

    def test_word_choice_humanizer_text(self):
        h = WordChoiceHumanizer(pattern=HumanPatternModel(data=DATA), classifier=_StubClf())
        r = h.improve_text("They begin work. Nothing changes in this short sentence here.")
        self.assertGreaterEqual(r["changed_sentences"], 1)
        self.assertIn("start", r["text"])
        self.assertEqual(r["edits"][0]["edits"][0]["to"], "start")

    def test_classifier_missing_file_returns_none(self):
        c = HumanLikenessClassifier(path=Path(tempfile.gettempdir()) / "does-not-exist.joblib")
        self.assertIsNone(c.p_human("some sentence"))

    def test_trained_artifacts_exist(self):
        self.assertTrue(PATTERN_PATH.is_file(), "run training/train_pattern_model.py")
        self.assertTrue(CLF_PATH.is_file(), "run training/train_pattern_model.py")
        m = HumanPatternModel()
        self.assertGreater(len(m.uni), 1000)
        self.assertGreater(len(m.bi), 1000)


class TestPatternCriticFixes(unittest.TestCase):
    def test_ai_tell_targets_blocked(self):
        data = {
            "unigrams": {"they": 100, "moreover": 50, "furthermore": 60, "besides": 50, "agree": 100},
            "bigrams": {"they furthermore": 30, "furthermore agree": 30, "they besides": 30,
                        "besides agree": 30, "they moreover": 1, "moreover agree": 1},
            "vocab_size": 5, "total": 360,
        }
        m = HumanPatternModel(data=data)
        out = m.improve("They moreover agree.")
        self.assertEqual(out["text"], "They moreover agree.")
        self.assertEqual(out["edits"], [])

    def test_improve_text_preserves_newlines(self):
        m = HumanPatternModel(data=DATA)
        h = WordChoiceHumanizer(pattern=m, classifier=_StubClf())
        r = h.improve_text("They begin work.\n\nThey begin work again.")
        self.assertIn("\n\n", r["text"])
        self.assertNotIn("begin", r["text"])
        self.assertEqual(r["changed_sentences"], 2)

    def test_uppercase_preserved(self):
        m = HumanPatternModel(data=DATA)
        out = m.improve("They BEGIN work.")
        self.assertEqual(out["text"], "They START work.")


if __name__ == "__main__":
    unittest.main()
