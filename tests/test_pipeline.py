import json
import os
import sys
import unittest
from pathlib import Path

os.environ["VERITAS_USE_EMBEDDINGS"] = "0"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.humanizer import (  # noqa: E402
    Humanizer,
    build_rewrite_messages,
    clean_output,
    extract_facts,
    get_voice,
    is_protected_block,
    missing_facts,
)
from veritas.providers import MockProvider, ProviderError  # noqa: E402

AI_TEXT = (ROOT / "examples" / "sample_ai.txt").read_text(encoding="utf-8")

FACT_BLOCK = (
    "In 2020, the company launched its flagship product and reviewers praised the design. "
    "Furthermore, it is important to note that the device sold 12,000 units in its first month. "
    "Moreover, this result was a testament to the team's careful planning and robust engineering."
)
GOOD_REWRITE = (
    "In 2020, the company launched its flagship product, and reviewers praised the design. "
    "The device sold 12,000 units in its first month — that's a real win. "
    "They planned carefully, and it shows."
)
BAD_REWRITE = (
    "In 2020, the company launched its flagship product, and reviewers praised the design. "
    "The device sold out fast. A real win — the team planned carefully and built it well."
)


class ScriptedProvider:
    name = "scripted"

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def generate(self, messages, *, temperature=0.9, max_tokens=1200, timeout=120.0):
        self.calls += 1
        return self.fn(messages)


class FailingProvider:
    name = "failing"

    def generate(self, messages, **kwargs):
        raise ProviderError("boom")


class TestHelpers(unittest.TestCase):
    def test_clean_output(self):
        self.assertEqual(clean_output("```\nHello there.\n```"), "Hello there.")
        self.assertEqual(clean_output('Here is the rewritten paragraph:\n\nHello there.'), "Hello there.")
        self.assertEqual(clean_output('"Hello there."'), "Hello there.")
        self.assertEqual(clean_output("  "), "")

    def test_is_protected_block(self):
        self.assertTrue(is_protected_block("# A Heading"))
        self.assertTrue(is_protected_block("- a list item with several words in it here"))
        self.assertTrue(is_protected_block("1. numbered item with many words here now"))
        self.assertTrue(is_protected_block("Too short to rewrite."))
        self.assertTrue(is_protected_block("A heading without a period:\n"))
        long_para = "This is a normal paragraph with enough words to be worth rewriting properly today."
        self.assertFalse(is_protected_block(long_para))

    def test_prompt_contains_key_parts(self):
        facts = extract_facts(FACT_BLOCK)
        msgs = build_rewrite_messages(
            FACT_BLOCK, voice=get_voice("professional_blog"), facts=facts
        )
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")
        self.assertIn("<<<", msgs[1]["content"])
        self.assertIn("12,000", msgs[1]["content"])
        self.assertIn("PRESERVE VERBATIM", msgs[1]["content"])
        self.assertIn("delve", msgs[0]["content"])


class TestPipeline(unittest.TestCase):
    def test_mock_humanize_improves_score_and_keeps_facts(self):
        h = Humanizer(MockProvider(), candidates=1, max_iterations=0)
        res = h.humanize(AI_TEXT)
        self.assertGreater(res.after.score, res.before.score)
        self.assertNotEqual(res.text, AI_TEXT)
        self.assertGreaterEqual(res.candidates_scored, 1)
        self.assertTrue(res.log)
        facts = extract_facts(AI_TEXT)
        self.assertEqual(missing_facts(facts, res.text), [])
        json.dumps(res.to_dict())

    def test_provider_failure_keeps_original(self):
        h = Humanizer(FailingProvider(), candidates=2, max_iterations=0)
        res = h.humanize(AI_TEXT)
        self.assertEqual(res.text, AI_TEXT)
        self.assertEqual(res.after.score, res.before.score)
        self.assertTrue(any("provider error" in line for line in res.log))

    def test_meaning_collapse_rejected(self):
        p = ScriptedProvider(lambda msgs: "Bananas are yellow fruit grown in tropical places worldwide.")
        h = Humanizer(p, candidates=1, max_iterations=0)
        res = h.humanize(AI_TEXT)
        self.assertEqual(res.text, AI_TEXT)

    def test_repair_call_restores_missing_fact(self):
        def fn(messages):
            return BAD_REWRITE if len(messages) == 2 else GOOD_REWRITE

        p = ScriptedProvider(fn)
        h = Humanizer(p, candidates=1, max_iterations=0, repair=True)
        out, _ = h._rewrite_block(FACT_BLOCK, get_voice("casual_student"), [])
        self.assertEqual(p.calls, 2)
        self.assertIsNotNone(out)
        self.assertIn("12,000", out)

    def test_unknown_voice_raises(self):
        with self.assertRaises(ValueError):
            Humanizer(MockProvider(), voice="pirate")


class _Sent:
    def __init__(self, i, text, risk):
        self.index = i
        self.text = text
        self.risk = risk
        self.reasons = []


class _Det:
    def __init__(self, prob, sents):
        self.ai_probability = prob
        self.sentence_scores = sents
        self.verdict = "ai" if prob >= 0.65 else ("human" if prob <= 0.35 else "mixed")
        self.signals = {}
        self.reasons = []


class MarkerDetector:
    """Flags text containing 'delve' or 'Furthermore' as high-risk (0.9), else 0.2."""

    def detect(self, text):
        low = text.lower()
        bad = "delve" in low or "furthermore" in low
        prob = 0.9 if bad else 0.2
        sents = []
        for i, s in enumerate([x for x in text.replace("\n", " ").split(". ") if x.strip()]):
            r = 0.8 if ("delve" in s.lower() or "furthermore" in s.lower()) else 0.2
            sents.append(_Sent(i, s, r))
        return _Det(prob, sents)


class TestDetectorInTheLoop(unittest.TestCase):
    SOLAR = (
        "Furthermore, it is important to note that solar panels convert sunlight into electricity. "
        "Moreover, they reduce bills and help the environment."
    )
    FIRST = (
        "Solar panels turn sunlight into electricity. They delve into cutting bills, too — "
        "and that's no small thing."
    )
    FINAL = (
        "Solar panels turn sunlight into electricity. They cut bills too — and that's no small thing."
    )

    def test_surgery_rewrites_flagged_paragraph(self):
        def fn(messages):
            last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            if "still read AI-generated" in last_user:
                return self.FINAL
            return self.FIRST

        h = Humanizer(
            ScriptedProvider(fn), candidates=1, max_iterations=0, target_score=72,
            detector=MarkerDetector(), risk_threshold=0.35, max_surgery_rounds=2,
        )
        res = h.humanize(self.SOLAR)
        self.assertEqual(res.detector_before, 0.9)
        self.assertEqual(res.detector_after, 0.2)
        self.assertNotIn("delve", res.text.lower())
        self.assertTrue(any("surgery round" in line for line in res.log))
        json.dumps(res.to_dict())

    def test_no_detector_leaves_fields_none(self):
        h = Humanizer(MockProvider(), candidates=1, max_iterations=0)
        res = h.humanize(AI_TEXT)
        self.assertIsNone(res.detector_before)
        self.assertIsNone(res.detector_after)


if __name__ == "__main__":
    unittest.main()
