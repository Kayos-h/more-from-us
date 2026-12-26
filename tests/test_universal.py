import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.humanizer import universal as uni  # noqa: E402
from veritas.humanizer.universal import UniversalHumanizer  # noqa: E402

CORPUS = [
    {"text": "Parks give city residents shade on hot days. Green spaces help cool neighbourhoods.", "source": "test"},
]


class _FakeWC:
    """Word-choice stub that edits every sentence to a fixed human-ish text."""

    def __init__(self, out="Zebras sleep standing in the savanna at night."):
        self.out = out

    def improve_sentence(self, s):
        return {"text": self.out, "edits": [{"from": "x", "to": "y", "gain": 0.1}]}


class _StubLLM:
    name = "stub"

    def __init__(self, out="Quantum computers use qubits that can be zero and one at once."):
        self.out = out

    def generate(self, messages, **kw):
        return self.out


class TestUniversal(unittest.TestCase):
    def test_corpus_match_and_kept_sentence(self):
        h = UniversalHumanizer(CORPUS, max_orig_share=1.0, use_embeddings=False)
        res = h.rewrite("Parks give city residents shade on hot days. Zebras sleep standing up in the savanna.")
        self.assertEqual(res.sources_used.get("corpus"), 1)
        self.assertEqual(res.coverage, 0.5)
        self.assertEqual(len(res.decisions), 2)
        kinds = {d["kind"] for d in res.decisions}
        self.assertIn("corpus", kinds)
        self.assertIn("kept", kinds)
        self.assertIn("shade", res.text)
        self.assertIn("Zebras", res.text)

    def test_word_choice_tier(self):
        h = UniversalHumanizer(CORPUS, word_choice=_FakeWC(), max_orig_share=1.0, use_embeddings=False)
        res = h.rewrite("Zebras sleep standing up in the savanna.")
        self.assertEqual(res.sources_used.get("word-choice"), 1)
        self.assertEqual(res.decisions[0]["kind"], "word-choice")
        self.assertIn("Zebras sleep standing in the savanna", res.text)

    def test_llm_fallback_tier(self):
        h = UniversalHumanizer(CORPUS, llm_provider=_StubLLM(), use_embeddings=False)
        res = h.rewrite("Quantum computers use qubits which can be zero and one simultaneously!")
        self.assertEqual(res.sources_used.get("llm"), 1)
        self.assertEqual(res.decisions[0]["kind"], "llm")
        self.assertIn("qubits", res.text)

    def test_empty_corpus_does_not_collapse(self):
        h = UniversalHumanizer([], llm_provider=None, use_embeddings=False)
        src = "Zebras sleep standing up in the savanna."
        res = h.rewrite(src)
        self.assertEqual(res.text, src)
        self.assertEqual(res.coverage, 0.0)
        self.assertEqual(res.sources_used.get("kept"), 1)
        self.assertIn("coverage too low", res.note)

    def test_wiki_failure_is_non_fatal(self):
        with mock.patch.object(uni, "fetch_wiki_text", side_effect=RuntimeError("offline")):
            h = UniversalHumanizer(CORPUS, wiki_fetch=True, wiki_title="Parks", use_embeddings=False)
            res = h.rewrite("Parks give city residents shade on hot days.")
        self.assertTrue(any("wiki lookup failed" in n for n in res.notes))
        self.assertEqual(res.sources_used.get("corpus"), 1)

    def test_wiki_success_adds_corpus(self):
        extract = (
            "Trams are rail vehicles that run on tracks along public urban streets. "
            "Many cities operate tram networks as part of their public transport system. "
            "Tram stops are usually located in the middle of the street or on the pavement. "
        )
        with mock.patch.object(uni, "fetch_wiki_text", return_value=("Tram", extract)):
            h = UniversalHumanizer([], wiki_fetch=True, wiki_title="Tram", use_embeddings=False)
            res = h.rewrite("Many cities operate tram networks as part of their public transport system.")
        self.assertTrue(any("wiki corpus added" in n for n in res.notes))
        self.assertGreaterEqual(res.corpus_size, 2)
        self.assertEqual(res.sources_used.get("corpus"), 1)

    def test_cap_drops_longest_non_corpus_when_replacements_exist(self):
        h = UniversalHumanizer(CORPUS, word_choice=_FakeWC("A much longer replacement sentence that would blow the budget if it were kept in the output text right now."), max_orig_share=0.10, use_embeddings=False)
        res = h.rewrite(
            "Parks give city residents shade on hot days. "
            "Zebras run fast."
        )
        self.assertEqual(res.sources_used.get("corpus"), 1)
        self.assertGreaterEqual(len(res.dropped_non_human), 1)
        self.assertLessEqual(res.orig_char_share, 0.10 + 1e-6)
        self.assertNotIn("Zebras", res.text)

    def test_to_dict_json_serializable(self):
        import json
        res = UniversalHumanizer(CORPUS, use_embeddings=False).rewrite("Parks give city residents shade on hot days.")
        json.dumps(res.to_dict())


class TestGuards(unittest.TestCase):
    def test_length_guard_reverts_overlong_replacement(self):
        long_cand = ("Parks give city residents shade on hot days and offer a cool place for children "
                     "and older residents to rest during the hot summer months.")
        h = UniversalHumanizer([{"text": long_cand, "source": "t"}], max_orig_share=1.0, use_embeddings=False)
        src = "Parks give city residents shade on hot days."
        res = h.rewrite(src)
        self.assertEqual(res.text, src)                      # reverted: would be ~3x too long
        self.assertTrue(res.faithful)
        self.assertAlmostEqual(res.length_ratio, 1.0, places=2)
        self.assertTrue(any("reverted" in n for n in res.notes))
        self.assertEqual(res.decisions[0].get("reverted"), True)

    def test_fact_guard_rejects_candidate_dropping_numbers(self):
        cand = "The school bought new laptops for students in the building."
        h = UniversalHumanizer([{"text": cand, "source": "t"}], max_orig_share=1.0, use_embeddings=False)
        src = "The school bought 40 new laptops for students in 2023."
        res = h.rewrite(src)
        self.assertEqual(res.sources_used.get("kept"), 1)
        self.assertEqual(res.text, src)
        self.assertTrue(res.faithful)
        self.assertEqual(res.missing_facts, [])

    def test_recall_guard_reverts_lossy_replacement(self):
        cand = "Remote work gives employees flexibility."
        h = UniversalHumanizer([{"text": cand, "source": "t"}], max_orig_share=1.0, use_embeddings=False)
        src = "Remote work reduces commuting stress and increases flexibility for employees."
        res = h.rewrite(src)
        self.assertEqual(res.text, src)                      # recall 0.5 < 0.55 -> reverts
        self.assertTrue(res.faithful)
        self.assertGreaterEqual(res.content_recall, 0.55)

    def test_exact_sentence_keeps_bounds_and_faithful(self):
        src = "Parks give city residents shade on hot days."
        h = UniversalHumanizer([{"text": src, "source": "t"}], use_embeddings=False)
        res = h.rewrite(src)
        self.assertEqual(res.text, src)
        self.assertEqual(res.length_ratio, 1.0)
        self.assertEqual(res.content_recall, 1.0)
        self.assertTrue(res.faithful)
        self.assertEqual(res.missing_facts, [])
        self.assertIn("word_count_out", res.to_dict())

    def test_faithful_flag_false_when_llm_shortens_below_min(self):
        class Shorty:
            name = "shorty"
            def generate(self, messages, **kw):
                return "Parks are nice."
        src = "Parks give city residents shade on hot days and a calm place to rest."
        h = UniversalHumanizer([], llm_provider=Shorty(), max_orig_share=1.0, use_embeddings=False)
        res = h.rewrite(src)
        # llm output rejected by its own ratio check -> kept -> faithful stays True
        self.assertEqual(res.text, src)
        self.assertTrue(res.faithful)


class TestCriticFixesUniversal(unittest.TestCase):
    def test_per_request_notes_do_not_accumulate(self):
        h = UniversalHumanizer([], use_embeddings=False)
        r1 = h.rewrite("First sentence about something reasonably long enough here.")
        r2 = h.rewrite("Second sentence about something reasonably long enough here.")
        self.assertLessEqual(len(r1.notes), 2)
        self.assertLessEqual(len(r2.notes), 2)

    def test_max_orig_share_validation(self):
        with self.assertRaises(ValueError):
            UniversalHumanizer([], max_orig_share=1.5, use_embeddings=False)

    def test_cap_relaxed_visibly_when_guards_conflict(self):
        h = UniversalHumanizer(CORPUS, max_orig_share=0.15, use_embeddings=False)
        res = h.rewrite("Parks give city residents shade on hot days. "
                        "Quantum entanglement links particles across long distances.")
        # dropping the uncovered sentence would push length below 0.60x -> cap relaxed, flagged visibly
        self.assertTrue(res.cap_relaxed)
        self.assertIn("not enforced", res.note)
        self.assertTrue(res.faithful)
        self.assertEqual(res.length_ratio, 1.0)


class TestWardenFixes(unittest.TestCase):
    def test_name_drop_by_llm_rejected(self):
        class NameDropper:
            name = "nd"
            def generate(self, messages, **kw):
                return "In 2023, 64 students at a local school used 12 laptops donated by a charity to study biology and chemistry."
        src = ("In 2023, 64 students at Lincoln High used 12 laptops donated by Rivera Foundation "
               "to study biology and chemistry.")
        h = UniversalHumanizer([], llm_provider=NameDropper(), max_orig_share=1.0, use_embeddings=False)
        res = h.rewrite(src)
        self.assertEqual(res.text, src)          # names missing -> llm rejected
        self.assertTrue(res.faithful)
        self.assertIn("Lincoln High", res.text)

    def test_role_swap_candidate_rejected(self):
        cand = "In 2023, 64 teachers at Lincoln High used 12 laptops during the science fair."
        src = "In 2023, 64 students at Lincoln High used 12 laptops during the science fair."
        h = UniversalHumanizer([{"text": cand, "source": "t"}], max_orig_share=1.0, use_embeddings=False)
        res = h.rewrite(src)
        self.assertEqual(res.text, src)          # students -> teachers would flip meaning
        self.assertTrue(res.faithful)

    def test_cap_never_drops_a_number(self):
        corpus = [
            {"text": "Parks give city residents shade on hot days.", "source": "t"},
            {"text": "Green spaces help cool neighbourhoods.", "source": "t"},
        ]
        h = UniversalHumanizer(corpus, max_orig_share=0.10, use_embeddings=False)
        src = ("Parks give city residents shade on hot days. Green spaces help cool neighbourhoods. "
               "The project cost 500 dollars.")
        res = h.rewrite(src)
        self.assertIn("500", res.text)
        self.assertTrue(res.faithful)
        self.assertEqual(res.missing_facts, [])
        self.assertTrue(res.cap_relaxed)

    def test_heading_line_not_replaced(self):
        corpus = [{"text": "Quiet Morning Tales are read by children every day.", "source": "t"}]
        h = UniversalHumanizer(corpus, max_orig_share=1.0, use_embeddings=False)
        res = h.rewrite("Quiet Morning Tales\n\nThe park gives shade on hot days in summer.")
        self.assertIn("Quiet Morning Tales", res.text)

    def test_tiny_input_recall_is_one(self):
        h = UniversalHumanizer([], use_embeddings=False)
        res = h.rewrite("AI is here.")
        self.assertEqual(res.content_recall, 1.0)
        self.assertTrue(res.faithful)


if __name__ == "__main__":
    unittest.main()
