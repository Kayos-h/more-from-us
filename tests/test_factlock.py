import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.humanizer.factlock import (  # noqa: E402
    extract_facts,
    fact_penalty,
    missing_facts,
)

SRC = (
    "In 2020, the World Health Organization partnered with OpenAI on a $5 million pilot "
    "(Smith et al., 2020) described at https://example.org/report and in [12]. "
    "As Dr. Jane Doe wrote, \"care must be careful\", and sales rose 45%."
)


class TestFactLock(unittest.TestCase):
    def test_extract_core_types(self):
        f = extract_facts(SRC)
        joined = " | ".join(f.numbers)
        self.assertIn("2020", joined)
        self.assertIn("$5 million", joined)
        self.assertIn("45%", joined)
        self.assertTrue(any("example.org" in u for u in f.urls))
        self.assertIn("(Smith et al., 2020)", f.citations)
        self.assertIn("[12]", f.citations)
        self.assertTrue(any("care must be careful" in q for q in f.quotes))
        self.assertIn("World Health Organization", f.entities)
        self.assertIn("OpenAI", f.entities)

    def test_preserved_rewrite_has_no_missing(self):
        f = extract_facts(SRC)
        self.assertEqual(missing_facts(f, SRC), [])

    def test_missing_number_and_entity_flagged(self):
        f = extract_facts(SRC)
        rewritten = "In 2020, the organization partnered on a pilot described at https://example.org/report."
        miss = missing_facts(f, rewritten)
        items = {m["item"] for m in miss}
        self.assertIn("$5 million", items)
        self.assertIn("World Health Organization", items)
        self.assertIn("45%", items)

    def test_penalty_values_and_cap(self):
        self.assertEqual(fact_penalty([]), 0.0)
        self.assertEqual(fact_penalty([{"kind": "numbers", "item": "5"}]), -25.0)
        self.assertEqual(fact_penalty([{"kind": "entities", "item": "Acme"}]), -8.0)
        many = [{"kind": "numbers", "item": str(i)} for i in range(5)]
        self.assertEqual(fact_penalty(many), -60.0)

    def test_prompt_items(self):
        f = extract_facts(SRC)
        items = f.prompt_items()
        self.assertIn("$5 million", items)
        self.assertIn("[12]", items)
        self.assertLessEqual(len(items), 24)

    def test_empty_text(self):
        f = extract_facts("hello world")
        self.assertTrue(f.is_empty())

    def test_number_matched_on_token_boundary(self):
        f = extract_facts("The lab bought 12 laptops.")
        miss = missing_facts(f, "The lab bought 120 laptops and 2012 monitors.")
        self.assertTrue(any(m["item"] == "12" for m in miss))


if __name__ == "__main__":
    unittest.main()
