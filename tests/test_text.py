import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.core.text import (  # noqa: E402
    flesch_reading_ease,
    split_blocks,
    split_sentences,
    syllables,
    word_count,
    words,
)


class TestTextUtils(unittest.TestCase):
    def test_split_sentences_basic(self):
        self.assertEqual(
            split_sentences("Hello world. This is a test! Is it? Yes."),
            ["Hello world.", "This is a test!", "Is it?", "Yes."],
        )

    def test_split_sentences_abbreviations(self):
        s = split_sentences("Dr. Smith went home. He slept well.")
        self.assertEqual(len(s), 2)
        self.assertTrue(s[0].startswith("Dr. Smith"))

    def test_split_sentences_eg(self):
        s = split_sentences("Use a tool, e.g. Python, for this. Next sentence.")
        self.assertEqual(len(s), 2)

    def test_split_sentences_decimal(self):
        s = split_sentences("It costs $3.50. Then we left.")
        self.assertEqual(len(s), 2)
        self.assertIn("$3.50", s[0])

    def test_split_sentences_empty(self):
        self.assertEqual(split_sentences("   "), [])

    def test_split_blocks_blank_lines(self):
        blocks = split_blocks("Para one.\n\nPara two.\n\n\nPara three.")
        self.assertEqual(blocks, ["Para one.", "Para two.", "Para three."])

    def test_split_blocks_single_newlines(self):
        blocks = split_blocks("Line one\nLine two")
        self.assertEqual(blocks, ["Line one", "Line two"])

    def test_words_and_counts(self):
        self.assertEqual(words("Don't stop, it's 2020!"), ["Don't", "stop", "it's", "2020"])
        self.assertEqual(word_count("one two three"), 3)

    def test_syllables(self):
        self.assertEqual(syllables("cat"), 1)
        self.assertGreaterEqual(syllables("beautiful"), 2)
        self.assertEqual(syllables(""), 0)

    def test_flesch_range(self):
        v = flesch_reading_ease("The cat sat on the mat. It was a warm day.")
        self.assertTrue(0 < v < 120)


if __name__ == "__main__":
    unittest.main()
