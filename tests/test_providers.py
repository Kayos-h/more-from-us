import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veritas.providers import (  # noqa: E402
    ChainProvider,
    MockProvider,
    OpenAICompatProvider,
    ProviderError,
    build_chain,
    build_provider,
)
from veritas.providers.mock import default_rewrite  # noqa: E402


class TestProviders(unittest.TestCase):
    def test_mock_provider(self):
        p = build_provider("mock")
        self.assertIsInstance(p, MockProvider)
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "TO REWRITE:\n<<<\nFurthermore, we do not utilize this.\n>>>\nPRESERVE: x"},
        ]
        out = p.generate(msgs)
        self.assertEqual(out, "Plus, we don't use this.")
        self.assertEqual(p.calls, 1)

    def test_mock_repair_message_falls_back_to_first_paragraph(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<<<\nIt is important to note that it is late.\n>>>"},
            {"role": "assistant", "content": "something"},
            {"role": "user", "content": "You dropped a fact, try again."},
        ]
        self.assertEqual(default_rewrite(msgs), "Keep in mind that it's late.")

    def test_chat_url_building(self):
        for base, expected in [
            ("https://api.groq.com/openai/v1", "https://api.groq.com/openai/v1/chat/completions"),
            ("https://generativelanguage.googleapis.com/v1beta/openai", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
            ("http://localhost:11434/v1/", "http://localhost:11434/v1/chat/completions"),
            ("https://x.test/chat/completions", "https://x.test/chat/completions"),
        ]:
            p = OpenAICompatProvider("t", base, "key", "model")
            self.assertEqual(p.chat_url, expected)

    def test_missing_key_raises(self):
        env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GROQ_API_KEY", "MISTRAL_API_KEY")}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ProviderError):
                build_provider("gemini")
            with self.assertRaises(ProviderError):
                build_provider("nope")

    def test_build_provider_with_key(self):
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "k123"}, clear=False):
            p = build_provider("groq")
        self.assertEqual(p.name, "groq")
        self.assertEqual(p.model, "openai/gpt-oss-120b")
        self.assertTrue(p.chat_url.startswith("https://api.groq.com/openai/v1"))

    def test_extract_shapes(self):
        body = {"choices": [{"message": {"content": "hello"}}]}
        self.assertEqual(OpenAICompatProvider._extract(body), "hello")
        body_parts = {"choices": [{"message": {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}}]}
        self.assertEqual(OpenAICompatProvider._extract(body_parts), "ab")
        body_text = {"choices": [{"text": "legacy"}]}
        self.assertEqual(OpenAICompatProvider._extract(body_text), "legacy")
        with self.assertRaises(ProviderError):
            OpenAICompatProvider._extract({"error": "nope"})

    def test_chain_falls_through(self):
        class Bad:
            name = "bad"

            def generate(self, messages, **kw):
                raise ProviderError("down")

        class Good:
            name = "good"

            def generate(self, messages, **kw):
                return "ok"

        chain = ChainProvider([Bad(), Good()])
        self.assertEqual(chain.generate([{"role": "user", "content": "hi"}]), "ok")
        self.assertEqual(chain.name, "chain(bad,good)")

    def test_chain_all_fail_raises(self):
        class Bad:
            name = "bad"

            def generate(self, messages, **kw):
                raise ProviderError("down")

        chain = ChainProvider([Bad(), Bad()])
        with self.assertRaises(ProviderError) as ctx:
            chain.generate([{"role": "user", "content": "hi"}])
        self.assertIn("all providers failed", str(ctx.exception))

    def test_build_chain_skips_unconfigured(self):
        env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GROQ_API_KEY", "MISTRAL_API_KEY")}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ProviderError) as ctx:
                build_chain(["gemini", "groq"])
            self.assertIn("no providers available", str(ctx.exception))
            with mock.patch.dict(os.environ, {"GROQ_API_KEY": "k"}):
                chain = build_chain(["gemini", "groq"])
        self.assertEqual(chain.name, "chain(groq)")


if __name__ == "__main__":
    unittest.main()
