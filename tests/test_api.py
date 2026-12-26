import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

os.environ["VERITAS_USE_EMBEDDINGS"] = "0"
os.environ["VERITAS_NO_DOTENV"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from veritas.detector import Detector  # noqa: E402
from veritas.humanizer.extractive import ExtractiveHumanizer  # noqa: E402

# NB: import the module explicitly (veritas.api.__init__ exports `app` the FastAPI instance,
# which shadows the veritas.api.app submodule attribute on the package).
app_module = importlib.import_module("veritas.api.app")

TINY_CORPUS = [
    {"text": "Parks give city residents shade on hot days. Green spaces help cool neighbourhoods.", "source": "test"},
]

AI_TEXT = (ROOT / "examples" / "sample_ai.txt").read_text(encoding="utf-8")
HUMAN_TEXT = (ROOT / "examples" / "sample_human.txt").read_text(encoding="utf-8")


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Lightweight detector (no heavy model loads) for the whole test module.
        app_module._state["detector"] = Detector(use_classifier=False, use_perplexity=False)
        app_module._state["extractive"] = ExtractiveHumanizer(TINY_CORPUS, max_orig_share=1.0)
        cls.client = TestClient(app_module.create_app())

    def test_health(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_index_html(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Veritas", r.text)
        self.assertIn("/api/detect", r.text)

    def test_analyze(self):
        r = self.client.post("/api/analyze", json={"text": AI_TEXT})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertLess(d["score"], 45)
        self.assertIn("defects", d)
        r2 = self.client.post("/api/analyze", json={"text": HUMAN_TEXT})
        self.assertGreater(r2.json()["score"], 75)

    def test_analyze_bad_voice(self):
        r = self.client.post("/api/analyze", json={"text": AI_TEXT, "voice": "pirate"})
        self.assertEqual(r.status_code, 400)

    def test_analyze_empty_rejected(self):
        r = self.client.post("/api/analyze", json={"text": ""})
        self.assertEqual(r.status_code, 422)

    def test_detect(self):
        r = self.client.post("/api/detect", json={"text": AI_TEXT})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertGreaterEqual(d["ai_probability"], 0.65)
        self.assertEqual(d["verdict"], "ai")
        r2 = self.client.post("/api/detect", json={"text": HUMAN_TEXT})
        self.assertEqual(r2.json()["verdict"], "human")

    def test_humanize_mock_no_surgery(self):
        r = self.client.post(
            "/api/humanize",
            json={"text": AI_TEXT, "provider": "mock", "candidates": 1, "iterations": 0, "surgery": False},
        )
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertGreater(d["after"]["score"], d["before"]["score"])
        self.assertEqual(d["provider"], "mock")
        self.assertIsNone(d["detector_before"])

    def test_humanize_unknown_provider_503(self):
        env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GROQ_API_KEY", "MISTRAL_API_KEY")}
        with mock.patch.dict(os.environ, env, clear=True):
            r = self.client.post("/api/humanize", json={"text": AI_TEXT, "provider": "gemini"})
        self.assertEqual(r.status_code, 503)
        self.assertIn("GEMINI_API_KEY", r.json()["detail"])

    def test_humanize_extractive(self):
        r = self.client.post(
            "/api/humanize",
            json={
                "text": "Parks give city residents shade on hot days. Quantum entanglement links particles across long distances.",
                "provider": "extractive",
            },
        )
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["provider"], "extractive")
        self.assertIn("shade", d["text"])
        self.assertIn("Quantum", d["text"])  # uncovered sentence kept
        self.assertEqual(d["extractive"]["corpus_size"], 2)
        self.assertIsNone(d["detector_before"])
        self.assertTrue(any("extractive (no LLM)" in line for line in d["log"]))

    def test_index_has_extractive_option(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn('value="extractive"', r.text)

    def test_unknown_provider_400(self):
        r = self.client.post("/api/humanize", json={"text": AI_TEXT, "provider": "foo"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("unknown provider", r.json()["detail"])


if __name__ == "__main__":
    unittest.main()
