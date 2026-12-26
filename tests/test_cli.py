import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cli(args, env_extra=None, remove_keys=()):
    env = os.environ.copy()
    env["VERITAS_USE_EMBEDDINGS"] = "0"
    env["VERITAS_NO_DOTENV"] = "1"  # never pick up a real .env with live keys in tests
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    for k in remove_keys:
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "veritas", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )


class TestCLI(unittest.TestCase):
    def test_analyze(self):
        r = run_cli(["analyze", "examples/sample_ai.txt"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Humanity Score", r.stdout)
        self.assertIn("Strongly AI-like", r.stdout)
        self.assertIn("AI_TELLS", r.stdout)

    def test_analyze_json(self):
        r = run_cli(["analyze", "examples/sample_human.txt", "--json"])
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertGreater(data["score"], 70)
        self.assertIn("subscores", data)

    def test_detect(self):
        r = run_cli(["detect", "--no-classifier", "--no-perplexity", "examples/sample_ai.txt"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("verdict: AI", r.stdout)
        self.assertIn("Signals:", r.stdout)
        r2 = run_cli(["detect", "--no-classifier", "--no-perplexity", "examples/sample_human.txt"])
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("verdict: HUMAN", r2.stdout)

    def test_humanize_mock(self):
        r = run_cli(
            ["humanize", "--provider", "mock", "--no-detector", "--candidates", "1",
             "--iterations", "0", "examples/sample_ai.txt"]
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Humanity Score:", r.stdout)
        self.assertIn("provider: mock", r.stdout)

    def test_humanize_without_keys_reports_clean_error(self):
        r = run_cli(
            ["humanize", "examples/sample_ai.txt"],
            remove_keys=("GEMINI_API_KEY", "GROQ_API_KEY", "MISTRAL_API_KEY"),
        )
        self.assertEqual(r.returncode, 2)
        self.assertIn("no providers available", r.stderr)

    def test_bench(self):
        r = run_cli(["bench", "--data", "bench/data/dev.jsonl"], env_extra={"VERITAS_USE_EMBEDDINGS": "0"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("DETECTOR", r.stdout)
        self.assertIn("AUROC", r.stdout)

    def test_bench_json_with_humanize(self):
        r = run_cli(
            ["bench", "--data", "bench/data/dev.jsonl", "--humanize", "--provider", "mock", "--limit", "1", "--json"]
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertIn("detector", data)
        self.assertIn("humanizer", data)
        self.assertEqual(data["humanizer"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
