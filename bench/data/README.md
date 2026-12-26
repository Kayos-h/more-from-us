# Benchmark datasets

## Format

One JSON object per line (JSONL):

```json
{"id": "ai-tech", "text": "…", "label": "ai", "source": "dev", "register": "blog"}
```

| field | required | notes |
|---|---|---|
| `text` | yes | the document / paragraph to score |
| `label` | yes | `"ai"` or `"human"` |
| `id` | no | defaults to `row-<line>` |
| `source` | no | where the text came from (e.g. `raid`, `hc3`, `wikipedia`, `humanizer-v1`) |
| `register` | no | `blog`, `academic`, `casual`, `essay`, `news`, … |

## `dev.jsonl`

10 hand-written smoke-test samples (5 AI-style, 5 human-style) across registers.
Use it to verify the pipeline runs; **do not report metrics from it** — it is tiny and
hand-picked. Real numbers need a real held-out set.

## Building a real eval set (recommended)

Aim for ≥100 human and ≥100 AI documents, balanced across registers, with these slices:

1. **In-distribution** — AI from modern models (2025–26) across many prompts; human from
   Wikipedia/Reddit/arXiv/news/essays.
2. **Out-of-distribution** — held-out sources/models never seen in training.
3. **Humanized** — outputs of this humanizer and other humanizers/paraphrasers.
4. **ESL / non-native human writing** — the false-positive stress test.
5. **Edited AI** — AI text lightly edited by a human.

Then:

```bash
python -m veritas bench --data bench/data/eval.jsonl --out bench/reports/detector-v1.json
python -m veritas bench --data bench/data/eval.jsonl --humanize --provider chain --limit 50 \
    --out bench/reports/humanizer-gemini.json
```

`--humanize` runs the humanizer over the `ai` rows and reports score gain, detector pass
rate, meaning-similarity, fact-preservation rate, and iterations per doc.
