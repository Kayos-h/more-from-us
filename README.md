# Veritas — AI text detection + humanization toolkit

Two products on one shared core:

- **Detect** — estimates the probability that text is AI-generated, with per-sentence
  risk highlights and plain-language reasons. Ships as a calibrated ensemble
  (stylometric features + optional perplexity + neural classifier), and can load a
  **fine-tuned ModernBERT detector** (`models/detector-v2` / `detector-v3`).
- **Humanize** — rewrites AI-sounding text to read human-written: analyzer-driven
  prompts, generate-and-rank candidates, fact-lock + repair, meaning QA, iterative
  refinement, and **detector-in-the-loop sentence surgery**.
- **Web UI + HTTP API** — one page, two tabs (Detect / Humanize); FastAPI backend.
- **Training pipeline** — dataset builder, ModernBERT fine-tune, evaluation and the
  co-evolution loop (humanizer outputs become detector hard negatives).

Python 3.10+. The core is stdlib-only; ML pieces (torch/transformers/sentence-transformers)
are optional and lazily loaded. Full benchmark numbers: **`bench/reports/FINAL_REPORT.md`**.

---

## Quickstart

```bash
# 1) core works with zero third-party packages
python -m veritas analyze examples/sample_ai.txt       # Humanity Score + defects
python -m veritas detect  examples/sample_ai.txt       # AI probability + sentence risks
python -m veritas humanize --provider mock --no-detector examples/sample_ai.txt   # offline dry run

# 2) real providers (free tiers): copy template and add keys
cp .env.example .env        # GEMINI_API_KEY, GROQ_API_KEY (MISTRAL_API_KEY optional)
python -m veritas humanize examples/sample_ai.txt -o out.txt

# 3) web UI + API
uvicorn veritas.api.app:app --host 127.0.0.1 --port 8000   # open http://127.0.0.1:8000

# 4) tests
python -m unittest discover -s tests -t .
```

Optional ML extras: `pip install -e ".[ml]"` (torch≥2.7 for RTX 50-series, transformers,
sentence-transformers). With them installed the detector auto-enables its classifier and
perplexity signals, and QA uses MiniLM embeddings instead of content-word cosine.

### Providers (all OpenAI-compatible, free tiers)

| Provider | Default model | Notes |
|---|---|---|
| Gemini | `gemini-3.5-flash-lite` | ~4 s per rewrite. `gemini-3.5-flash` also works but is a thinking model: ~2 min and needs `max_tokens ≥ 2500`. Old `gemini-2.5-flash` is 404 for new accounts. |
| Groq | `openai/gpt-oss-120b` | ~1–3 s per rewrite. Reasoning model: provider auto-sends `reasoning_effort=low` (env `GROQ_REASONING_EFFORT`). Old `llama-3.3-70b-versatile` is 404. Cloudflare blocks python-urllib's default UA; the provider sends its own UA. |
| Mistral | `mistral-small-latest` | Key authenticates but returns HTTP 402 (no credits) unless the account is topped up. Kept in chain, skipped automatically. |
| Ollama | `qwen2.5:7b` | Local fallback on the Oracle VM (`OLLAMA_BASE_URL`). |
| mock | — | Deterministic offline rewriter for tests/demos. |

Chain order: `VERITAS_PROVIDER_CHAIN=gemini,groq,mistral` (falls through on any error).
Free-tier budgeting: `--candidates 2 --iterations 1`; env `VERITAS_TARGET_SCORE`, `VERITAS_CANDIDATES`, `VERITAS_ITERATIONS`.

---

## CLI

| Command | What it does |
|---|---|
| `veritas analyze FILE [--voice auto\|casual_student\|professional_blog\|academic_clean] [--perplexity] [--json]` | Humanity Score 0–100, 9 subscores, key metrics, prioritized defect list |
| `veritas detect FILE [--no-classifier] [--no-perplexity] [--json]` | AI probability, verdict (`ai`/`mixed`/`human`), per-signal values, per-sentence risk + reasons |
| `veritas humanize FILE [-o OUT] [--provider chain\|gemini\|groq\|mistral\|ollama\|mock] [--model M] [--voice ...] [--candidates N] [--iterations N] [--target S] [--no-detector] [--json]` | Rewrites text; `--no-detector` skips detector-in-the-loop surgery (faster, no ML model needed) |
| `veritas bench --data DATA.jsonl [--humanize] [--provider P] [--limit N] [--out report.json] [--json]` | Detector metrics (AUROC, TPR@FPR=1%/5%, accuracy) + humanizer scoreboard |

`FILE=-` reads stdin. `.env` is loaded automatically (`VERITAS_NO_DOTENV=1` disables it).

---

## Analyzer (shared core)

`veritas/analyzer/` computes ~30 metrics and maps them to 9 voice-aware subscores:

| Subscore | Weight | Human-like target |
|---|---|---|
| Burstiness — CV of sentence lengths | 0.20 | ≥ 0.45 |
| AI-tell lexicon (150+ weighted phrases, longest-match-wins) | 0.22 | 0 hits |
| Opener diversity | 0.12 | ≥ 85% unique |
| Connective density (per 100 words) | 0.10 | ≤ 0.35–0.80 (voice) |
| Texture — fragments, sentence-initial And/But/So, colloquial markers | 0.10 | present |
| Contraction rate (per sentence) | 0.08 | 0.10–0.45 (voice) |
| Trigram distinctness | 0.06 | ≥ 0.96 |
| Punctuation variety | 0.06 | ≥ 3 types |
| Paragraph variety | 0.06 | uneven |

Labels: `≥80 Reads human-like` · `65–80 Mostly human-like` · `45–65 Mixed signals` · `<45 Strongly AI-like`.
The defect list drives the rewriter, e.g. `[HIGH] BURSTINESS: Sentence lengths are too uniform (variation 0.27; target 0.40+). → Mix very short sentences (3-8 words) with longer ones (20+ words).`

---

## Detector

Three signals, blended over what's available (weights normalized):

| Signal | Weight | How |
|---|---|---|
| Stylometric | 0.45 | `(70 − humanity_score) / 50`, clamped |
| Neural classifier | 0.35 | `VERITAS_CLASSIFIER_MODEL` — default pretrained `openai-community/roberta-base-openai-detector`, or a local fine-tuned ModernBERT directory. `VERITAS_CLASSIFIER_MAXLEN` (512 default, set 256 for our fine-tunes). |
| Perplexity | 0.20 | GPT-2 per-sentence mean perplexity, risk = `(70 − ppl)/50` |

`ai_probability ≥ 0.65 → ai`, `≤ 0.35 → human`, else `mixed`. Per-sentence risk is a
heuristic (tell phrases, connector openers, average length, contractions, fragments,
starters) with short reasons. Signals use CUDA when available (env `VERITAS_MODEL_DEVICE`
overrides; CPU otherwise).

### Fine-tuned detectors (M5 / M7)

| Model | Training data | Held-out test (n=2,964) | OOD-2026 (n=700) | Humanized held-out (n=30) |
|---|---|---|---|---|
| **detector-v2** | 30.5k rows: coai arXiv vs 4 modern-model paraphrases, silentone QA, HC3 human + Gemini-Flash answers | AUROC 0.9985 · TPR@1%FPR 0.9718 · acc 0.9821 | AUROC 0.9708 · AI detect 96.4% · human FPR@0.5 20.2% (Wiki 27.7%, ESL 35.0%) | detect 80.0% |
| **detector-v3** ★ default | v2 + 9.5k diverse human text (Wikipedia/news/Gutenberg/PubMed) + 120 humanizer hard negatives | AUROC 0.9984 · TPR@1%FPR 0.9745 · acc 0.9852 | AUROC 0.9406 · AI detect 75.0% · human FPR@0.5 **3.9%** (Wiki 3.9%, ESL 10.4%, literature 0%) | detect **93.3%** |
| **detector-v4** | v3 + 4k GPT-wiki-intro AI + 60 API-synthesized multi-style AI docs | AUROC 0.9985 · TPR@1%FPR **0.9798** · acc 0.9831 | AUROC 0.9171 · AI detect **83.9%** · human FPR@0.5 8.4% (Wiki 8.4%, ESL 24.0%) | detect 93.3% |

★ **v3 is the default** — best OOD AUROC and lowest false positives; v4 is the high-sensitivity
alternative. Full slice tables: **`bench/reports/FINAL_REPORT.md`**.

Enable one in `.env`, or average several by comma-separating them:

```dotenv
VERITAS_CLASSIFIER_MODEL=models/detector-v3
# ensemble average: VERITAS_CLASSIFIER_MODEL=models/detector-v3,models/detector-v4
VERITAS_CLASSIFIER_MAXLEN=256
```

(`detector-v2`, `detector-v3`, `detector-v4` are ModernBERT-base fine-tunes, 149M params, in `models/`.)

---

## Humanizer pipeline

```
analyze → voice profile → per-paragraph rewrite
   prompt = paragraph + preserve-list + defect hints + banned words + style rules
   generate N candidates → score = analyzer_score − fact/meaning/length penalty
   missing facts? → one repair call ("keep these verbatim")
   accept only if: similarity ≥ 0.35, no missing facts, length ratio 0.70–1.30, score gain
→ if score < target: re-rewrite worst 1–2 paragraphs (max iterations)
→ detector-in-the-loop surgery: while detector risk > 0.35 and rounds left:
     rewrite the flagged paragraph(s) naming their highest-risk sentences as hints
     keep only if detector risk drops
→ final report: score before/after, detector risk before/after, log
```

- **Fact-lock** (`factlock.py`): numbers, URLs, emails, citations, quotes, entities are extracted, listed in the prompt, diffed after generation, penalized (numbers/urls/citations/quotes −25, entities −8, capped −60), and repaired with an extra call.
- **QA gate** (`qa.py`): meaning similarity (MiniLM embeddings if installed, else content-word cosine), fact diff, length ratio 0.80–1.25.
- **Protected blocks**: headings, lists, code fences, blockquotes, lines < 10 words are never sent to the rewriter.
- **Reasoning-model budgets**: `max_tokens = max(2000, words×6)` so Gemini/Groq thinking models have room; Groq gpt-oss gets `reasoning_effort=low`.

---

## Extractive (human-anchor) mode — no LLM generation

Empirical finding (see `bench/reports/ZEROGPT_RESULTS.md`): on ZeroGPT, **every** LLM-generated rewrite
(Gemini, Groq, Qwen, gpt-oss-20b; high-temp, back-translation, typos, wiki-style, rule-based WordNet swaps)
scored 100%, while genuine human text scored 0% and the score scaled with the AI-ish share. The answer is to
**select human sentences instead of generating text**.

```bash
python -m veritas extractive FILE --corpus training/data/extra_humans.jsonl [-o OUT] \
    [--max-orig-share 0.15] [--min-score 0.40] [--json]
```

- `veritas/humanizer/extractive.py` — `ExtractiveHumanizer`: inverted-index retrieval (idf-weighted cosine,
  jaccard, length fit) + a small trained logistic selector (`veritas/humanizer/selector.json`,
  retrain with `python training/train_selector.py`) + composer that caps the original-text share.
- `--corpus` accepts a JSONL with `text` rows (`{"text","source"}`) or a folder of `.txt` files — e.g. your own
  writing, Wikipedia extracts, Gutenberg.
- Output report: coverage, original char share, kept/dropped sentences, per-sentence selections with scores.
- Coverage is bounded by the corpus: topics absent from it stay original (and are reported).
- **Universal (tiered) pipeline** — `python -m veritas universal FILE [--corpus FILE] [--wiki] [--llm-provider chain]`:
  corpus retrieval → word-choice → optional LLM → keep original. Never depends on one source; a failed
  Wikipedia lookup is noted and skipped. **Guards** (`veritas/humanizer/universal.py`): length ratio
  0.60–1.20× input words (a 100-word essay stays 60–120 words), content-word recall ≥ 0.55, hard-fact gate
  (numbers/URLs/citations/quotes preserved), embedding-similarity gate for corpus candidates (≥ 0.50),
  auto-revert of lowest-score replacements when a guard fails, and a `faithful` flag on every result.
  The website's `extractive` provider runs this pipeline (no LLM tier).
- **Word-choice fallback** (`veritas/humanizer/pattern.py`): human bigram LM trained on pre-2022 human text
  (`pattern_model.json`) + sentence human-likeness classifier (`human_clf.joblib`, holdout AUC 0.980).
  `WordChoiceHumanizer` selects WordNet-synonym candidates attested in human bigrams instead of generating.
  Retrain with `python training/train_pattern_model.py`. Verified on 49/49 ZeroGPT checks (40 supplied + 9 own essays).

## API + Web UI

`veritas/api/app.py` (FastAPI). Start: `uvicorn veritas.api.app:app --host 0.0.0.0 --port 8000`.

| Endpoint | Body | Returns |
|---|---|---|
| `GET /` | — | Web UI (`web/index.html`, Detect + Humanize tabs) |
| `GET /api/health` | — | `{"status":"ok","version":...}` |
| `POST /api/analyze` | `{"text", "voice"?, "perplexity"?}` | analyzer report |
| `POST /api/detect` | `{"text"}` | detection result (probability, verdict, signals, sentence_scores, reasons) |
| `POST /api/humanize` | `{"text", "voice"?, "provider"?="chain", "candidates"?, "iterations"?, "target"?, "surgery"?=true}` | humanize result incl. before/after analysis, detector_before/after, log |

Errors: 400 invalid input, 422 empty text, 503 missing provider key. Heavy detector is a
per-process singleton; run a single uvicorn worker.

---

## Training & co-evolution

Scripts in `training/` (run from the repository root):

```bash
# 0) data: downloads + samples HF corpora -> training/data/{train,val,test,ood_2026}.jsonl
python training/build_dataset.py
#    extra human diversity (M7) -> training/data/extra_humans.jsonl (9.5k rows)
python training/build_extra_data.py
#    hard negatives: humanizer outputs on train AI rows -> training/data/hard_negatives.jsonl
python training/make_hard_negatives.py --n 120

# 1) train a detector (1 epoch, ~7-10 min on an RTX 5060 8 GB; ~3.5 GB VRAM)
python training/train_detector.py --base models/base/ModernBERT-base \
    --out models/detector-v2 --epochs 1
python training/train_detector.py --base models/base/ModernBERT-base \
    --out models/detector-v3 --epochs 1 \
    --extra training/data/hard_negatives.jsonl training/data/extra_humans.jsonl

# 2) evaluate on held-out + OOD
python training/eval_model.py --model models/detector-v3 \
    --data training/data/test.jsonl training/data/ood_2026.jsonl \
    --out bench/reports/detector-v3-eval.json

# 3) optional: held-out humanized set + final humanizer benchmark + report
python training/make_heldout_humanized.py 30
python training/bench_humanizer_final.py --n 12
python training/make_final_report.py
```

`train_detector.py` options: `--base`, `--out`, `--data-dir`, `--extra FILE...`,
`--epochs`, `--max-len 256`, `--batch 16`, `--grad-accum 2`, `--lr 2e-5`, `--limit-train N`.
The saved directory is directly usable as `VERITAS_CLASSIFIER_MODEL` (labels 0=Human, 1=AI).
Re-train any time: the fine-tune takes minutes on a 5060 (8 GB) or on a free Kaggle/Colab GPU
(change `--base`/paths accordingly).

Notes:
- `microsoft/deberta-v3-base` is **not usable in this environment** (sentencepiece/protobuf
  mismatch breaks its tokenizer); ModernBERT-base is the default base model.
- On a fresh machine install: `pip install -e ".[ml]" sentencepiece tiktoken accelerate datasets`.
- `training/build_dataset.py` produces 30,465 train / 1,596 val / 2,964 test / 700 OOD-2026 rows.

---

## Deployment (Oracle Cloud Always Free A1)

Artifacts: `Dockerfile`, `docker-compose.yml` (api + caddy + optional ollama profile),
`deploy/Caddyfile`, `deploy/README.md` (full runbook). Short version:

```bash
cp .env.example .env && nano .env         # keys, SITE_DOMAIN, VERITAS_CLASSIFIER_MODEL=/models/detector-v3
scp -r models/detector-v3 ubuntu@<VM_IP>:~/veritas/models/
docker compose up -d --build              # on the A1 VM (4 OCPU / 24 GB, Ubuntu)
curl http://localhost/api/health
```

Status: compose config validated (`docker compose config`), API verified locally with uvicorn.
The image build and Oracle instance creation must be done on your VM (no Oracle credentials here).

---

## Layout

```
veritas/
  cli.py, config.py, __main__.py
  core/text.py            # sentence/paragraph split, words, syllables, Flesch
  analyzer/               # lexicon, metrics, score (Humanity Score + defects), perplexity
  detector/               # ensemble, classifier (lazy; fine-tuned or pretrained), per-sentence risk
  humanizer/              # personas, prompts, factlock, qa, pipeline (+ detector surgery)
  providers/              # base, openai_compat (Gemini/Groq/Mistral/Ollama), mock, registry + chain
  bench/runner.py         # dataset loader, AUROC/TPR@FPR, evaluate_detector/humanizer
  api/app.py              # FastAPI: analyze/detect/humanize + serves web/
web/index.html            # single-page UI (Detect / Humanize)
training/                 # build_dataset, build_extra_data, train_detector, eval_model,
                          #   make_hard_negatives, make_heldout_humanized, bench_humanizer_final,
                          #   make_final_report, eval_v1; data/ + cache/
models/                   # base/ModernBERT-base, detector-v2, detector-v3 (default), detector-v4
bench/data/               # dev.jsonl smoke set + README (schema, how to build a real eval set)
bench/reports/            # detector-v1/v2/v3 eval JSON, humanizer-final.json, FINAL_REPORT.md
deploy/                   # Caddyfile, Oracle runbook
tests/                    # ~80 unittest tests (no pytest needed)
examples/                 # sample_ai.txt, sample_human.txt, real provider outputs
```

## Limitations / notes

- Humanity Score is a heuristic proxy, not a guarantee against any commercial detector.
- Detector outputs are probabilistic evidence, not proof of authorship; domain-shift false
  positives (ESL, encyclopedic prose) are the main weakness — v3 targets them; always
  measure on your own eval set.
- `bench/data/dev.jsonl` is a 10-row smoke set only. Real numbers live in `bench/reports/FINAL_REPORT.md`.
- Dual-use: these tools are for legitimate editing and research; do not use them to
  misrepresent authorship in academic work.
- Rotate the API keys that were shared in chat.
