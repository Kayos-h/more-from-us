# Veritas — Final Benchmark Report (M10)

All numbers below were produced by the scripts in `training/` on this machine;
JSON sources live next to this file. **You said you'll run external benchmarks
(GPTZero / Turnitin / Originality) yourself — these are our internal, reproducible numbers.**

## Detector comparison — held-out in-distribution test (`training/data/test.jsonl`, n=2,964)

| Model | n | AUROC | TPR@FPR=1% | Acc@0.5 | mean P(AI): AI / human |
|---|---|---|---|---|---|
| v1 — ensemble (stylometric + RoBERTa-openai + GPT-2) [800-row subsample] | 800 | 0.8332 | 44.0% | 70.8% | 36.6% / 9.6% |
| v2 — ModernBERT-base fine-tune (30.5k rows) | 2964 | 0.9985 | 97.2% | 98.2% | 98.7% / 3.1% |
| v3 — v2 + 9.5k diverse humans + 120 humanizer hard-negatives | 2964 | 0.9984 | 97.5% | 98.5% | 98.4% / 2.1% |
| v4 — v3 + 4k wiki-GPT AI + synth AI (balanced domains) | 2964 | 0.9985 | 98.0% | 98.3% | 98.5% / 2.2% |

## Detector comparison — OOD-2026 benchmark (`training/data/ood_2026.jsonl`, n=700: 56 AI-2026 + 644 humans)

| Model | n | AUROC | TPR@FPR=1% | Acc@0.5 | mean P(AI): AI / human |
|---|---|---|---|---|---|
| v1 | 700 | 0.8676 | 3.6% | 91.6% | 25.4% / 7.7% |
| v2 | 700 | 0.9708 | 71.4% | 81.1% | 95.6% / 22.9% |
| v3 | 700 | 0.9406 | 46.4% | 94.4% | 72.0% / 4.5% |
| v4 | 700 | 0.9171 | 51.8% | 90.1% | 81.6% / 10.2% |

### OOD slice breakdown

| Detector | Slice | n | Metric | mean P(AI) |
|---|---|---|---|---|
| v1 | ood2026-ai | 56 | detect@0.5 3.6% | 25.4% |
| v1 | ood2026-literature | 306 | FPR@0.5 0.3% | 2.6% |
| v1 | ood2026-pmc-esl | 183 | FPR@0.5 1.1% | 10.5% |
| v1 | ood2026-wikipedia | 155 | FPR@0.5 1.3% | 14.2% |
| v1 | esl_human | 183 | FPR@0.5 1.1% | 10.5% |
| v2 | ood2026-ai | 56 | detect@0.5 96.4% | 95.6% |
| v2 | ood2026-literature | 306 | FPR@0.5 7.5% | 12.1% |
| v2 | ood2026-pmc-esl | 183 | FPR@0.5 35.0% | 36.0% |
| v2 | ood2026-wikipedia | 155 | FPR@0.5 27.7% | 28.9% |
| v2 | esl_human | 183 | FPR@0.5 35.0% | 36.0% |
| v3 | ood2026-ai | 56 | detect@0.5 75.0% | 72.0% |
| v3 | ood2026-literature | 306 | FPR@0.5 0.0% | 0.0% |
| v3 | ood2026-pmc-esl | 183 | FPR@0.5 10.4% | 12.7% |
| v3 | ood2026-wikipedia | 155 | FPR@0.5 3.9% | 3.6% |
| v3 | esl_human | 183 | FPR@0.5 10.4% | 12.7% |
| v4 | ood2026-ai | 56 | detect@0.5 83.9% | 81.6% |
| v4 | ood2026-literature | 306 | FPR@0.5 1.0% | 1.7% |
| v4 | ood2026-pmc-esl | 183 | FPR@0.5 24.0% | 26.0% |
| v4 | ood2026-wikipedia | 155 | FPR@0.5 8.4% | 8.5% |
| v4 | esl_human | 183 | FPR@0.5 24.0% | 26.0% |

## Humanized-text detection (`training/data/humanized_heldout.jsonl` — real humanizer outputs from held-out test seeds)

| Detector | n | detect@0.5 | mean P(AI) |
|---|---|---|---|
| v2 | 30 | 80.0% | 80.3% |
| v3 | 30 | 93.3% | 90.4% |
| v4 | 30 | 93.3% | 92.1% |

Note: 9 of 30 held-out humanized docs were left unchanged by the humanizer (identical to their AI seed).
On the **21 actually-rewritten** docs (`humanized_heldout_changed.jsonl`):

| Detector | n | detect@0.5 | mean P(AI) |
|---|---|---|---|
| v3 | 21 | 90.5% | 86.3% |
| v5 | 21 | 95.2% | 93.8% |
| v6 | 21 | 90.5% | 88.1% |

These are outputs of **this repo's own humanizer only** — no external humanizer tools were tested.

## Humanizer — real providers + detector-v3 in the loop (held-out AI docs)

| Metric | Value |
|---|---|
| docs | 12 |
| mean Humanity Score | 64.067 → 79.283 (gain 15.22) |
| mean detector risk | 0.48 → 0.384 |
| pass rate (detector verdict = human) | 58.3% |
| fact preservation rate | 100.0% |
| meaning-ok rate | 50.0% |
| mean similarity | 0.942 |
| surgery used | 16.7% |
| elapsed | 247.6 s |

- 6/12 docs preserve meaning (similarity ≥ 0.80) but end up 20–29% shorter than the original — that alone is why `meaning_ok_rate` is below 100%; the pipeline's own acceptance gate allows 0.70–1.30.
- 3/12 docs were left unchanged (already high-scoring / no accepted rewrite) and keep a 'mixed' detector risk.

## Notes & caveats

- v1 test row is an 800-row balanced subsample (slow CPU signals at the time); v2/v3/v4 are full 2,964.
- `ood_2026` is external/unseen: 56 AI docs from 2026 models and 644 human docs across literature, PMC (ESL), Wikipedia.
- v3 = v2 + 9.5k extra humans + 120 humanizer hard negatives (co-evolution round 1).
  v4 = v3 + 4,000 GPT-wiki-intro AI docs + a small API-synthesized multi-style AI set (rebalances domains).
- Humanized-heldout = outputs of our humanizer on 30 held-out test AI seeds; v3/v4 were trained on *different*
  humanizer outputs from the training split (no seed overlap).
- Humanizer pass rate is judged by **our own detector**; a high pass rate means both humanizer and detector
  agree, not that any commercial detector is fooled. Run your external benchmark for that claim.
- All detector probabilities are probabilistic evidence, not proof of authorship.
- The calibrated-ensemble figures in OVERNIGHT_REPORT §3 are in-sample for the logistic fit; honest
  5-fold out-of-fold numbers: test-sub det@0.5 99.7% / FPR 1.7%, OOD-2026 AUROC 0.9566 / det 78.6% /
  FPR 3.4%, humanized-heldout 93.3%. The classifier-only numbers above are unaffected.
- OOD-2026 footnote: 6/644 human docs are near-verbatim in `extra_humans.jsonl` (literature/wikipedia);
  excluding them changes FPR by <0.05 pp. Test set has upstream near-duplicates that make it harder, not easier.