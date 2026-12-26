"""Command line interface: analyze | detect | humanize | bench."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .analyzer import VOICE_NAMES, analyze
from .config import Settings, load_dotenv
from .detector import Detector
from .humanizer import Humanizer
from .providers import MockProvider, ProviderError, build_chain, build_provider


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def _ensure_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def _provider_from_args(args):
    if args.provider == "mock":
        return MockProvider()
    if args.provider == "chain":
        return build_chain()
    return build_provider(args.provider, model=getattr(args, "model", None))


def cmd_analyze(args) -> int:
    text = _read_text(args.file)
    a = analyze(text, voice=args.voice, include_perplexity=args.perplexity)
    if args.json:
        print(json.dumps(a.to_dict(), indent=2, ensure_ascii=False))
        return 0
    m = a.metrics
    print(f"Humanity Score: {a.score:.1f} / 100 — {a.label}")
    print(
        f"Voice: {a.voice}  |  words: {m['n_words']}  sentences: {m['n_sentences']}  "
        f"paragraphs: {m['n_paragraphs']}"
    )
    print("\nSubscores:")
    for k, v in a.subscores.items():
        print(f"  {k:<12} {v:5.1f}  {'#' * int(round(v / 5))}")
    print("\nKey metrics:")
    print(f"  burstiness (sentence-length CV): {m['burstiness']:.2f}   mean len: {m['mean_sentence_length']}")
    print(
        f"  opener diversity: {m['opener_diversity']:.0%}   connective density: "
        f"{m['connective_density']:.2f}/100w"
    )
    print(
        f"  contractions: {m['contraction_count']} ({m['contraction_rate']:.2f}/sentence)   "
        f"AI-tell phrases: {m['ai_tell_weighted']:.1f} weighted"
    )
    print(
        f"  fragments: {m['fragment_count']}   sentence-initial And/But/So: "
        f"{m['initial_conjunction_count']}   colloquial markers: {m['colloquial_count']}"
    )
    print(
        f"  trigram distinctness: {m['trigram_distinctness']:.2f}   punctuation types: "
        f"{m['punct_types']}   Flesch: {m['flesch_reading_ease']:.1f}"
    )
    if "perplexity" in m:
        p = m["perplexity"]
        print(
            f"  perplexity ({p['model']}): {p['mean_perplexity']:.1f}  risk {p['perplexity_risk']:.2f}"
        )
    if a.defects:
        print("\nDefects:")
        for d in a.defects:
            print(f"  [{d.severity.upper():<6}] {d.code}: {d.message}")
            print(f"            -> {d.hint}")
    else:
        print("\nNo defects found.")
    return 0


def cmd_detect(args) -> int:
    text = _read_text(args.file)
    det = Detector(use_classifier=not args.no_classifier, use_perplexity=not args.no_perplexity)
    res = det.detect(text)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"AI probability: {res.ai_probability * 100:.1f}%  — verdict: {res.verdict.upper()}")
    sig = "  ".join(f"{k}={'n/a' if v is None else f'{v:.2f}'}" for k, v in res.signals.items())
    print(f"Signals: {sig}")
    print("\nReasons:")
    for r in res.reasons:
        print(f"  - {r}")
    print("\nSentences (risk):")
    for s in res.sentence_scores:
        mark = "!!" if s.risk >= 0.6 else ("! " if s.risk >= 0.4 else "  ")
        why = f"  ({'; '.join(s.reasons[:3])})" if s.reasons else ""
        snippet = s.text[:110] + ("…" if len(s.text) > 110 else "")
        print(f"  [{s.index + 1}] {mark} {s.risk:.2f}  {snippet}{why}")
    return 0


def cmd_humanize(args) -> int:
    text = _read_text(args.file)
    try:
        provider = _provider_from_args(args)
    except ProviderError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    detector = None if getattr(args, "no_detector", False) else Detector()
    h = Humanizer(
        provider,
        voice=args.voice,
        candidates=args.candidates,
        max_iterations=args.iterations,
        target_score=args.target,
        detector=detector,
    )
    result = h.humanize(text)
    if args.out:
        Path(args.out).write_text(result.text, encoding="utf-8")
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(result.text)
    print("\n" + "-" * 60)
    print(
        f"Humanity Score: {result.before.score:.1f} -> {result.after.score:.1f}  "
        f"({result.before.label} -> {result.after.label})"
    )
    print(
        f"Voice: {result.voice}  |  provider: {result.provider}  |  iterations: "
        f"{result.iterations}  |  candidates: {result.candidates_scored}"
    )
    if result.detector_before is not None and result.detector_after is not None:
        print(
            f"Detector risk: {result.detector_before * 100:.1f}% -> "
            f"{result.detector_after * 100:.1f}%"
        )
    if result.log:
        print("Log:")
        for line in result.log:
            print(f"  - {line}")
    return 0


def cmd_extractive(args) -> int:
    """Extractive (human-anchor) rewrite: select human-written sentences from a corpus."""
    from .humanizer.extractive import ExtractiveHumanizer, load_corpus

    text = _read_text(args.file)
    corpus = load_corpus(args.corpus)
    if not corpus:
        print(f"error: corpus '{args.corpus}' is empty", file=sys.stderr)
        return 2
    ex = ExtractiveHumanizer(corpus, max_orig_share=args.max_orig_share, min_score=args.min_score)
    result = ex.rewrite(text)
    if args.out:
        Path(args.out).write_text(result.text, encoding="utf-8")
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(result.text)
    print("\n" + "-" * 60)
    print(
        f"coverage: {result.coverage:.0%} of sentences replaced with human-written spans | "
        f"original kept: {result.orig_char_share:.1%} of chars | corpus sentences: {result.corpus_size}"
    )
    if result.replacements:
        print("Selected from corpus:")
        for r in result.replacements[:8]:
            print(f"  [{r['score']:.2f}] {r['selected'][:110]}")
    if result.note:
        print("note:", result.note)
    return 0


def cmd_universal(args) -> int:
    """Tiered, source-agnostic humanizer: corpus retrieval -> word-choice -> optional LLM."""
    from .humanizer.extractive import load_corpus
    from .humanizer.pattern import WordChoiceHumanizer
    from .humanizer.universal import UniversalHumanizer

    text = _read_text(args.file)
    corpus = load_corpus(args.corpus) if args.corpus else []
    llm = None
    if args.llm_provider:
        try:
            llm = _provider_from_args(argparse.Namespace(provider=args.llm_provider, model=args.model))
        except ProviderError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    h = UniversalHumanizer(
        corpus,
        max_orig_share=args.max_orig_share,
        word_choice=WordChoiceHumanizer(),
        llm_provider=llm,
        wiki_fetch=args.wiki,
        wiki_title=args.wiki_title,
    )
    res = h.rewrite(text)
    if not res.faithful:
        print("guard failed: faithful=False — output withheld; original text kept.", file=sys.stderr)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        return 2
    if args.out:
        Path(args.out).write_text(res.text, encoding="utf-8")
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(res.text)
    print("\n" + "-" * 60)
    print(
        f"sources: {res.sources_used}  |  corpus coverage: {res.coverage:.0%}  |  "
        f"non-corpus chars: {res.orig_char_share:.1%}  |  corpus sentences: {res.corpus_size}"
    )
    for n in res.notes:
        print("note:", n)
    if res.note:
        print("note:", res.note)
    return 0


def cmd_bench(args) -> int:
    from .bench.runner import run_bench

    humanizer = None
    if args.humanize:
        try:
            provider = _provider_from_args(args)
        except ProviderError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        humanizer = Humanizer(
            provider,
            candidates=args.candidates,
            max_iterations=args.iterations,
            target_score=args.target,
        )
    report = run_bench(args.data, humanizer=humanizer, limit=args.limit, out=args.out)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    d = report["detector"]
    print(f"Dataset: {report['dataset']}  (n={d['n']}, ai={d['n_ai']}, human={d['n_human']})")
    print("\nDETECTOR")
    print(
        f"  AUROC: {d['auroc']}  |  TPR@FPR=1%: {d['tpr_at_fpr_1pct']}  |  "
        f"TPR@FPR=5%: {d['tpr_at_fpr_5pct']}  |  accuracy@0.5: {d['accuracy_at_0.5']}"
    )
    print(f"  mean score ai: {d['mean_ai_score']}  human: {d['mean_human_score']}")
    for r in d["rows"]:
        print(f"    {r['id']:<10} {r['label']:<5} {r['ai_probability']:.2f} {r['verdict']}")
    if "humanizer" in report:
        h = report["humanizer"]
        print("\nHUMANIZER")
        print(
            f"  n={h['n']}  score {h['mean_score_before']:.1f} -> {h['mean_score_after']:.1f} "
            f"(gain {h['mean_score_gain']:+.1f})"
        )
        print(
            f"  detector pass rate: {h['pass_rate_detector']:.0%}  |  mean detector risk: "
            f"{h['mean_detector_risk_before']:.2f} -> {h['mean_detector_risk_after']:.2f}"
        )
        print(
            f"  meaning ok: {h['meaning_ok_rate']:.0%}  |  facts preserved: "
            f"{h['fact_preservation_rate']:.0%}  |  mean similarity: {h['mean_similarity']:.2f}"
        )
        for r in h["per_doc"]:
            print(
                f"    {r['id']:<10} score {r['score_before']:.1f}->{r['score_after']:.1f}  "
                f"det {r['detector_before']:.2f}->{r['detector_after']:.2f}  "
                f"sim {r['similarity']:.2f}  missing_facts {r['missing_facts']}"
            )
    if args.out:
        print(f"\nReport written to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="veritas", description="AI text detection + humanization toolkit"
    )
    p.add_argument("--version", action="version", version=f"veritas {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("analyze", help="score text for human-likeness and list defects")
    pa.add_argument("file", help="text file path, or - for stdin")
    pa.add_argument("--voice", default="auto", choices=["auto", *VOICE_NAMES])
    pa.add_argument("--perplexity", action="store_true", help="include optional LM perplexity")
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(func=cmd_analyze)

    pd = sub.add_parser("detect", help="estimate the probability text is AI-generated")
    pd.add_argument("file")
    pd.add_argument("--json", action="store_true")
    pd.add_argument("--no-classifier", action="store_true")
    pd.add_argument("--no-perplexity", action="store_true")
    pd.set_defaults(func=cmd_detect)

    ph = sub.add_parser("humanize", help="rewrite text to read human-written")
    ph.add_argument("file")
    ph.add_argument("-o", "--out")
    ph.add_argument(
        "--provider", default="chain",
        help="chain | gemini | groq | mistral | ollama | mock (default: chain)",
    )
    ph.add_argument("--model", default=None)
    ph.add_argument("--voice", default="auto", choices=["auto", *VOICE_NAMES])
    ph.add_argument("--candidates", type=int, default=None)
    ph.add_argument("--iterations", type=int, default=None)
    ph.add_argument("--target", type=float, default=None)
    ph.add_argument(
        "--no-detector", action="store_true",
        help="disable detector-in-the-loop sentence surgery (faster, no ML model needed)",
    )
    ph.add_argument("--json", action="store_true")
    ph.set_defaults(func=cmd_humanize)

    pe = sub.add_parser(
        "extractive",
        help="select human-written sentences from a local corpus (never calls an LLM)",
    )
    pe.add_argument("file")
    pe.add_argument("--corpus", required=True, help="JSONL with 'text' rows, or a folder of .txt files")
    pe.add_argument("-o", "--out", default=None)
    pe.add_argument("--max-orig-share", type=float, default=0.15)
    pe.add_argument("--min-score", type=float, default=0.40)
    pe.add_argument("--json", action="store_true")
    pe.set_defaults(func=cmd_extractive)

    pu = sub.add_parser(
        "universal",
        help="tiered humanizer: corpus retrieval -> word-choice -> optional LLM (source-agnostic)",
    )
    pu.add_argument("file")
    pu.add_argument("--corpus", default=None, help="human corpus: JSONL with 'text' rows or a folder of .txt")
    pu.add_argument("--wiki", action="store_true", help="optional Wikipedia enrichment (failure is non-fatal)")
    pu.add_argument("--wiki-title", default=None)
    pu.add_argument("--llm-provider", default=None, choices=["chain", "gemini", "groq", "mistral", "ollama", "mock"])
    pu.add_argument("--model", default=None)
    pu.add_argument("--max-orig-share", type=float, default=0.15)
    pu.add_argument("-o", "--out", default=None)
    pu.add_argument("--json", action="store_true")
    pu.set_defaults(func=cmd_universal)

    pb = sub.add_parser("bench", help="run detector / humanizer benchmark on a JSONL dataset")
    pb.add_argument("--data", required=True)
    pb.add_argument("--humanize", action="store_true")
    pb.add_argument("--provider", default="mock")
    pb.add_argument("--model", default=None)
    pb.add_argument("--limit", type=int, default=None)
    pb.add_argument("--candidates", type=int, default=2)
    pb.add_argument("--iterations", type=int, default=1)
    pb.add_argument("--target", type=float, default=72.0)
    pb.add_argument("--out", default=None)
    pb.add_argument("--json", action="store_true")
    pb.set_defaults(func=cmd_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    if os.environ.get("VERITAS_NO_DOTENV") != "1":
        load_dotenv()
    args = build_parser().parse_args(argv)
    if args.command == "humanize":
        s = Settings.from_env()
        if args.candidates is None:
            args.candidates = s.candidates
        if args.iterations is None:
            args.iterations = s.max_iterations
        if args.target is None:
            args.target = s.target_score
    try:
        return args.func(args)
    except (ValueError, ProviderError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
