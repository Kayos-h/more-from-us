"""Extractive "human-anchor" humanizer: SELECT human-written sentences, never generate text.

Why this exists (see bench/reports/ZEROGPT_RESULTS.md):
  * LLM-generated text was flagged by ZeroGPT in every test (100%) regardless of model,
    temperature, style, translation or rule-based edits.
  * Genuinely human-written sentences passed (0%), and the score scaled with the share
    of AI-ish text.
  * So this humanizer does NOT call any LLM. For each source sentence it retrieves
    candidate human-written sentences from a local corpus (the user's own writing,
    Wikipedia, Gutenberg, ...), scores them with a small trained selector, and assembles
    the result while keeping only a capped share of the original sentences.

No third-party dependencies: inverted index + idf-weighted cosine are pure Python.
`sentence-transformers` (optional) adds semantic retrieval when installed.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..analyzer.metrics import content_words
from ..core.text import split_blocks, split_sentences

SELECTOR_PATH = Path(__file__).with_name("selector.json")
SELECTOR_FEATURES = ["cosine", "jaccard", "len_fit"]


@dataclass
class ExtractiveResult:
    text: str
    coverage: float                      # share of source sentences replaced by human-written spans
    orig_char_share: float               # share of characters that are original (AI-ish) sentences
    kept_original: list[str] = field(default_factory=list)
    dropped_original: list[str] = field(default_factory=list)
    replacements: list[dict] = field(default_factory=list)
    corpus_size: int = 0
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def load_corpus(path) -> list[dict]:
    """Load a human corpus: JSONL rows with 'text' (+ optional 'source') or a folder of .txt files."""
    p = Path(path)
    rows: list[dict] = []
    if p.is_dir():
        for f in sorted(p.glob("*.txt")):
            rows.append({"text": f.read_text(encoding="utf-8", errors="replace"), "source": f.name})
        return rows
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get("text") if isinstance(obj, dict) else str(obj)
            if text:
                rows.append({"text": text, "source": str(obj.get("source", p.name)) if isinstance(obj, dict) else p.name})
    return rows


class ExtractiveHumanizer:
    """Retrieval + selector + compose. Never generates words with a language model."""

    def __init__(
        self,
        corpus=None,
        *,
        max_orig_share: float = 0.15,
        min_score: float = 0.40,
        min_jaccard: float = 0.30,
        min_cosine: float = 0.30,
        top_k: int = 8,
        min_candidate_len: int = 25,
        max_candidate_len: int = 420,
        selector: dict | None = None,
    ) -> None:
        self.max_orig_share = float(max_orig_share)
        if not (0.0 <= self.max_orig_share <= 1.0):
            raise ValueError("max_orig_share must be in [0, 1]")
        self.min_score = float(min_score)
        self.min_jaccard = float(min_jaccard)
        self.min_cosine = float(min_cosine)
        self.top_k = int(top_k)
        self.min_candidate_len = int(min_candidate_len)
        self.max_candidate_len = int(max_candidate_len)
        self.sentences: list[str] = []
        self.sources: list[str] = []
        self._tokens: list[Counter] = []
        self._inv: dict[str, list[int]] = {}
        self._df: Counter = Counter()
        self.idf: dict[str, float] = {}
        self.selector = selector if selector is not None else self._load_selector()
        if corpus:
            self.add_corpus(corpus)

    # ------------------------------------------------------------------ index
    def _load_selector(self) -> dict | None:
        try:
            cal = json.loads(Path(SELECTOR_PATH).read_text(encoding="utf-8"))
            if "weights" in cal and "bias" in cal:
                return cal
        except Exception:
            pass
        return None

    def add_corpus(self, rows) -> None:
        if isinstance(rows, (str, os.PathLike)):
            rows = load_corpus(rows)
        for r in rows:
            text = r["text"] if isinstance(r, dict) else str(r)
            src = str(r.get("source", "corpus")) if isinstance(r, dict) else "corpus"
            self._add_text_raw(text, src)
        self._refresh_idf()

    def add_text(self, text: str, source: str = "corpus") -> None:
        self._add_text_raw(text, source)
        self._refresh_idf()

    def _add_text_raw(self, text: str, source: str = "corpus") -> None:
        for s in split_sentences(text):
            s = s.strip()
            if not (self.min_candidate_len <= len(s) <= self.max_candidate_len):
                continue
            toks = Counter(content_words(s))
            if len(toks) < 3 or len(toks) > 70:
                continue
            idx = len(self.sentences)
            self.sentences.append(s)
            self.sources.append(source)
            self._tokens.append(toks)
            for t in toks:
                self._inv.setdefault(t, []).append(idx)
            self._df.update(toks.keys())

    def _refresh_idf(self) -> None:
        n = max(1, len(self.sentences))
        self.idf = {t: math.log((n + 1.0) / (df + 1.0)) + 1.0 for t, df in self._df.items()}

    # ---------------------------------------------------------------- scoring
    def _wcos(self, a: Counter, b: Counter) -> float:
        """Proper idf-weighted cosine similarity of two token-count vectors (1.0 = identical)."""
        inter = a.keys() & b.keys()
        if not inter:
            return 0.0
        dot = sum((self.idf.get(t, 1.0) ** 2) * a[t] * b[t] for t in inter)
        na = math.sqrt(sum((self.idf.get(t, 1.0) * v) ** 2 for t, v in a.items()))
        nb = math.sqrt(sum((self.idf.get(t, 1.0) * v) ** 2 for t, v in b.items()))
        return dot / (na * nb) if na and nb else 0.0

    @staticmethod
    def _jaccard(a: Counter, b: Counter) -> float:
        sa, sb = a.keys(), b.keys()
        union = len(sa | sb)
        return len(sa & sb) / union if union else 0.0

    @staticmethod
    def _len_fit(src_s: str, cand_s: str) -> float:
        ratio = max(len(src_s), len(cand_s)) / max(1, min(len(src_s), len(cand_s)))
        return max(0.0, 1.0 - (ratio - 1.0) / 2.0)

    def features(self, src_tokens: Counter, cand_tokens: Counter, src_s: str, cand_s: str) -> list[float]:
        return [self._wcos(src_tokens, cand_tokens), self._jaccard(src_tokens, cand_tokens), self._len_fit(src_s, cand_s)]

    def _score(self, feats: list[float]) -> float:
        if self.selector:
            w = self.selector["weights"]
            z = float(self.selector["bias"]) + sum(float(w.get(f, 0.0)) * v for f, v in zip(SELECTOR_FEATURES, feats))
            return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
        # heuristic fallback when no trained selector is present
        return 0.50 * feats[0] + 0.35 * feats[1] + 0.15 * feats[2]

    def _retrieve(self, src_tokens: Counter, k: int) -> list[int]:
        if not self._inv:
            return []
        overlap: Counter = Counter()
        for t, cnt in src_tokens.items():
            posting = self._inv.get(t)
            if not posting:
                continue
            w = self.idf.get(t, 1.0) * min(cnt, 3)
            for idx in posting[:4000]:
                overlap[idx] += w
        if not overlap:
            return []
        return [idx for idx, _ in overlap.most_common(max(k * 4, 16))]

    # --------------------------------------------------------------- rewrite
    def rewrite(self, text: str) -> ExtractiveResult:
        if not text or not text.strip():
            raise ValueError("text is empty")
        blocks = split_blocks(text)
        # per block: list of [sentence, is_original]
        plan: list[list[list]] = []
        replacements: list[dict] = []
        kept: list[str] = []
        total_sents = 0
        for block in blocks:
            items: list[list] = []
            for s in split_sentences(block):
                s = s.strip()
                if not s:
                    continue
                total_sents += 1
                toks = Counter(content_words(s))
                best = None
                if len(toks) >= 3 and self.sentences:
                    for idx in self._retrieve(toks, self.top_k):
                        cand = self.sentences[idx]
                        feats = self.features(toks, self._tokens[idx], s, cand)
                        if feats[1] < self.min_jaccard or feats[0] < self.min_cosine:
                            continue  # guards BEFORE argmax: a lower-scoring valid candidate may exist
                        sc = self._score(feats)
                        if sc < self.min_score:
                            continue
                        if best is None or sc > best[0]:
                            best = (sc, idx, feats)
                if best is not None:
                    cand = self.sentences[best[1]]
                    items.append([cand, False])
                    replacements.append({
                        "source_sentence": s,
                        "selected": cand,
                        "score": round(best[0], 3),
                        "features": [round(x, 3) for x in best[2]],
                        "corpus_source": self.sources[best[1]],
                    })
                else:
                    items.append([s, True])
                    kept.append(s)
            plan.append(items)

        coverage = len(replacements) / total_sents if total_sents else 0.0

        def assemble(rpl: list[list[list]]) -> str:
            out_blocks = []
            for items in rpl:
                if not items:
                    continue
                out_blocks.append(" ".join(it[0] for it in items))
            sep = "\n\n" if len(out_blocks) > 1 else " "
            return sep.join(out_blocks).strip()

        joined = assemble(plan)
        total_chars = sum(len(it[0]) for items in plan for it in items)
        kept_chars = sum(len(it[0]) for items in plan for it in items if it[1])
        orig_share = kept_chars / max(1, total_chars)
        dropped: list[str] = []
        note = ""

        # Cap how much non-corpus text remains.  Want kept' / (corpus + kept') <= p
        #  ->  kept' <= p * corpus / (1 - p).  Drop longest originals by POSITION (duplicate-safe).
        if replacements and orig_share > self.max_orig_share:
            corpus_chars = max(0, total_chars - kept_chars)
            budget = int(self.max_orig_share * corpus_chars / max(1e-9, 1.0 - self.max_orig_share))
            pool = sorted(
                [(len(it[0]), bi, ii) for bi, items in enumerate(plan)
                 for ii, it in enumerate(items) if it[1]],
                reverse=True,
            )
            to_drop: set[tuple[int, int]] = set()
            cur = kept_chars
            for ln, bi, ii in pool:
                if cur <= budget:
                    break
                to_drop.add((bi, ii))
                cur -= ln
            for bi, items in enumerate(plan):
                kept_items = []
                for ii, it in enumerate(items):
                    if (bi, ii) in to_drop:
                        dropped.append(it[0])
                    else:
                        kept_items.append(it)
                plan[bi] = kept_items
            joined = assemble(plan)
            kept = [it[0] for items in plan for it in items if it[1]]
            orig_share = sum(len(x) for x in kept) / max(1, len(joined))
            if dropped:
                note = f"dropped {len(dropped)} original sentence(s) to respect max_orig_share={self.max_orig_share}"
        if not replacements:
            note = "corpus coverage too low: nothing was replaced (original kept as-is)"

        return ExtractiveResult(
            text=joined,
            coverage=round(coverage, 4),
            orig_char_share=round(orig_share, 4),
            kept_original=kept,
            dropped_original=dropped,
            replacements=replacements,
            corpus_size=len(self.sentences),
            note=note,
        )
