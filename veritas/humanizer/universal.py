"""Universal humanizer: tiered, source-agnostic pipeline with fidelity + length guards.

Per source sentence, tries in order:
  1. corpus  - a close human-written sentence from the supplied corpus(es) (ExtractiveHumanizer
               retrieval + trained selector + overlap guards + semantic embedding gate + facts gate).
               Optional Wikipedia enrichment can add sentences first; any failure there is noted
               and skipped, never fatal.
  2. word-choice - human-pattern word selection (WordChoiceHumanizer: WordNet synonym candidates
               attested in human bigrams on both sides, chosen by human bigram LM log-prob).
  3. llm     - only if an LLM provider is supplied: rewrite the sentence with fact constraints.
  4. kept    - final fallback: original sentence stays.

GUARDS (post-composition), because a humanized text must still SAY THE SAME THING:
  * length  : output word count must stay within [min_len_ratio, max_len_ratio] of the input
              (default 0.60 - 1.20: a 100-word essay stays ~60-120 words)
  * meaning : content-word recall of the input must be >= min_content_recall (default 0.55)
  * facts   : no number / URL / email / citation / quote from the input may go missing
  * semantic: corpus candidates must clear an embedding similarity gate (min_embed, default 0.50)
  Violations revert the lowest-score replacement back to the original sentence; if constraints
  still fail the result is flagged `faithful=False` and the reason is reported (never hidden).
"""
from __future__ import annotations

import json
import math
import os
import threading
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field

from ..analyzer.metrics import content_words
from ..core.text import split_blocks, split_sentences, word_count
from .extractive import ExtractiveHumanizer
from .factlock import Facts, extract_facts, missing_facts
from .pattern import WordChoiceHumanizer

_WIKI_API = "https://en.wikipedia.org/w/api.php"
_EMB = None
_EMB_TRIED = False
_EMB_LOCK = threading.Lock()


def _get_embedder():
    """Lazy MiniLM embedder; None when sentence-transformers is unavailable or disabled."""
    global _EMB, _EMB_TRIED
    if _EMB_TRIED:
        return _EMB
    with _EMB_LOCK:
        if _EMB_TRIED:
            return _EMB
        _EMB_TRIED = True
        if os.environ.get("VERITAS_USE_EMBEDDINGS", "1") == "0":
            _EMB = None
            return _EMB
        try:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
            name = os.environ.get("VERITAS_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
            _EMB = SentenceTransformer(name)
        except Exception:
            _EMB = None
    return _EMB


def _emb_matrix(emb, texts: list[str]):
    vecs = emb.encode(texts, normalize_embeddings=True)
    try:
        import numpy as np  # noqa: PLC0415
        v = np.asarray(vecs, dtype=float)
        return v @ v.T
    except Exception:
        # pure-python fallback
        def dot(a, b):
            return sum(float(x) * float(y) for x, y in zip(a, b))
        return [[dot(a, b) for b in vecs] for a in vecs]


def _hard_missing(source: str, candidate: str) -> list[str]:
    """Hard facts (numbers/urls/emails/citations/quotes, and proper-noun entities) present in source
    but absent from candidate."""
    f = extract_facts(source)
    hard = Facts(numbers=f.numbers, urls=f.urls, emails=f.emails, citations=f.citations,
                 quotes=f.quotes, entities=f.entities)
    if hard.is_empty():
        return []
    return [m["item"] for m in missing_facts(hard, candidate)]


def fetch_wiki_text(query: str, timeout: float = 12.0) -> tuple[str, str]:
    """Best-effort Wikipedia lookup: (title, extract). Tries direct title, then search.
    Returns ("", "") if nothing is found. Callers must treat failures as non-fatal."""
    headers = {"User-Agent": "veritas-research/0.1 (local research)"}

    def _extract(title: str) -> tuple[str, str]:
        url = (_WIKI_API + "?action=query&prop=extracts&explaintext=1&format=json&redirects=1&titles="
               + urllib.parse.quote(title))
        req = urllib.request.Request(url, headers=headers)
        d = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        for p in d["query"]["pages"].values():
            ex = p.get("extract", "") or ""
            if len(ex) > 200:
                return p.get("title", title), ex
        return "", ""

    title, ex = _extract(query)
    if ex:
        return title, ex
    url = (_WIKI_API + "?action=query&list=search&format=json&srlimit=1&srsearch=" + urllib.parse.quote(query))
    req = urllib.request.Request(url, headers=headers)
    d = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    hits = d.get("query", {}).get("search", [])
    if not hits:
        return "", ""
    return _extract(hits[0]["title"])


def _content_cosine(a: str, b: str) -> float:
    ca, cb = Counter(content_words(a)), Counter(content_words(b))
    if not ca or not cb:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in ca.keys() & cb.keys())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class UniversalResult:
    text: str
    coverage: float                  # share of sentences replaced by human-corpus sentences
    orig_char_share: float           # share of characters not from the human corpus (kept/word-choice/llm)
    length_ratio: float = 1.0        # output words / input words
    word_count_in: int = 0
    word_count_out: int = 0
    content_recall: float = 1.0      # share of input content words present in output
    missing_facts: list[str] = field(default_factory=list)
    faithful: bool = True            # length bounds + content recall + facts all satisfied
    embed_gate: bool = False         # True when the semantic embedding gate was active
    cap_relaxed: bool = False        # True when max_orig_share was not enforced to protect length/meaning
    kept_original: list[str] = field(default_factory=list)
    dropped_non_human: list[str] = field(default_factory=list)
    replacements: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    sources_used: dict[str, int] = field(default_factory=dict)
    corpus_size: int = 0
    notes: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class UniversalHumanizer:
    def __init__(
        self,
        corpus=None,
        *,
        max_orig_share: float = 0.15,
        min_score: float = 0.40,
        min_jaccard: float = 0.30,
        min_cosine: float = 0.30,
        min_embed: float = 0.60,
        min_sentence_recall: float = 0.90,
        min_len_ratio: float = 0.60,
        max_len_ratio: float = 1.20,
        min_content_recall: float = 0.55,
        word_choice: WordChoiceHumanizer | None = None,
        llm_provider=None,
        wiki_fetch: bool = False,
        wiki_title: str | None = None,
        use_embeddings: bool = True,
    ) -> None:
        self.ext = ExtractiveHumanizer(
            corpus, max_orig_share=1.0, min_score=min_score,
            min_jaccard=min_jaccard, min_cosine=min_cosine,
        )
        self.word_choice = word_choice
        self.llm_provider = llm_provider
        self.max_orig_share = float(max_orig_share)
        if not (0.0 <= self.max_orig_share <= 1.0):
            raise ValueError("max_orig_share must be in [0, 1]")
        self.min_embed = float(min_embed)
        self.min_sentence_recall = float(min_sentence_recall)
        self.min_len_ratio = float(min_len_ratio)
        self.max_len_ratio = float(max_len_ratio)
        self.min_content_recall = float(min_content_recall)
        self.wiki_fetch = bool(wiki_fetch)
        self.wiki_title = wiki_title
        self.use_embeddings = bool(use_embeddings)
        self._wiki_done = False
        self.notes: list[str] = []

    # ------------------------------------------------------------ wiki tier (optional)
    def _maybe_add_wiki(self, text: str, notes: list[str]) -> None:
        if not self.wiki_fetch or self._wiki_done:
            return
        self._wiki_done = True
        query = self.wiki_title or " ".join(text.split()[:10])
        try:
            title, ex = fetch_wiki_text(query)
            if ex and len(ex) > 150:
                n0 = len(self.ext.sentences)
                self.ext.add_text(ex, "wiki:" + title)
                notes.append(f"wiki corpus added: {title} (+{len(self.ext.sentences) - n0} sentences)")
            else:
                notes.append("wiki lookup returned nothing — continuing without it")
        except Exception as e:  # noqa: BLE001 - wiki is optional enrichment, never fatal
            notes.append(f"wiki lookup failed ({str(e)[:80]}) — continuing without it")

    # ------------------------------------------------------------ llm tier (optional)
    def _llm_sentence(self, sentence: str, notes: list[str]) -> str | None:
        if self.llm_provider is None:
            return None
        msgs = [
            {"role": "system", "content": (
                "Rewrite the user's single sentence so it sounds like a real person wrote it: "
                "plain words, direct verbs, natural contractions, uneven rhythm, no AI clichés "
                "(delve, tapestry, testament, furthermore, moreover, crucial, in conclusion). "
                "Keep every fact, name, number and the meaning exactly. Output only the sentence."
            )},
            {"role": "user", "content": sentence},
        ]
        try:
            raw = self.llm_provider.generate(msgs, temperature=0.9, max_tokens=max(200, len(sentence.split()) * 3))
        except Exception as e:  # noqa: BLE001
            notes.append(f"llm error: {str(e)[:80]}")
            return None
        out = " ".join(str(raw).split()).strip().strip('"').strip()
        if not out or len(out) < 8:
            return None
        ratio = len(out.split()) / max(1, len(sentence.split()))
        if not (0.55 <= ratio <= 1.8) or _content_cosine(sentence, out) < 0.45:
            return None
        return out

    # ------------------------------------------------------------ main
    def rewrite(self, text: str) -> UniversalResult:
        if not text or not text.strip():
            raise ValueError("text is empty")
        notes: list[str] = []
        self._maybe_add_wiki(text, notes)
        blocks = split_blocks(text)
        in_words = max(1, word_count(text))
        emb = _get_embedder() if self.use_embeddings else None

        plan: list[list[dict]] = []
        total = 0
        for block in blocks:
            items: list[dict] = []
            for s in split_sentences(block):
                s = s.strip()
                if not s:
                    continue
                total += 1
                # heading-like lines (short, no terminal punctuation) are never replaced
                if word_count(s) <= 8 and not s.rstrip().endswith((".", "!", "?")):
                    items.append({"text": s, "original": s, "kind": "kept", "score": 0.0})
                    continue
                toks = Counter(content_words(s))
                chosen = None
                if len(toks) >= 3 and self.ext.sentences:
                    passers = []
                    src_tok_total = max(1, sum(toks.values()))
                    for idx in self.ext._retrieve(toks, self.ext.top_k):
                        cand = self.ext.sentences[idx]
                        if _hard_missing(s, cand):
                            continue  # candidate would drop a number/name/quote/citation
                        ctoks = self.ext._tokens[idx]
                        inter = sum(min(toks[k], ctoks[k]) for k in toks.keys() & ctoks.keys())
                        if inter / src_tok_total < self.min_sentence_recall:
                            continue  # per-sentence content loss too large
                        feats = self.ext.features(toks, ctoks, s, cand)
                        sc = self.ext._score(feats)
                        if (sc >= self.ext.min_score and feats[1] >= self.ext.min_jaccard
                                and feats[0] >= self.ext.min_cosine):
                            passers.append((sc, idx, feats))
                    passers.sort(key=lambda t: -t[0])
                    if passers and emb is not None:
                        texts = [s] + [self.ext.sentences[i] for _, i, _ in passers]
                        sim_mat = _emb_matrix(emb, texts)
                        for k, (sc, idx, feats) in enumerate(passers, start=1):
                            sim = float(sim_mat[0][k])
                            if sim >= self.min_embed:
                                chosen = (sc, idx, feats, sim)
                                break
                    elif passers:
                        sc, idx, feats = passers[0]
                        chosen = (sc, idx, feats, None)
                if chosen is not None:
                    sc, idx, feats, sim = chosen
                    cand = self.ext.sentences[idx]
                    rep = {"source_sentence": s, "selected": cand, "score": round(sc, 3),
                           "features": [round(x, 3) for x in feats],
                           "embed": None if sim is None else round(sim, 3),
                           "corpus_source": self.ext.sources[idx]}
                    items.append({"text": cand, "original": s, "kind": "corpus", "score": sc, "rep": rep})
                    continue

                wc = None
                if self.word_choice is not None:
                    try:
                        wc = self.word_choice.improve_sentence(s)
                    except Exception as e:  # noqa: BLE001
                        notes.append(f"word-choice error: {str(e)[:60]}")
                if wc and wc.get("edits") and not _hard_missing(s, wc["text"]):
                    items.append({"text": wc["text"], "original": s, "kind": "word-choice", "score": 0.0})
                    continue

                llm_out = self._llm_sentence(s, notes)
                if llm_out and not _hard_missing(s, llm_out):
                    items.append({"text": llm_out, "original": s, "kind": "llm", "score": 0.0})
                    continue

                items.append({"text": s, "original": s, "kind": "kept", "score": 0.0})
            plan.append(items)

        def assemble(p: list[list[dict]]) -> str:
            out_blocks = [" ".join(it["text"] for it in items) for items in p if items]
            return ("\n\n" if len(out_blocks) > 1 else " ").join(out_blocks).strip()

        src_cc = Counter(content_words(text))

        def metrics(p: list[list[dict]]):
            j = assemble(p)
            ow = word_count(j)
            ratio = ow / in_words
            occ = Counter(content_words(j))
            inter = sum(min(src_cc[k], occ[k]) for k in src_cc.keys() & occ.keys())
            den = sum(src_cc.values())
            recall = inter / den if den else 1.0   # tiny inputs with no content words: nothing to lose
            return j, ratio, recall

        joined, ratio, recall = metrics(plan)

        # ---- Guard 1: revert lowest-score replacements while length/meaning guards fail
        reverts = 0
        while ratio > self.max_len_ratio or ratio < self.min_len_ratio or recall < self.min_content_recall:
            rev = [it for items in plan for it in items if it["kind"] != "kept"]
            if not rev:
                break
            low = min(rev, key=lambda it: it["score"])
            low["text"] = low["original"]
            low["kind"] = "kept"
            low["reverted"] = True
            reverts += 1
            joined, ratio, recall = metrics(plan)
        if reverts:
            notes.append(f"reverted {reverts} replacement(s) to protect length/meaning")

        sources = Counter(it["kind"] for items in plan for it in items)

        # ---- Guard 2: optional non-corpus cap, only if it does not break the guards
        def non_corpus_chars(p: list[list[dict]]) -> int:
            return sum(len(it["text"]) for items in p for it in items if it["kind"] != "corpus")

        dropped: list[str] = []
        cap_relaxed = False
        if sources["corpus"] > 0 and non_corpus_chars(plan) / max(1, len(joined)) > self.max_orig_share:
            sim_plan = [[dict(it) for it in items] for items in plan]
            # want nc' / (corpus + nc') <= p  ->  nc' <= p * corpus / (1 - p)
            corpus_chars = sum(len(it["text"]) for items in sim_plan for it in items if it["kind"] == "corpus")
            budget = int(max(0.0, self.max_orig_share * corpus_chars / max(1e-9, 1.0 - self.max_orig_share)))
            pool = sorted(
                [(len(it["text"]), bi, ii) for bi, items in enumerate(sim_plan)
                 for ii, it in enumerate(items) if it["kind"] != "corpus"],
                reverse=True,
            )
            cur = non_corpus_chars(sim_plan)
            to_drop: set[tuple[int, int]] = set()
            for ln, bi, ii in pool:
                if cur <= budget:
                    break
                to_drop.add((bi, ii))
                cur -= ln
            for bi, items in enumerate(sim_plan):
                sim_plan[bi] = [it for ii, it in enumerate(items) if (bi, ii) not in to_drop]
            sj, sratio, srecall = metrics(sim_plan)
            if (sratio >= self.min_len_ratio and srecall >= self.min_content_recall
                    and not _hard_missing(text, sj)):
                dropped = [it["original"] for bi, items in enumerate(plan)
                           for ii, it in enumerate(items) if (bi, ii) in to_drop]
                plan = sim_plan
                joined, ratio, recall = sj, sratio, srecall
                sources = Counter(it["kind"] for items in plan for it in items)
            else:
                cap_relaxed = True
                notes.append("max_orig_share cap relaxed: respecting it would break length/meaning guards")

        # ---- final metrics & faithfulness
        missing = _hard_missing(text, joined)
        faithful = (
            self.min_len_ratio - 1e-9 <= ratio <= self.max_len_ratio + 1e-9
            and recall >= self.min_content_recall - 1e-9
            and not missing
        )
        nc = non_corpus_chars(plan)
        coverage = sources["corpus"] / total if total else 0.0
        orig_share = nc / max(1, len(joined))
        replacements = [it["rep"] for items in plan for it in items if it["kind"] == "corpus"]
        decisions = []
        for items in plan:
            for it in items:
                d = {"kind": it["kind"], "before": it["original"], "after": it["text"]}
                if it.get("reverted"):
                    d["reverted"] = True
                decisions.append(d)
        kept_after = [it["text"] for items in plan for it in items if it["kind"] == "kept"]

        notes_local = notes
        note = ""
        if dropped:
            note = f"dropped {len(dropped)} non-corpus sentence(s) to respect max_orig_share={self.max_orig_share}"
        if sources["corpus"] == 0:
            extra = "corpus coverage too low: no sentence was replaced by a human-corpus sentence"
            note = f"{note}; {extra}" if note else extra
        if cap_relaxed:
            extra = f"max_orig_share={self.max_orig_share} not enforced (protecting length/meaning); non-corpus share {orig_share:.1%}"
            note = f"{note}; {extra}" if note else extra

        return UniversalResult(
            text=joined,
            coverage=round(coverage, 4),
            orig_char_share=round(orig_share, 4),
            length_ratio=round(ratio, 3),
            word_count_in=in_words,
            word_count_out=word_count(joined),
            content_recall=round(recall, 4),
            missing_facts=missing,
            faithful=bool(faithful),
            embed_gate=emb is not None,
            cap_relaxed=cap_relaxed,
            kept_original=kept_after,
            dropped_non_human=dropped,
            replacements=replacements,
            decisions=decisions,
            sources_used=dict(sources),
            corpus_size=len(self.ext.sentences),
            notes=notes_local,
            note=note,
        )
