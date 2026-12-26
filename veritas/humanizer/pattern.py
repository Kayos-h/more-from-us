"""Word-choice fallback: select better words using statistics of pre-2022 human writing.

When no human-written sentence in the corpus covers a claim (coverage gap), an LLM-ish
sentence still has to be fixed. Instead of generating, this module SELECTS words:

  * HumanPatternModel  - word bigram LM trained on human corpora (Wikipedia/Gutenberg/
                         news/PubMed). Scores how "human-patterned" a sentence is and
                         proposes context-fitting words that humans actually use there.
  * HumanLikenessClassifier - TF-IDF + logistic sentence classifier trained on
                         human sentences vs LLM/humanized sentences: a local proxy for
                         "what a detector sees" on a single sentence.
  * WordChoiceHumanizer - for each content word, candidates = WordNet synonyms that
                         occur in the human corpus vocabulary; pick the replacement that
                         maximises the human bigram log-probability while keeping the
                         sentence's meaning intact (synonyms only).

Train artifacts with `python training/train_pattern_model.py`.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

PATTERN_PATH = Path(__file__).with_name("pattern_model.json")
CLF_PATH = Path(__file__).with_name("human_clf.joblib")
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# Words that must never be produced as "synonym" targets (AI clichés / tell words).
AI_TELL_BLOCK = {
    "furthermore", "moreover", "additionally", "consequently", "notably", "thus", "hence",
    "therefore", "crucial", "delve", "tapestry", "testament", "landscape", "realm", "pivotal",
    "seamless", "robust", "leverage", "utilize", "foster", "myriad", "navigate", "profound",
    "comprehensive", "holistic", "underscore", "innovative", "vibrant", "elevate", "unlock",
    "empower", "embark", "paramount", "multifaceted", "intricate", "nuanced",
}


def _load_wordnet():
    try:
        from nltk.corpus import wordnet as wn  # noqa: PLC0415
        wn.synsets("word")
        return wn
    except Exception:
        return None


class HumanPatternModel:
    """Word bigram LM over human text with synonym candidate selection."""

    def __init__(self, data: dict | None = None, path=None) -> None:
        if data is None:
            p = Path(path) if path else PATTERN_PATH
            data = json.loads(p.read_text(encoding="utf-8"))
        self.uni: dict[str, int] = {str(k): int(v) for k, v in data.get("unigrams", {}).items()}
        self.bi: dict[str, int] = {str(k): int(v) for k, v in data.get("bigrams", {}).items()}
        self.vocab_size: int = int(data.get("vocab_size", max(1, len(self.uni))))
        self.total: int = int(data.get("total", sum(self.uni.values()) + 1))
        self._wn = _load_wordnet()

    def _pb(self, prev: str, w: str) -> float:
        """Bigram probability P(w | prev) with add-0.1 smoothing."""
        c_prev = self.uni.get(prev, 0)
        c = self.bi.get(prev + " " + w, 0)
        return (c + 0.1) / (c_prev + 0.1 * self.vocab_size + 1e-9)

    def logprob(self, tokens: list[str]) -> float:
        """Mean log-probability per token under the human bigram model (higher = more human-patterned)."""
        toks = [t.lower() for t in tokens]
        if not toks:
            return 0.0
        nll = -math.log((self.uni.get(toks[0], 0) + 0.1) / (self.total + 0.1 * self.vocab_size))
        for a, b in zip(toks, toks[1:]):
            nll -= math.log(self._pb(a, b))
        return -nll / len(toks)

    def synonyms_in_vocab(self, word: str, min_count: int = 5) -> list[str]:
        """WordNet synonyms of `word` that occur in the human corpus vocabulary."""
        wl = word.lower()
        out: set[str] = set()
        if self._wn is not None:
            for syn in self._wn.synsets(wl):
                for lem in syn.lemmas():
                    name = lem.name().lower()
                    if name != wl and " " not in name and "_" not in name and self.uni.get(name, 0) >= min_count:
                        out.add(name)
        return sorted(out)

    def improve(self, sentence: str, max_edits: int = 3, min_gain: float = 0.02) -> dict:
        """Greedy synonym selection maximising the human bigram log-probability."""
        words = _WORD.findall(sentence)
        if len(words) < 3:
            return {"text": sentence, "edits": [], "logprob_before": 0.0, "logprob_after": 0.0}
        tokens = [w.lower() for w in words]
        base_lp = self.logprob(tokens)
        cur = list(tokens)
        cur_lp = base_lp
        edits: list[dict] = []
        pos_map: dict[int, str] = {}
        for i, tok in enumerate(tokens):
            if len(edits) >= max_edits:
                break
            if len(tok) < 4 or self.uni.get(tok, 0) == 0 or tok in AI_TELL_BLOCK:
                continue
            prev = cur[i - 1] if i > 0 else None
            nxt = cur[i + 1] if i + 1 < len(cur) else None
            plural = tok.endswith("s") and not tok.endswith(("ss", "us", "is"))
            best: tuple[float, str] | None = None
            for cand in self.synonyms_in_vocab(tok):
                if cand in cur or cand in AI_TELL_BLOCK:
                    continue
                cand_plural = cand.endswith("s") and not cand.endswith(("ss", "us", "is"))
                if cand_plural != plural:      # keep number agreement
                    continue
                # only phrasings attested in human text on BOTH sides
                if prev and self.bi.get(prev + " " + cand, 0) < 1:
                    continue
                if nxt and self.bi.get(cand + " " + nxt, 0) < 1:
                    continue
                trial = list(cur)
                trial[i] = cand
                lp = self.logprob(trial)
                if best is None or lp > best[0]:
                    best = (lp, cand)
            if best is not None and best[0] - cur_lp >= min_gain:
                edits.append({"from": words[i], "to": best[1], "gain": round(best[0] - cur_lp, 4)})
                cur[i] = best[1]
                pos_map[i] = best[1]
                cur_lp = best[0]
        if not edits:
            return {"text": sentence, "edits": [], "logprob_before": round(base_lp, 4), "logprob_after": round(cur_lp, 4)}
        out_tokens = []
        for i, w in enumerate(words):
            if i in pos_map:
                new = pos_map[i]
                if w.isupper() and len(w) > 1:
                    out_tokens.append(new.upper())
                elif w[0].isupper() and not w[1:].isupper():
                    out_tokens.append(new.capitalize())
                else:
                    out_tokens.append(new)
            else:
                out_tokens.append(w)
        it = iter(out_tokens)
        rebuilt = _WORD.sub(lambda m: next(it, m.group(0)), sentence)
        return {"text": rebuilt, "edits": edits, "logprob_before": round(base_lp, 4), "logprob_after": round(cur_lp, 4)}


class HumanLikenessClassifier:
    """P(human) for a sentence/text; TF-IDF char n-grams + logistic regression (sklearn)."""

    def __init__(self, path=None) -> None:
        self.vec = None
        self.clf = None
        self.model = None
        p = Path(path) if path else CLF_PATH
        if not p.is_file():
            return
        try:
            import joblib  # noqa: PLC0415
            obj = joblib.load(p)
            if isinstance(obj, dict):
                self.vec, self.clf = obj.get("vec"), obj.get("clf")
            else:
                self.model = obj
        except Exception:
            self.vec = self.clf = self.model = None

    def p_human(self, text: str) -> float | None:
        try:
            if self.vec is not None and self.clf is not None:
                proba = self.clf.predict_proba(self.vec.transform([text]))[0]
                return float(proba[list(self.clf.classes_).index(1)])
            if self.model is not None:
                proba = self.model.predict_proba([text])[0]
                return float(proba[list(self.model.classes_).index(1)])
        except Exception:
            return None
        return None


class WordChoiceHumanizer:
    """Fallback for coverage gaps: synonym selection guided by human patterns + detector proxy."""

    def __init__(self, pattern: HumanPatternModel | None = None,
                 classifier: HumanLikenessClassifier | None = None, max_edits: int = 3) -> None:
        self.pattern = pattern or HumanPatternModel()
        self.clf = classifier if classifier is not None else HumanLikenessClassifier()
        self.max_edits = int(max_edits)

    def improve_sentence(self, sentence: str) -> dict:
        res = self.pattern.improve(sentence, max_edits=self.max_edits)
        res["p_human_before"] = self.clf.p_human(sentence)
        res["p_human_after"] = self.clf.p_human(res["text"])
        return res

    def improve_text(self, text: str) -> dict:
        """Improve every sentence, preserving whitespace/newlines/paragraph structure."""
        all_edits: list[dict] = []

        def _repl(m: "re.Match[str]") -> str:
            seg = m.group(0)
            core = seg.strip()
            if not core:
                return seg
            lead = seg[: len(seg) - len(seg.lstrip())]
            trail = seg[len(seg.rstrip()):]
            r = self.improve_sentence(core)
            if r["edits"]:
                all_edits.append({"sentence_before": core, "sentence_after": r["text"], "edits": r["edits"]})
                return lead + r["text"] + trail
            return seg

        out = re.sub(r"[^\n.!?]+(?:[.!?]+|$)", _repl, text)
        return {"text": out, "changed_sentences": len(all_edits), "edits": all_edits}
