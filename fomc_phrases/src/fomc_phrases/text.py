"""Tokenise, mask, lemmatise and extract n-grams. Pure functions, no I/O.

The lemmatiser is rule-based so it runs with no downloaded models. Suffix
rules propose candidate lemmas ("continued" -> "continue", "continu"); a
candidate is accepted only if it occurs as a word form in the corpus
vocabulary, else the word is left as is. Irregular forms and words to leave
alone come from config.yaml.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
NUM_TOKEN, MONTH_TOKEN = "<num>", "<month>"

_MONTH_RX = re.compile(
    r"\b(January|February|March|April|June|July|August|September|October|November|December)\b"
    r"|\bMay\b(?=,?\s+\d)")
# "May" is a month only after a temporal preposition ("met in May") or before a number.
_MAY_RX = re.compile(r"\b(in|of|since|late|early|mid|by|through|until)(\s+|-)May\b")
# 5-3/4, 1/4, 0.25, 2,000, $40, 2015, 4%
_NUM_RX = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?(?:[- ]\d+/\d+|/\d+)?%?")  # also "4 3/4"
_TOKEN_RX = re.compile(r"<num>|<month>|[a-z]+")


def tokenize(sentence: str, lowercase: bool = True, mask_numbers: bool = True,
             mask_months: bool = True) -> list[str]:
    s = sentence
    if mask_months:
        s = _MONTH_RX.sub(" " + MONTH_TOKEN + " ", s)
        s = _MAY_RX.sub(lambda m: f"{m.group(1)}{m.group(2)} {MONTH_TOKEN} ", s)
    if mask_numbers:
        s = _NUM_RX.sub(" " + NUM_TOKEN + " ", s)
    s = re.sub(r"'s\b", "", s)  # possessive: "Committee's" -> "Committee"
    if lowercase:
        s = s.lower()
    return _TOKEN_RX.findall(s)


class Lemmatizer:
    def __init__(self, vocab: Iterable[str], irregular: dict[str, str] | None = None,
                 keep: Iterable[str] = (), min_len: int = 4):
        self.vocab = set(vocab)
        self.irregular = irregular or {}
        self.keep = set(keep)
        self.min_len = min_len
        self._cache: dict[str, str] = {}

    def _candidates(self, w: str) -> list[str]:
        c: list[str] = []
        if w.endswith("ies") and len(w) > 4:
            c.append(w[:-3] + "y")
        if w.endswith("ied") and len(w) > 4:
            c.append(w[:-3] + "y")
        if w.endswith("ing") and len(w) > 5:
            stem = w[:-3]
            if len(stem) >= 3:
                c.append(stem)
            c.append(stem + "e")
            if len(stem) > 3 and stem[-1] == stem[-2]:
                c.append(stem[:-1])  # planning -> plan
        if w.endswith("ed") and len(w) >= 4:
            c += [w[:-1], w[:-2]]  # increased -> increase, expanded -> expand
            if len(w) > 5 and w[-3] == w[-4]:
                c.append(w[:-3])  # planned -> plan
        if w.endswith("es") and len(w) > 4:
            c += [w[:-1], w[:-2]]  # purchases -> purchase, pushes -> push
        elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
            c.append(w[:-1])
        return c

    def __call__(self, w: str) -> str:
        if w in self._cache:
            return self._cache[w]
        if w in self.irregular:
            out = self.irregular[w]
        elif w in self.keep or len(w) < self.min_len or w.startswith("<"):
            out = w
        else:
            out = next((c for c in self._candidates(w) if c in self.vocab and c != w), w)
        self._cache[w] = out
        return out


def ngrams(tokens: list[str], n_min: int, n_max: int) -> list[str]:
    """All n-grams (space-joined) within one sentence, n_min <= n <= n_max."""
    return [" ".join(tokens[i:i + n]) for n in range(n_min, n_max + 1)
            for i in range(len(tokens) - n + 1)]
