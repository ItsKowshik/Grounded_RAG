"""Tokenisation helpers shared by the retrievers and the groundedness check."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from how i if in into is it its
    my of on or so that the their them then there these they this to up was what
    when where which who why will with you your should would could about after
    before than too very not no yes also any all more most some such own""".split()
)


def stem(word: str) -> str:
    """Very light suffix stripping. Good enough to match plurals and -ing/-ed forms."""
    word = word.replace("'s", "")
    for suffix in ("ations", "ation", "ings", "ing", "edly", "ed", "ies", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "ies":
                return word[: -len(suffix)] + "y"
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords, stem."""
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by whitespace."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]
