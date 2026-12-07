"""Retrievers: BM25, TF-IDF, optional dense (sentence-transformers), and rank fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .corpus import Chunk
from .text import tokenize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[Hit]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.index_text) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]


class TfidfRetriever:
    """Cosine similarity over TF-IDF vectors. Scores are in [0, 1], which makes them
    usable as a rough evidence signal for the refusal threshold."""

    name = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        self._matrix = self._vec.fit_transform([c.index_text for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self._vec.transform([query])
        scores = (self._matrix @ q.T).toarray().ravel()
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]


class DenseRetriever:
    """Dense retrieval with a sentence-transformers model (default: E5-small-v2).

    Optional: needs `pip install sentence-transformers` and a model download. E5 models
    expect the 'query: ' and 'passage: ' prefixes, which are added here.
    """

    name = "dense"

    def __init__(self, chunks: list[Chunk], model_name: str = "intfloat/e5-small-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "DenseRetriever needs sentence-transformers: pip install sentence-transformers"
            ) from exc
        self.chunks = chunks
        self._model = SentenceTransformer(model_name)
        self._emb = self._model.encode(
            [f"passage: {c.index_text}" for c in chunks], normalize_embeddings=True
        )

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self._model.encode([f"query: {query}"], normalize_embeddings=True)[0]
        scores = self._emb @ q
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]


class HybridRetriever:
    """Reciprocal rank fusion (Cormack et al., 2009) over any list of retrievers."""

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, pool: int = 20):
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.pool = pool
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def search(self, query: str, k: int = 5) -> list[Hit]:
        fused: dict[tuple[str, int], float] = {}
        by_key: dict[tuple[str, int], Chunk] = {}
        for retriever in self.retrievers:
            for rank, hit in enumerate(retriever.search(query, self.pool), start=1):
                key = (hit.chunk.doc_id, hit.chunk.chunk_id)
                by_key[key] = hit.chunk
                fused[key] = fused.get(key, 0.0) + 1.0 / (self.rrf_k + rank)
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [Hit(by_key[key], score) for key, score in ranked]


def dedupe_by_doc(hits: list[Hit]) -> list[str]:
    """Doc ids in rank order, first occurrence only. Used for doc-level evaluation."""
    seen: list[str] = []
    for h in hits:
        if h.chunk.doc_id not in seen:
            seen.append(h.chunk.doc_id)
    return seen
