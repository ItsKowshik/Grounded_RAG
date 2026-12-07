"""The RAG pipeline: retrieve, check the evidence, generate, validate citations."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .corpus import Chunk, load_corpus
from .generate import (
    ExtractiveGenerator,
    GenerationError,
    Generator,
    drop_invalid_citations,
    grounded_fraction,
    make_generator,
)
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    Hit,
    Retriever,
    TfidfRetriever,
)

REFUSAL = "I don't have enough information in the provided documents to answer that."
DEFAULT_MIN_EVIDENCE = 0.15


@dataclass
class Answer:
    question: str
    answer: str
    refused: bool
    evidence: float
    citations: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    grounded_fraction: float = 0.0
    generator: str = "extractive"
    fell_back: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class RAGPipeline:
    """evidence_retriever supplies a score in [0, 1] (TF-IDF cosine) used to refuse
    questions the corpus cannot answer. Tune min_evidence with `ragkit eval`."""

    def __init__(
        self,
        retriever: Retriever,
        evidence_retriever: TfidfRetriever,
        generator: Generator | None = None,
        k: int = 4,
        min_evidence: float = DEFAULT_MIN_EVIDENCE,
    ):
        self.retriever = retriever
        self.evidence_retriever = evidence_retriever
        self.generator = generator or ExtractiveGenerator()
        self.k = k
        self.min_evidence = min_evidence

    def evidence(self, question: str) -> float:
        top = self.evidence_retriever.search(question, 1)
        return top[0].score if top else 0.0

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        evidence = self.evidence(question)
        if evidence < self.min_evidence:
            return Answer(question, REFUSAL, True, evidence, generator=self.generator.name)

        hits = self.retriever.search(question, self.k)
        fell_back = False
        generator = self.generator
        try:
            raw = generator.generate(question, hits)
        except GenerationError:
            generator = ExtractiveGenerator()
            raw = generator.generate(question, hits)
            fell_back = True

        allowed = {h.chunk.doc_id for h in hits}
        text, cited = drop_invalid_citations(raw, allowed)
        refused = text.strip().lower().startswith("i don't have enough information")
        return Answer(
            question=question,
            answer=text,
            refused=refused,
            evidence=evidence,
            citations=cited,
            sources=[_source(h) for h in hits],
            grounded_fraction=0.0 if refused else grounded_fraction(text, hits),
            generator=generator.name,
            fell_back=fell_back,
        )


def _source(hit: Hit) -> dict:
    return {
        "doc_id": hit.chunk.doc_id,
        "title": hit.chunk.title,
        "score": round(hit.score, 4),
        "text": hit.chunk.text,
    }


def build_retrievers(chunks: list[Chunk], dense: bool = False) -> dict[str, Retriever]:
    """All retrievers keyed by name. Dense is optional (needs sentence-transformers)."""
    bm25 = BM25Retriever(chunks)
    tfidf = TfidfRetriever(chunks)
    out: dict[str, Retriever] = {
        "bm25": bm25,
        "tfidf": tfidf,
        "hybrid": HybridRetriever([bm25, tfidf]),
    }
    if dense:
        d = DenseRetriever(chunks)
        out["dense"] = d
        out["hybrid_dense"] = HybridRetriever([bm25, d])
    return out


def default_pipeline(
    docs_dir: str | Path | None = None,
    retriever: str | None = None,
    generator: str | None = None,
    min_evidence: float | None = None,
) -> RAGPipeline:
    """Build a pipeline from arguments or environment variables
    (RAG_DOCS, RAG_RETRIEVER, RAG_GENERATOR, RAG_MIN_EVIDENCE, RAG_DENSE)."""
    docs_dir = docs_dir or os.getenv("RAG_DOCS", "data/docs")
    retriever = retriever or os.getenv("RAG_RETRIEVER", "hybrid")
    generator = generator or os.getenv("RAG_GENERATOR", "extractive")
    if min_evidence is None:
        min_evidence = float(os.getenv("RAG_MIN_EVIDENCE", DEFAULT_MIN_EVIDENCE))
    dense = os.getenv("RAG_DENSE", "0") == "1" or retriever in {"dense", "hybrid_dense"}

    chunks = load_corpus(docs_dir)
    retrievers = build_retrievers(chunks, dense=dense)
    if retriever not in retrievers:
        raise ValueError(f"unknown retriever '{retriever}'. Available: {sorted(retrievers)}")
    return RAGPipeline(
        retriever=retrievers[retriever],
        evidence_retriever=retrievers["tfidf"],  # type: ignore[arg-type]
        generator=make_generator(generator),
        min_evidence=min_evidence,
    )
