from ragkit.corpus import Chunk
from ragkit.retrievers import HybridRetriever, Hit, dedupe_by_doc


def test_bm25_finds_rule_of_72(retrievers):
    hits = retrievers["bm25"].search("What is the rule of 72?", 3)
    assert hits[0].chunk.doc_id == "compound_interest"


def test_tfidf_scores_are_bounded(retrievers):
    for h in retrievers["tfidf"].search("how do chargebacks work", 5):
        assert 0.0 <= h.score <= 1.0 + 1e-9


def test_hybrid_name_lists_members(retrievers):
    assert retrievers["hybrid"].name == "hybrid(bm25+tfidf)"


class Stub:
    def __init__(self, name, order):
        self.name = name
        self._order = order

    def search(self, query, k=5):
        return [Hit(Chunk(d, 0, d, d), 1.0) for d in self._order][:k]


def test_rrf_prefers_docs_ranked_well_by_both():
    a = Stub("a", ["x", "y", "z"])
    b = Stub("b", ["y", "x", "w"])
    hits = HybridRetriever([a, b]).search("q", 4)
    assert [h.chunk.doc_id for h in hits][:2] in (["x", "y"], ["y", "x"])
    assert {h.chunk.doc_id for h in hits} == {"x", "y", "z", "w"}


def test_hybrid_requires_a_retriever():
    import pytest

    with pytest.raises(ValueError):
        HybridRetriever([])


def test_dedupe_by_doc_keeps_first_occurrence():
    hits = [Hit(Chunk("a", i, "t", "x"), 1.0) for i in range(2)] + [Hit(Chunk("b", 0, "t", "x"), 1.0)]
    assert dedupe_by_doc(hits) == ["a", "b"]
