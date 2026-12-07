import pytest

from ragkit import generate
from ragkit.corpus import Chunk
from ragkit.generate import (
    ExtractiveGenerator,
    GenerationError,
    OpenAICompatGenerator,
    drop_invalid_citations,
    extract_citations,
    grounded_fraction,
)
from ragkit.pipeline import REFUSAL, RAGPipeline
from ragkit.retrievers import Hit


def _hit(doc, text):
    return Hit(Chunk(doc, 0, doc, text), 1.0)


def test_extractive_cites_its_sources():
    hits = [_hit("compound_interest", "The rule of 72 estimates doubling time. Divide 72 by the rate.")]
    out = ExtractiveGenerator(1).generate("What is the rule of 72?", hits)
    assert "[compound_interest]" in out


def test_citation_helpers():
    assert extract_citations("a [x] b [y] c [x]") == ["x", "y"]
    text, cited = drop_invalid_citations("Fact [x]. Made up [fake].", {"x"})
    assert "[fake]" not in text and cited == ["x"]


def test_grounded_fraction():
    hits = [_hit("d", "Interest is earned on interest already added to the balance.")]
    assert grounded_fraction("Interest is earned on interest already added. [d]", hits) == 1.0
    assert grounded_fraction("Quantum dragons control the weather entirely.", hits) == 0.0


def test_openai_backend_parses_response(monkeypatch):
    monkeypatch.setattr(
        generate, "_post_json",
        lambda url, payload, headers, timeout: {"choices": [{"message": {"content": " Hi [d] "}}]},
    )
    gen = OpenAICompatGenerator(api_key="test-key")
    assert gen.generate("q", [_hit("d", "x")]) == "Hi [d]"


def test_openai_backend_needs_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(GenerationError):
        OpenAICompatGenerator()


def test_pipeline_answers_with_citation(retrievers):
    pipe = RAGPipeline(retrievers["hybrid"], retrievers["tfidf"], min_evidence=0.1)
    ans = pipe.ask("What is the rule of 72 used for?")
    assert not ans.refused
    assert "compound_interest" in ans.citations
    assert ans.grounded_fraction > 0.5


def test_pipeline_refuses_unrelated(retrievers):
    pipe = RAGPipeline(retrievers["hybrid"], retrievers["tfidf"], min_evidence=0.15)
    ans = pipe.ask("What is the capital of Portugal?")
    assert ans.refused and ans.answer == REFUSAL and ans.sources == []


def test_pipeline_rejects_empty_question(retrievers):
    with pytest.raises(ValueError):
        RAGPipeline(retrievers["hybrid"], retrievers["tfidf"]).ask("   ")


def test_pipeline_falls_back_when_llm_fails(retrievers):
    class Broken:
        name = "broken"

        def generate(self, question, hits):
            raise GenerationError("boom")

    pipe = RAGPipeline(retrievers["hybrid"], retrievers["tfidf"], generator=Broken(), min_evidence=0.1)
    ans = pipe.ask("What is the rule of 72 used for?")
    assert ans.fell_back and ans.generator == "extractive" and not ans.refused


def test_pipeline_strips_invented_citations(retrievers):
    class Liar:
        name = "liar"

        def generate(self, question, hits):
            return "Doubling time is 72 over the rate [compound_interest] [made_up_doc]."

    pipe = RAGPipeline(retrievers["hybrid"], retrievers["tfidf"], generator=Liar(), min_evidence=0.1)
    ans = pipe.ask("What is the rule of 72 used for?")
    assert "made_up_doc" not in ans.answer and ans.citations == ["compound_interest"]
