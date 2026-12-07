from ragkit.corpus import load_corpus
from ragkit.text import sentences, stem, tokenize


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("What is the rule of 72?") == ["rule", "72"]
    assert tokenize("Payments and payment") == ["payment", "payment"]


def test_stem_keeps_short_words():
    assert stem("bus") == "bus"
    assert stem("fees") == "fee"
    assert stem("policies") == "policy"


def test_sentences_split():
    assert sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_corpus_loads_all_docs(docs_dir):
    chunks = load_corpus(docs_dir)
    ids = {c.doc_id for c in chunks}
    assert len(ids) == 14
    assert all(c.title and c.text for c in chunks)
    assert {c.chunk_id for c in chunks if c.doc_id == "inflation"} == {0, 1, 2}


def test_corpus_empty_dir_raises(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)
