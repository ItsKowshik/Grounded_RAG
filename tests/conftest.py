from pathlib import Path

import pytest

from ragkit.corpus import load_corpus
from ragkit.pipeline import build_retrievers

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def docs_dir():
    return ROOT / "data" / "docs"


@pytest.fixture(scope="session")
def chunks(docs_dir):
    return load_corpus(docs_dir)


@pytest.fixture(scope="session")
def retrievers(chunks):
    return build_retrievers(chunks)
