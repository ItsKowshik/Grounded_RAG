"""Answer generation: extractive baseline plus pluggable LLM backends, with citation checks."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Protocol

from .retrievers import Hit
from .text import sentences, tokenize

CITATION = re.compile(r"\[([a-z0-9_]+)\]")

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "Cite the document id of every fact you use, in square brackets, like [doc_id]. "
    "If the context does not contain the answer, reply exactly: "
    "I don't have enough information in the provided documents to answer that."
)


class GenerationError(RuntimeError):
    pass


class Generator(Protocol):
    name: str

    def generate(self, question: str, hits: list[Hit]) -> str: ...


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk.doc_id}] {h.chunk.text}" for h in hits)


def build_prompt(question: str, hits: list[Hit]) -> str:
    return f"Context:\n{build_context(hits)}\n\nQuestion: {question}\nAnswer:"


class ExtractiveGenerator:
    """No LLM. Returns the sentences from the retrieved chunks that best overlap the question.

    It cannot hallucinate, so it is the safe default and the baseline to beat.
    """

    name = "extractive"

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[Hit]) -> str:
        q_tokens = set(tokenize(question))
        scored: list[tuple[float, int, str, str]] = []
        order = 0
        for hit in hits:
            for sent in sentences(hit.chunk.text):
                s_tokens = set(tokenize(sent))
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens) / (len(q_tokens) or 1)
                # Small rank bonus so earlier (better) hits win ties.
                scored.append((overlap - 0.001 * order, order, sent, hit.chunk.doc_id))
                order += 1
        scored.sort(key=lambda x: -x[0])
        chosen = sorted(scored[: self.max_sentences], key=lambda x: x[1])
        return " ".join(f"{sent} [{doc}]" for _, _, sent, doc in chosen)


def _post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise GenerationError(f"request to {url} failed: {exc}") from exc


class OllamaGenerator:
    """Local model through Ollama's chat API (https://ollama.com)."""

    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 120):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def generate(self, question: str, hits: list[Hit]) -> str:
        data = _post_json(
            f"{self.host}/api/chat",
            {
                "model": self.model,
                "stream": False,
                "options": {"temperature": 0},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt(question, hits)},
                ],
            },
            headers={},
            timeout=self.timeout,
        )
        try:
            return data["message"]["content"].strip()
        except KeyError as exc:
            raise GenerationError(f"unexpected Ollama response: {data}") from exc


class OpenAICompatGenerator:
    """Any OpenAI-compatible /v1/chat/completions endpoint. Reads OPENAI_API_KEY,
    OPENAI_BASE_URL and OPENAI_MODEL from the environment unless passed in."""

    name = "openai"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, timeout: float = 60):
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.timeout = timeout
        if not self.api_key:
            raise GenerationError("OPENAI_API_KEY is not set")

    def generate(self, question: str, hits: list[Hit]) -> str:
        data = _post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt(question, hits)},
                ],
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as exc:
            raise GenerationError(f"unexpected response: {data}") from exc


def make_generator(kind: str) -> Generator:
    kind = kind.lower()
    if kind == "extractive":
        return ExtractiveGenerator()
    if kind == "ollama":
        return OllamaGenerator()
    if kind == "openai":
        return OpenAICompatGenerator()
    raise ValueError(f"unknown generator '{kind}' (use extractive, ollama or openai)")


def extract_citations(text: str) -> list[str]:
    seen: list[str] = []
    for doc_id in CITATION.findall(text):
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def drop_invalid_citations(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Remove [ids] the model invented. Returns cleaned text and the valid cited ids."""
    invalid = [d for d in extract_citations(text) if d not in allowed]
    for doc_id in invalid:
        text = text.replace(f"[{doc_id}]", "")
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text, [d for d in extract_citations(text) if d in allowed]


def grounded_fraction(answer: str, hits: list[Hit], min_overlap: float = 0.6) -> float:
    """Share of answer sentences whose content words mostly appear in the retrieved context.

    A cheap lexical proxy for faithfulness, not a substitute for human or LLM-judge review.
    """
    context_tokens: set[str] = set()
    for h in hits:
        context_tokens.update(tokenize(h.chunk.text))
    body = CITATION.sub("", answer)
    sents = [s for s in sentences(body) if tokenize(s)]
    if not sents:
        return 0.0
    grounded = 0
    for s in sents:
        toks = tokenize(s)
        if sum(t in context_tokens for t in toks) / len(toks) >= min_overlap:
            grounded += 1
    return grounded / len(sents)
