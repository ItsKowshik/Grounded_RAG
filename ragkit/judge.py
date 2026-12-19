"""Answer-level faithfulness judging.

Two judges share one interface:

- LexicalJudge: no model. Checks that the answer's content words appear in the retrieved sources.
- LLMJudge: asks a chat model whether every claim in the answer is supported by the sources.
  The model call is injected, so tests can script it and a real backend (Ollama or an
  OpenAI-compatible endpoint) can be swapped in.

`evaluate_judge` grades a judge itself: it should call real answers faithful and call planted
answers (an answer to a different question, paired with this question's sources) unfaithful.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Protocol

from .evalkit import Item
from .generate import CITATION, GenerationError, _post_json
from .pipeline import RAGPipeline
from .text import sentences, tokenize

Chat = Callable[[str, str], str]  # (system, user) -> reply text

JUDGE_SYSTEM = (
    "You check whether an answer is supported by the given sources. "
    "Reply with JSON only, in the form {\"faithful\": true or false, \"reason\": \"one short sentence\"}. "
    "faithful is true only if every claim in the answer is stated in the sources."
)


class JudgeError(ValueError):
    pass


@dataclass
class Verdict:
    faithful: bool | None  # None when the judge reply could not be parsed
    reason: str
    judge: str

    def to_dict(self) -> dict:
        return asdict(self)


class Judge(Protocol):
    name: str

    def judge(self, question: str, answer: str, sources: list[dict]) -> Verdict: ...


def build_judge_prompt(question: str, answer: str, sources: list[dict]) -> str:
    context = "\n\n".join(f"[{s['doc_id']}] {s['text']}" for s in sources)
    return f"Sources:\n{context}\n\nQuestion: {question}\n\nAnswer to check:\n{answer}\n\nJSON verdict:"


def parse_verdict(text: str) -> tuple[bool, str]:
    """Pull {"faithful": bool, "reason": str} out of a model reply, tolerating code fences
    and chatter around the JSON. Raises JudgeError when there is no usable verdict."""
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not match:
        raise JudgeError(f"no JSON object in judge reply: {text[:80]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"invalid JSON in judge reply: {exc}") from exc
    value = data.get("faithful")
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        value = value.strip().lower() == "true"
    if not isinstance(value, bool):
        raise JudgeError(f"'faithful' missing or not a boolean: {data}")
    return value, str(data.get("reason", "")).strip()


class LLMJudge:
    def __init__(self, chat: Chat, name: str = "llm"):
        self.chat = chat
        self.name = name

    def judge(self, question: str, answer: str, sources: list[dict]) -> Verdict:
        try:
            reply = self.chat(JUDGE_SYSTEM, build_judge_prompt(question, answer, sources))
        except GenerationError as exc:
            return Verdict(None, f"judge call failed: {exc}", self.name)
        try:
            faithful, reason = parse_verdict(reply)
        except JudgeError as exc:
            return Verdict(None, str(exc), self.name)
        return Verdict(faithful, reason, self.name)


def grounded_share(answer: str, source_texts: list[str], min_overlap: float = 0.6) -> float:
    """Share of answer sentences whose content words mostly appear in the sources."""
    context: set[str] = set()
    for text in source_texts:
        context.update(tokenize(text))
    sents = [s for s in sentences(CITATION.sub("", answer)) if tokenize(s)]
    if not sents:
        return 0.0
    ok = sum(
        1 for s in sents
        if sum(t in context for t in tokenize(s)) / len(tokenize(s)) >= min_overlap
    )
    return ok / len(sents)


class LexicalJudge:
    name = "lexical"

    def __init__(self, min_grounded: float = 1.0, min_overlap: float = 0.6):
        self.min_grounded = min_grounded
        self.min_overlap = min_overlap

    def judge(self, question: str, answer: str, sources: list[dict]) -> Verdict:
        share = grounded_share(answer, [s["text"] for s in sources], self.min_overlap)
        return Verdict(share >= self.min_grounded, f"{share:.2f} of sentences grounded", self.name)


def ollama_chat(model: str | None = None, host: str | None = None, timeout: float = 120) -> Chat:
    model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
    host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")

    def call(system: str, user: str) -> str:
        data = _post_json(
            f"{host}/api/chat",
            {"model": model, "stream": False, "options": {"temperature": 0},
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            headers={}, timeout=timeout,
        )
        try:
            return data["message"]["content"]
        except KeyError as exc:
            raise GenerationError(f"unexpected Ollama response: {data}") from exc

    return call


def openai_chat(model: str | None = None, base_url: str | None = None,
                api_key: str | None = None, timeout: float = 60) -> Chat:
    model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
    api_key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise GenerationError("OPENAI_API_KEY is not set")

    def call(system: str, user: str) -> str:
        data = _post_json(
            f"{base_url}/chat/completions",
            {"model": model, "temperature": 0,
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout,
        )
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise GenerationError(f"unexpected response: {data}") from exc

    return call


def make_judge(kind: str) -> Judge:
    kind = kind.lower()
    if kind == "lexical":
        return LexicalJudge()
    if kind == "ollama":
        return LLMJudge(ollama_chat(), "ollama")
    if kind == "openai":
        return LLMJudge(openai_chat(), "openai")
    raise ValueError(f"unknown judge '{kind}' (use lexical, ollama or openai)")


def evaluate_judge(pipeline: RAGPipeline, items: list[Item], judge: Judge) -> dict:
    """Grade the judge. For each answerable question the pipeline answers:
    - real: the pipeline's own answer, paired with its sources. Expected faithful.
    - planted: the answer to the next question with a different gold document, paired with
      this question's sources. Expected unfaithful, because it answers something else.
    Unparsed verdicts are counted separately and are not scored either way."""
    answered = []
    for it in sorted(items, key=lambda x: x.id):
        if it.gold_doc is None:
            continue
        ans = pipeline.ask(it.question)
        if not ans.refused:
            answered.append((it, ans))

    real_ok = real_n = planted_caught = planted_n = unparsed = 0
    for i, (it, ans) in enumerate(answered):
        other = next(
            (o for _, o in answered[i + 1:] + answered[:i] if o.sources and o.citations != ans.citations),
            None,
        )
        v = judge.judge(it.question, ans.answer, ans.sources)
        if v.faithful is None:
            unparsed += 1
        else:
            real_n += 1
            real_ok += v.faithful
        if other is not None:
            v = judge.judge(it.question, other.answer, ans.sources)
            if v.faithful is None:
                unparsed += 1
            else:
                planted_n += 1
                planted_caught += (not v.faithful)

    return {
        "judge": judge.name,
        "answered": len(answered),
        "real_scored": real_n,
        "real_called_faithful": real_ok / real_n if real_n else 0.0,
        "planted_scored": planted_n,
        "planted_caught": planted_caught / planted_n if planted_n else 0.0,
        "unparsed": unparsed,
    }
