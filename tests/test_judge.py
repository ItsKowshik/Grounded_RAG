import json

import pytest

from ragkit.cli import main
from ragkit.evalkit import load_qa
from ragkit.generate import GenerationError
from ragkit.judge import (
    JudgeError,
    LexicalJudge,
    LLMJudge,
    build_judge_prompt,
    evaluate_judge,
    parse_verdict,
)
from ragkit.pipeline import default_pipeline

SOURCES = [{"doc_id": "overdraft", "text": "An overdraft lets you spend more than your balance. Fees apply."}]


def test_parse_verdict_accepts_plain_fenced_and_string_booleans():
    assert parse_verdict('{"faithful": true, "reason": "ok"}') == (True, "ok")
    assert parse_verdict('```json\n{"faithful": false, "reason": "invented"}\n```') == (False, "invented")
    assert parse_verdict('Sure! {"faithful": "true"} Done.')[0] is True


@pytest.mark.parametrize("bad", ["", "I think it is fine", '{"faithful": "maybe"}', '{"reason": "x"}', "{broken"])
def test_parse_verdict_rejects_unusable_replies(bad):
    with pytest.raises(JudgeError):
        parse_verdict(bad)


def test_prompt_contains_sources_question_and_answer():
    prompt = build_judge_prompt("What is an overdraft?", "It is a loan.", SOURCES)
    assert "[overdraft]" in prompt and "What is an overdraft?" in prompt and "It is a loan." in prompt


def test_llm_judge_uses_the_scripted_reply():
    seen = {}

    def chat(system, user):
        seen["system"], seen["user"] = system, user
        return '{"faithful": false, "reason": "adds a claim"}'

    v = LLMJudge(chat).judge("q", "answer", SOURCES)
    assert v.faithful is False and v.reason == "adds a claim"
    assert "JSON" in seen["system"] and "answer" in seen["user"]


def test_llm_judge_reports_unparsed_and_failed_calls_as_none():
    assert LLMJudge(lambda s, u: "no idea").judge("q", "a", SOURCES).faithful is None

    def boom(s, u):
        raise GenerationError("down")

    v = LLMJudge(boom).judge("q", "a", SOURCES)
    assert v.faithful is None and "failed" in v.reason


def test_lexical_judge_separates_supported_from_unrelated_text():
    j = LexicalJudge()
    assert j.judge("q", "An overdraft lets you spend more than your balance.", SOURCES).faithful
    assert not j.judge("q", "Index funds track a market benchmark at low cost.", SOURCES).faithful


def test_evaluate_judge_on_the_real_pipeline_with_the_lexical_judge(docs_dir):
    pipe = default_pipeline(docs_dir, min_evidence=0.14)
    items = load_qa(docs_dir.parent / "eval" / "qa.jsonl")
    out = evaluate_judge(pipe, items, LexicalJudge())
    assert out["real_called_faithful"] == 1.0  # the extractive generator copies its sources
    assert out["planted_caught"] >= 0.8
    assert out["unparsed"] == 0


def test_evaluate_judge_counts_unparsed_verdicts_without_scoring_them(docs_dir):
    pipe = default_pipeline(docs_dir, min_evidence=0.14)
    items = load_qa(docs_dir.parent / "eval" / "qa.jsonl")
    out = evaluate_judge(pipe, items, LLMJudge(lambda s, u: "no verdict"))
    assert out["unparsed"] > 0 and out["real_scored"] == 0 and out["planted_scored"] == 0


def test_cli_judge_writes_results(tmp_path, docs_dir, capsys):
    out = tmp_path / "judge.json"
    main(["judge", "--docs", str(docs_dir), "--qa", str(docs_dir.parent / "eval" / "qa.jsonl"),
          "--out", str(out)])
    assert json.loads(out.read_text())["judge"] == "lexical"
