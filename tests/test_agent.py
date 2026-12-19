import pytest

pytest.importorskip("langgraph")

from ragkit.agent import (  # noqa: E402
    LLMPlanner,
    RulePlanner,
    compound_interest,
    run_agent,
)
from ragkit.pipeline import default_pipeline  # noqa: E402


@pytest.fixture(scope="module")
def pipe(docs_dir):
    return default_pipeline(docs_dir, min_evidence=0.14)


def test_compound_interest_matches_the_closed_form():
    assert round(compound_interest(1000, 5, 10), 2) == 1628.89
    assert round(compound_interest(1000, 12, 1, compounds_per_year=12), 2) == 1126.83
    with pytest.raises(ValueError):
        compound_interest(-1, 5, 1)


def test_rule_planner_routes_by_question():
    plan = RulePlanner().plan
    assert [s["tool"] for s in plan("How do I cancel a direct debit?")] == ["search_docs"]
    assert [s["tool"] for s in plan("How much is $2,500 at 4% after 3 years?")] == ["compound_interest"]
    both = plan("What is compound interest, and what would $1,000 at 5% become after 10 years?")
    assert [s["tool"] for s in both] == ["search_docs", "compound_interest"]
    assert both[1]["args"] == {"principal": 1000.0, "annual_rate_percent": 5.0, "years": 10.0}


def test_agent_computes_numbers_with_the_tool(pipe):
    out = run_agent(pipe, "How much is $2,500 at 4% after 3 years?")
    assert out["tools_used"] == ["compound_interest"]
    assert "2,812.16" in out["answer"]


def test_agent_chains_search_then_calculation(pipe):
    out = run_agent(pipe, "What is compound interest, and what would $1,000 at 5% become after 10 years?")
    assert out["tools_used"] == ["search_docs", "compound_interest"]
    assert "[compound_interest]" in out["answer"] and "1,628.89" in out["answer"]


def test_agent_refusal_passes_through_from_the_pipeline(pipe):
    out = run_agent(pipe, "What colour is the moon on Tuesdays?")
    assert out["tools_used"] == ["search_docs"]
    assert out["observations"][0]["refused"] is True


def test_llm_planner_accepts_a_valid_plan():
    def chat(system, user):
        return '{"steps": [{"tool": "compound_interest", "args": {"principal": 100, "annual_rate_percent": 10, "years": 2}}]}'

    assert LLMPlanner(chat).plan("anything")[0]["tool"] == "compound_interest"


@pytest.mark.parametrize("reply", ["not json", '{"steps": []}', '{"steps": [{"tool": "rm -rf", "args": {}}]}',
                                    '{"steps": [{"tool": "search_docs"}]}', '{"steps": [1,2,3]}'])
def test_llm_planner_falls_back_to_search_on_invalid_plans(reply):
    assert [s["tool"] for s in LLMPlanner(lambda s, u: reply).plan("hello")] == ["search_docs"]


def test_agent_reports_a_tool_error_instead_of_crashing(pipe):
    bad = LLMPlanner(lambda s, u: '{"steps": [{"tool": "compound_interest", "args": {"principal": 5}}]}')
    out = run_agent(pipe, "x", planner=bad)
    assert out["observations"][0].get("error") is True
