"""A small tool-using agent built with LangGraph (optional dependency).

The graph is: plan -> act -> (act again | finish). The planner picks an ordered list of tool
calls. Two tools are available:

- search_docs: the grounded RAG pipeline (cited answer or refusal).
- compound_interest: a calculator, so numbers are computed and never guessed by a model.

The default planner is rule-based, so the graph runs with no model and no network. An LLM
planner is available through `LLMPlanner(chat)`; its reply is validated, and any invalid
plan falls back to a plain document search.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import TypedDict

from .pipeline import RAGPipeline

Chat = Callable[[str, str], str]
TOOLS = ("search_docs", "compound_interest")
_NUM = r"(\d[\d,]*(?:\.\d+)?)"


def compound_interest(principal: float, annual_rate_percent: float, years: float,
                      compounds_per_year: int = 1) -> float:
    if principal < 0 or years < 0 or compounds_per_year < 1:
        raise ValueError("principal and years must be non-negative, compounds_per_year at least 1")
    n = compounds_per_year
    return principal * (1 + annual_rate_percent / 100 / n) ** (n * years)


def _to_float(text: str) -> float:
    return float(text.replace(",", ""))


class RulePlanner:
    """Pick tools from the wording of the question. No model involved."""

    def plan(self, question: str) -> list[dict]:
        q = question.lower()
        rate = re.search(_NUM + r"\s*%", q)
        years = re.search(_NUM + r"\s*(?:years?|yrs?)", q)
        money = re.search(r"\$\s?" + _NUM, q) or re.search(_NUM + r"\s*(?:dollars|usd|eur|gbp)", q)
        steps: list[dict] = []
        wants_explanation = bool(re.search(r"\b(what is|what's|explain|how does|why)\b", q))
        if not (rate and years and money):
            return [{"tool": "search_docs", "args": {"question": question}}]
        if wants_explanation:
            steps.append({"tool": "search_docs", "args": {"question": question}})
        steps.append({"tool": "compound_interest", "args": {
            "principal": _to_float(money.group(1)),
            "annual_rate_percent": _to_float(rate.group(1)),
            "years": _to_float(years.group(1)),
        }})
        return steps


PLANNER_SYSTEM = (
    "You plan tool calls. Tools: search_docs(question) answers from a document set; "
    "compound_interest(principal, annual_rate_percent, years) does the arithmetic. "
    "Reply with JSON only: {\"steps\": [{\"tool\": \"...\", \"args\": {...}}]}. Use at most 2 steps."
)


class LLMPlanner:
    def __init__(self, chat: Chat):
        self.chat = chat

    def plan(self, question: str) -> list[dict]:
        fallback = [{"tool": "search_docs", "args": {"question": question}}]
        try:
            match = re.search(r"\{.*\}", self.chat(PLANNER_SYSTEM, question), flags=re.DOTALL)
            steps = json.loads(match.group(0))["steps"] if match else None
        except Exception:
            return fallback
        if not isinstance(steps, list) or not 0 < len(steps) <= 2:
            return fallback
        for s in steps:
            if not isinstance(s, dict) or s.get("tool") not in TOOLS or not isinstance(s.get("args"), dict):
                return fallback
        return steps


class AgentState(TypedDict):
    question: str
    steps: list[dict]
    done: int
    observations: list[dict]
    answer: str


def build_agent(pipeline: RAGPipeline, planner=None):
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("install langgraph: pip install -r requirements-agent.txt") from exc
    planner = planner or RulePlanner()

    def plan(state: AgentState) -> dict:
        return {"steps": planner.plan(state["question"]), "done": 0, "observations": []}

    def act(state: AgentState) -> dict:
        step = state["steps"][state["done"]]
        try:
            if step["tool"] == "search_docs":
                ans = pipeline.ask(step["args"].get("question", state["question"]))
                obs = {"tool": "search_docs", "text": ans.answer, "refused": ans.refused,
                       "citations": ans.citations}
            else:
                value = compound_interest(**step["args"])
                obs = {"tool": "compound_interest", "text": f"{value:,.2f}", "args": step["args"]}
        except (TypeError, ValueError) as exc:
            obs = {"tool": step["tool"], "text": f"tool error: {exc}", "error": True}
        return {"observations": state["observations"] + [obs], "done": state["done"] + 1}

    def more(state: AgentState) -> str:
        return "act" if state["done"] < len(state["steps"]) else "finish"

    def finish(state: AgentState) -> dict:
        parts = []
        for o in state["observations"]:
            if o["tool"] == "compound_interest" and not o.get("error"):
                a = o["args"]
                parts.append(f"Computed with the compound_interest tool: {a['principal']:,.2f} at "
                             f"{a['annual_rate_percent']}% for {a['years']:g} years grows to {o['text']}.")
            else:
                parts.append(o["text"])
        return {"answer": " ".join(parts)}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("act", act)
    graph.add_node("finish", finish)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "act")
    graph.add_conditional_edges("act", more, {"act": "act", "finish": "finish"})
    graph.add_edge("finish", END)
    return graph.compile()


def run_agent(pipeline: RAGPipeline, question: str, planner=None) -> dict:
    result = build_agent(pipeline, planner).invoke({"question": question})
    return {
        "question": question,
        "tools_used": [o["tool"] for o in result["observations"]],
        "answer": result["answer"],
        "observations": result["observations"],
    }
