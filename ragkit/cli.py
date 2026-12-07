"""Command line: python -m ragkit.cli ask "..."  |  python -m ragkit.cli eval"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .corpus import load_corpus
from .evalkit import load_qa, run_eval, to_markdown
from .pipeline import build_retrievers, default_pipeline


def cmd_ask(args: argparse.Namespace) -> None:
    pipe = default_pipeline(args.docs, args.retriever, args.generator, args.min_evidence)
    ans = pipe.ask(args.question)
    print(ans.answer)
    if not ans.refused:
        print(f"\ncitations: {', '.join(ans.citations) or '(none)'}")
        print(f"evidence: {ans.evidence:.3f}  grounded: {ans.grounded_fraction:.2f}  "
              f"generator: {ans.generator}{' (fell back)' if ans.fell_back else ''}")
    if args.json:
        print(json.dumps(ans.to_dict(), indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    chunks = load_corpus(args.docs)
    dense = args.dense or os.getenv("RAG_DENSE", "0") == "1"
    retrievers = build_retrievers(chunks, dense=dense)
    items = load_qa(args.qa)
    results = run_eval(retrievers, retrievers["tfidf"], items)  # type: ignore[arg-type]
    print(to_markdown(results))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nfull results written to {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ragkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--docs", default=None)
    ask.add_argument("--retriever", default=None, help="bm25 | tfidf | hybrid | dense | hybrid_dense")
    ask.add_argument("--generator", default=None, help="extractive | ollama | openai")
    ask.add_argument("--min-evidence", type=float, default=None)
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", help="run the retrieval and refusal evaluation")
    ev.add_argument("--docs", default="data/docs")
    ev.add_argument("--qa", default="data/eval/qa.jsonl")
    ev.add_argument("--out", default="results/eval.json")
    ev.add_argument("--dense", action="store_true", help="include dense retrievers (needs sentence-transformers)")
    ev.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
