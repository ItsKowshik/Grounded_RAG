"""Evaluation: retrieval quality (Recall@k, MRR) and answer-vs-refuse behaviour.

Questions with gold_doc = null are deliberately unanswerable from the corpus. The refusal
threshold is tuned on the dev half and reported on the held-out test half, so the headline
number is not tuned on the data it is measured on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .retrievers import Retriever, TfidfRetriever, dedupe_by_doc


@dataclass(frozen=True)
class Item:
    id: str
    question: str
    gold_doc: str | None
    kind: str = "direct"


def load_qa(path: str | Path) -> list[Item]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                items.append(Item(row["id"], row["question"], row.get("gold_doc"), row.get("kind", "direct")))
    return items


def split_dev_test(items: list[Item]) -> tuple[list[Item], list[Item]]:
    """Deterministic split: even positions to dev, odd to test."""
    ordered = sorted(items, key=lambda x: x.id)
    return ordered[0::2], ordered[1::2]


def recall_at_k(ranked: list[str], gold: str, k: int) -> float:
    return 1.0 if gold in ranked[:k] else 0.0


def reciprocal_rank(ranked: list[str], gold: str) -> float:
    for i, doc in enumerate(ranked, start=1):
        if doc == gold:
            return 1.0 / i
    return 0.0


def evaluate_retriever(retriever: Retriever, items: list[Item], ks=(1, 3, 5), pool: int = 20) -> dict:
    """Doc-level retrieval metrics over answerable questions."""
    answerable = [it for it in items if it.gold_doc]
    totals = {f"recall@{k}": 0.0 for k in ks}
    mrr = 0.0
    for it in answerable:
        ranked = dedupe_by_doc(retriever.search(it.question, pool))
        for k in ks:
            totals[f"recall@{k}"] += recall_at_k(ranked, it.gold_doc, k)
        mrr += reciprocal_rank(ranked, it.gold_doc)
    n = len(answerable) or 1
    out = {m: v / n for m, v in totals.items()}
    out["mrr"] = mrr / n
    out["n_answerable"] = len(answerable)
    return out


def evidence_scores(evidence_retriever: TfidfRetriever, items: list[Item]) -> list[tuple[float, bool]]:
    """(top TF-IDF cosine, answerable?) for each question."""
    scored = []
    for it in items:
        top = evidence_retriever.search(it.question, 1)
        scored.append((top[0].score if top else 0.0, it.gold_doc is not None))
    return scored


def refusal_metrics(scored: list[tuple[float, bool]], threshold: float) -> dict:
    """Refuse when evidence < threshold. Positive class = 'should refuse' (unanswerable)."""
    tp = fp = fn = tn = 0
    for score, answerable in scored:
        refused = score < threshold
        if refused and not answerable:
            tp += 1
        elif refused and answerable:
            fp += 1
        elif not refused and not answerable:
            fn += 1
        else:
            tn += 1
    total = tp + fp + fn + tn
    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / total if total else 0.0,
        "refusal_precision": tp / (tp + fp) if tp + fp else 0.0,
        "refusal_recall": tp / (tp + fn) if tp + fn else 0.0,
        "wrongly_refused": fp,
        "wrongly_answered": fn,
        "n": total,
    }


def tune_threshold(scored: list[tuple[float, bool]]) -> float:
    """Pick the threshold with the best accuracy on the dev set. Ties go to the lower
    threshold (answer more often), since refusing a valid question is the worse failure here."""
    candidates = sorted({s for s, _ in scored})
    best_t, best_acc = 0.0, -1.0
    boundaries = [0.0] + [(a + b) / 2 for a, b in zip(candidates, candidates[1:])] + [candidates[-1] + 1e-6]
    for t in boundaries:
        acc = refusal_metrics(scored, t)["accuracy"]
        if acc > best_acc + 1e-12:
            best_t, best_acc = t, acc
    return best_t


def run_eval(retrievers: dict[str, Retriever], evidence_retriever: TfidfRetriever,
             items: list[Item]) -> dict:
    dev, test = split_dev_test(items)
    threshold = tune_threshold(evidence_scores(evidence_retriever, dev))
    return {
        "n_questions": len(items),
        "n_dev": len(dev),
        "n_test": len(test),
        "retrieval_all": {name: evaluate_retriever(r, items) for name, r in retrievers.items()},
        "retrieval_direct": {
            name: evaluate_retriever(r, [i for i in items if i.kind == "direct"])
            for name, r in retrievers.items()
        },
        "retrieval_paraphrase": {
            name: evaluate_retriever(r, [i for i in items if i.kind == "paraphrase"])
            for name, r in retrievers.items()
        },
        "retrieval_test": {name: evaluate_retriever(r, test) for name, r in retrievers.items()},
        "refusal_dev": refusal_metrics(evidence_scores(evidence_retriever, dev), threshold),
        "refusal_test": refusal_metrics(evidence_scores(evidence_retriever, test), threshold),
        "tuned_threshold": threshold,
    }


def to_markdown(results: dict) -> str:
    cols = ["recall@1", "recall@3", "recall@5", "mrr"]
    lines = [f"Questions: {results['n_questions']} (dev {results['n_dev']}, test {results['n_test']})"]
    for key, label in (
        ("retrieval_direct", "Direct questions (wording close to the documents)"),
        ("retrieval_paraphrase", "Paraphrased questions (little word overlap)"),
        ("retrieval_all", "All answerable questions"),
    ):
        first = next(iter(results[key].values()))
        lines += [
            "",
            f"{label}, n={first['n_answerable']}, doc-level:",
            "",
            "| retriever | " + " | ".join(cols) + " |",
            "|---|" + "---|" * len(cols),
        ]
        for name, m in results[key].items():
            lines.append(f"| {name} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
    r = results["refusal_test"]
    lines += [
        "",
        f"Refusal on held-out test split (threshold {results['tuned_threshold']:.3f} tuned on dev):",
        "",
        f"- accuracy {r['accuracy']:.3f}, refusal precision {r['refusal_precision']:.3f}, "
        f"refusal recall {r['refusal_recall']:.3f}",
        f"- wrongly refused {r['wrongly_refused']}, wrongly answered {r['wrongly_answered']} (n={r['n']})",
    ]
    return "\n".join(lines)
