from ragkit.evalkit import (
    Item,
    bootstrap_ci,
    recall_at_k,
    reciprocal_rank,
    refusal_metrics,
    split_dev_test,
    tune_threshold,
)


def test_recall_and_rr():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, "b", 1) == 0.0
    assert recall_at_k(ranked, "b", 2) == 1.0
    assert reciprocal_rank(ranked, "c") == 1 / 3
    assert reciprocal_rank(ranked, "zzz") == 0.0


def test_refusal_metrics_counts():
    scored = [(0.9, True), (0.1, True), (0.05, False), (0.5, False)]
    m = refusal_metrics(scored, 0.2)
    assert (m["wrongly_refused"], m["wrongly_answered"]) == (1, 1)
    assert m["accuracy"] == 0.5


def test_tune_threshold_separates_clean_data():
    scored = [(0.8, True), (0.7, True), (0.1, False), (0.05, False)]
    t = tune_threshold(scored)
    assert 0.1 < t <= 0.7
    assert refusal_metrics(scored, t)["accuracy"] == 1.0


def test_split_is_deterministic_and_disjoint():
    items = [Item(f"q{i:02d}", "x", None) for i in range(6)]
    dev, test = split_dev_test(items)
    assert [i.id for i in dev] == ["q00", "q02", "q04"]
    assert not {i.id for i in dev} & {i.id for i in test}


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = [1.0] * 6 + [0.0] * 4
    lo, hi = bootstrap_ci(values)
    assert lo <= 0.6 <= hi
    assert 0.0 < lo and hi < 1.0
    assert (lo, hi) == bootstrap_ci(values)


def test_bootstrap_ci_collapses_when_all_scores_agree():
    assert bootstrap_ci([1.0] * 12) == (1.0, 1.0)
    assert bootstrap_ci([]) == (0.0, 0.0)
