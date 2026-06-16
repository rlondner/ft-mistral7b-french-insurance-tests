import csv
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def scored_csv(tmp_path):
    path = tmp_path / "scored.csv"
    columns = [
        "id", "category", "topic_tag", "question", "reference_answer",
        "model", "response", "latency_ms", "eval_count", "eval_tokens_per_s", "error",
        "factual_accuracy", "completeness", "french_quality", "format_adherence",
        "overall", "rationale",
    ]
    rows = [
        # mistral:7b — moderate
        ("q001", "verbatim",    "acronyms",     "Q?", "REF", "mistral:7b",                   "R", 1500, 80, 40.0, "", 3, 3, 4, 3, 3, "ok"),
        ("q002", "paraphrased", "remboursement","Q?", "REF", "mistral:7b",                   "R", 1400, 70, 39.0, "", 2, 2, 4, 2, 2, "weak"),
        ("q003", "new",         "rc-pro",       "Q?", "REF", "mistral:7b",                   "R", 1600, 90, 41.0, "", 3, 3, 4, 3, 3, "ok"),
        # mistral-insurance-fr — strong
        ("q001", "verbatim",    "acronyms",     "Q?", "REF", "mistral-insurance-fr",         "R",  800, 80, 80.0, "", 5, 5, 5, 5, 5, "perfect"),
        ("q002", "paraphrased", "remboursement","Q?", "REF", "mistral-insurance-fr",         "R",  900, 70, 79.0, "", 4, 4, 5, 4, 4, "good"),
        ("q003", "new",         "rc-pro",       "Q?", "REF", "mistral-insurance-fr",         "R",  850, 75, 78.0, "", 4, 4, 5, 4, 4, "good"),
        # gguf-q8 — close to fp16
        ("q001", "verbatim",    "acronyms",     "Q?", "REF", "mistral-insurance-fr-gguf-q8", "R",  600, 80, 95.0, "", 5, 4, 5, 5, 5, "perfect"),
        ("q002", "paraphrased", "remboursement","Q?", "REF", "mistral-insurance-fr-gguf-q8", "R",  650, 70, 94.0, "", 5, 5, 5, 5, 5, "perfect"),
        ("q003", "new",         "rc-pro",       "Q?", "REF", "mistral-insurance-fr-gguf-q8", "R",  620, 75, 93.0, "", 4, 4, 5, 4, 4, "good"),
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def test_drop_errored_removes_rows_with_error_text():
    import pandas as pd
    import summarize
    df = pd.DataFrame({
        "model": ["a", "a", "b"],
        "error": ["", "ConnectionError: boom", None],
        "overall": [4, 0, 5],
    })
    cleaned = summarize.drop_errored(df)
    assert list(cleaned["overall"]) == [4, 5]


def test_leaderboard_orders_by_overall_desc(scored_csv):
    import summarize
    df = pd.read_csv(scored_csv)
    lb = summarize.leaderboard(df)
    assert list(lb.index) == [
        "mistral-insurance-fr-gguf-q8",
        "mistral-insurance-fr",
        "mistral:7b",
    ]
    assert lb["mean_overall"].iloc[0] >= lb["mean_overall"].iloc[1]
    assert (lb["n"] == 3).all()


def test_category_breakdown_has_all_three_categories(scored_csv):
    import summarize
    df = pd.read_csv(scored_csv)
    cb = summarize.category_breakdown(df)
    assert set(cb.columns) >= {"verbatim", "paraphrased", "new"}
    assert cb.loc["mistral-insurance-fr", "verbatim"] == 5.0


def test_dimension_breakdown_includes_all_dimensions(scored_csv):
    import summarize
    df = pd.read_csv(scored_csv)
    db = summarize.dimension_breakdown(df)
    for col in ["factual_accuracy", "completeness", "french_quality", "format_adherence", "overall"]:
        assert col in db.columns


def test_latency_table_uses_median(scored_csv):
    import summarize
    df = pd.read_csv(scored_csv)
    lt = summarize.latency_table(df)
    assert "median_latency_ms" in lt.columns
    assert "median_tps" in lt.columns
    # mistral:7b median latency = median(1500, 1400, 1600) = 1500
    assert lt.loc["mistral:7b", "median_latency_ms"] == 1500.0
