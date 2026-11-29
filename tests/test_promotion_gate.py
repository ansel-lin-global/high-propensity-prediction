import numpy as np
import pytest

from hp.promotion_gate import compare, evaluate, evaluate_metrics

CHAMPION = {"recall_at_k": 0.30, "precision_at_k": 0.060, "pr_auc": 0.080}


def test_clear_win_passes():
    report = compare({"recall_at_k": 0.34, "precision_at_k": 0.068, "pr_auc": 0.090}, CHAMPION)
    assert report.passed


def test_small_secondary_regression_within_tolerance_passes():
    report = compare({"recall_at_k": 0.31, "precision_at_k": 0.059, "pr_auc": 0.077}, CHAMPION)
    assert report.passed


def test_secondary_regression_beyond_tolerance_fails():
    report = compare({"recall_at_k": 0.31, "precision_at_k": 0.060, "pr_auc": 0.070}, CHAMPION)
    assert not report.passed
    assert "pr_auc" in report.reason


def test_merely_equal_candidate_is_not_promoted():
    report = compare(CHAMPION, CHAMPION)
    assert not report.passed
    assert "recall_at_k" in report.reason


def test_primary_gain_below_minimum_fails():
    report = compare({**CHAMPION, "recall_at_k": 0.305}, CHAMPION)
    assert not report.passed


def test_primary_regression_fails_even_if_others_improve():
    report = compare({"recall_at_k": 0.29, "precision_at_k": 0.070, "pr_auc": 0.100}, CHAMPION)
    assert not report.passed
    assert "recall_at_k" in report.reason


def test_first_model_for_a_market_passes_and_says_so():
    report = compare(CHAMPION, None)
    assert report.passed
    assert "no champion" in report.reason


def test_report_renders_markdown():
    md = compare(
        {"recall_at_k": 0.29, "precision_at_k": 0.06, "pr_auc": 0.08}, CHAMPION
    ).to_markdown()
    assert "FAIL" in md
    assert "| **recall_at_k** | 0.3000 | 0.2900 | -0.0100 | ≥ +0.01 | no |" in md


def test_evaluate_scores_both_models_on_the_same_rows():
    class Fixed:
        def __init__(self, noise):
            self.noise = noise

        def predict_proba(self, x):
            p = np.clip(x[:, 0] + self.noise * rng.standard_normal(len(x)), 0, 1)
            return np.c_[1 - p, p]

    rng = np.random.default_rng(0)
    import pandas as pd

    labels = rng.random(5000) < 0.05
    df = pd.DataFrame(
        {"signal": labels * 0.5 + rng.random(5000) * 0.5, "label": labels.astype(int)}
    )
    report = evaluate(Fixed(0.05), Fixed(0.5), df, lambda d: d[["signal"]].to_numpy())
    assert report.passed
    assert all(r["delta"] > 0 for r in report.rows)


def test_metrics_on_perfect_ranking():
    labels = np.r_[np.ones(5), np.zeros(95)]
    scores = np.linspace(1, 0, 100)
    m = evaluate_metrics(scores, labels, k_share=0.05)
    assert m == pytest.approx({"recall_at_k": 1.0, "precision_at_k": 1.0, "pr_auc": 1.0})
