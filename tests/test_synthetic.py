import pandas as pd
import pytest

from hp.synthetic import FEATURES, Scenario, daily_summary, generate


def _before_after(summary: pd.DataFrame, start_day: int, column: str) -> tuple[float, float]:
    return summary[column].iloc[:start_day].mean(), summary[column].iloc[start_day:].mean()


def test_same_seed_is_deterministic():
    a = generate(n_days=5, n_users=200, seed=7)
    b = generate(n_days=5, n_users=200, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a = generate(n_days=5, n_users=200, seed=7)
    b = generate(n_days=5, n_users=200, seed=8)
    assert not a.equals(b)


def test_shape_and_columns():
    df = generate(n_days=4, n_users=100, start_date="2026-03-01")
    assert len(df) == 400
    assert list(df.columns) == ["anchor_date", "user_id", *FEATURES, "label"]
    assert df["anchor_date"].min() == pd.Timestamp("2026-03-01")
    assert df["anchor_date"].nunique() == 4


def test_baseline_positive_rate_is_realistic():
    df = generate(n_days=10, n_users=5000)
    assert 0.005 < df["label"].mean() < 0.05


def test_covariate_shift_moves_feature_mean():
    scenario = Scenario("covariate_shift", start_day=10, features=("sessions",), magnitude=0.5)
    summary = daily_summary(generate(n_days=20, n_users=3000, scenarios=[scenario]))
    before, after = _before_after(summary, 10, "sessions")
    assert after / before == pytest.approx(1.5, rel=0.05)


def test_concept_shift_weakens_signal():
    """After a concept shift, add-to-cart says much less about who buys."""
    scenario = Scenario("concept_shift", start_day=10, magnitude=0.8)
    df = generate(n_days=20, n_users=5000, scenarios=[scenario])
    day = (df["anchor_date"] - df["anchor_date"].min()).dt.days

    def lift(part: pd.DataFrame) -> float:
        carted = part["add_to_cart"] > 0
        return part.loc[carted, "label"].mean() / part.loc[~carted, "label"].mean()

    assert lift(df[day >= 10]) < 0.7 * lift(df[day < 10])


def test_concept_shift_keeps_positive_rate():
    scenario = Scenario("concept_shift", start_day=10, magnitude=0.8)
    summary = daily_summary(generate(n_days=20, n_users=5000, scenarios=[scenario]))
    before, after = _before_after(summary, 10, "positive_rate")
    assert after == pytest.approx(before, rel=0.25)


def test_tracking_outage_drops_labels_then_recovers():
    scenario = Scenario("tracking_outage", start_day=5, end_day=8, magnitude=1.0)
    summary = daily_summary(generate(n_days=12, n_users=3000, scenarios=[scenario]))
    rates = summary["positive_rate"]
    assert (rates.iloc[5:8] == 0).all()
    assert rates.iloc[8:].min() > 0


def test_unknown_feature_is_rejected():
    with pytest.raises(ValueError, match="unknown"):
        generate(n_days=2, n_users=10, scenarios=[Scenario("covariate_shift", 0, features=("x",))])
