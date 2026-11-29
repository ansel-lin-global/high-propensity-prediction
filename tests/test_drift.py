import numpy as np
import pandas as pd
import pytest

from hp import drift
from tests import failure_modes as naive

rng = np.random.default_rng(0)


# --- Regression tests: each pitfall fails the naive logic, passes hp.drift ---


def test_pure_shift_is_caught_by_shared_bins():
    reference = rng.normal(0, 1, 5000)
    shifted = reference + 1.0
    assert naive.psi_independent_bins(reference, shifted) < 0.01  # sees nothing
    assert drift.psi(reference, shifted) > 0.25


def test_js_is_compared_as_distance():
    reference = ["a"] * 70 + ["b"] * 30
    current = ["a"] * 40 + ["b"] * 60
    distance = drift.js_distance(reference, current)
    threshold = 0.1  # calibrated on the distance scale
    assert naive.js_squared(distance) < threshold  # calls this "no drift"
    assert distance > threshold


def test_baseline_excludes_the_window_being_judged():
    series = pd.Series([0.30] * 40 + [0.10] * 7)
    naive_baseline = naive.baseline_including_today(series).iloc[-1]
    trailing = drift.trailing_baseline(series, window=7, baseline=28).iloc[-1]
    assert naive_baseline == pytest.approx(0.10)  # the drop hides inside its own baseline
    assert trailing["baseline_mean"] == pytest.approx(0.30)
    assert trailing["recent"] == pytest.approx(0.10)


def test_one_severe_feature_outranks_many_mild_ones():
    importance = {"key": 0.3, **{f"minor{i}": 0.1 for i in range(7)}}
    concentrated = {"key": 0.7, **{f"minor{i}": 0.0 for i in range(7)}}
    diffuse = {"key": 0.0, **{f"minor{i}": 0.3 for i in range(7)}}
    assert naive.weighted_sum(concentrated, importance) == pytest.approx(
        naive.weighted_sum(diffuse, importance)
    )
    assert drift.aggregate(concentrated, importance) > 1.5 * drift.aggregate(diffuse, importance)


def test_one_broken_source_counts_once():
    days = pd.date_range("2026-01-01", periods=40)
    healthy = np.r_[rng.normal(0.3, 0.02, 33), np.full(7, 0.02)]  # purchase events vanish
    daily = pd.DataFrame(
        {
            "recall_at_k": healthy,
            "precision_at_k": healthy / 10,
            "conversion_rate": healthy / 20,
            "score_mean": rng.normal(0.05, 0.001, 40),
        },
        index=days,
    )
    signals = drift.concept_signals(daily)
    fired = {row.signal: abs(row.z) > 2 for row in signals.itertuples()}
    assert naive.concept_flag_count(fired)  # would retrain on broken labels
    assert drift.independent_sources_moved(signals) == ["purchase_events"]


# --- Behaviour --------------------------------------------------------------


def test_psi_of_identical_samples_is_zero():
    x = rng.normal(size=1000)
    assert drift.psi(x, x) == pytest.approx(0, abs=1e-9)


def test_psi_handles_low_cardinality_counts():
    reference = rng.poisson(0.3, 2000)  # mostly zeros: many duplicate quantiles
    assert drift.psi(reference, reference) == pytest.approx(0, abs=1e-9)
    assert drift.psi(reference, reference + 2) > 1


def test_js_distance_bounds_and_unseen_categories():
    assert drift.js_distance(["a", "b"], ["a", "b"]) == pytest.approx(0)
    assert drift.js_distance(["a"] * 10, ["b"] * 10) == pytest.approx(1)


def test_noise_floor_shrinks_with_sample_size():
    reference = rng.normal(size=20000)
    small = drift.noise_floor(reference, 200, categorical=False)
    large = drift.noise_floor(reference, 20000, categorical=False)
    assert large < small / 10


def test_feature_drift_flags_only_the_shifted_feature():
    from hp.synthetic import CATEGORICAL_FEATURES, NUMERIC_FEATURES, Scenario, generate

    df = generate(
        n_days=4,
        n_users=3000,
        scenarios=[Scenario("covariate_shift", 2, features=("sessions",), magnitude=0.3)],
    )
    day = df["anchor_date"].dt.day
    result = drift.feature_drift(
        df[day <= 2], df[day > 2], NUMERIC_FEATURES, CATEGORICAL_FEATURES
    ).set_index("feature")
    # A 99% noise floor still lets about 1 in 100 quiet features through by
    # chance, so assert the shifted feature stands out rather than that it is alone.
    ratio = result["value"] / result["noise_floor"]
    assert result.loc["sessions", "drifted"]
    assert ratio["sessions"] > 5 * ratio.drop("sessions").max()
    assert result.index[0] == "sessions"  # sorted by value


def test_aggregate_rejects_zero_importance():
    with pytest.raises(ValueError):
        drift.aggregate({"a": 0.5}, {"b": 1.0})
