from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from hp.metrics import daily_online_metrics, recall_at_k
from hp.retrain_trigger import TriggerConfig, TriggerState, decide, simulate
from hp.synthetic import Scenario, generate, true_signal

START = date(2026, 1, 1)


def daily(recall: list[float], positives: int = 50) -> pd.DataFrame:
    index = pd.date_range(START, periods=len(recall), name="anchor_date")
    return pd.DataFrame({"recall_at_k": recall, "positive_count": positives}, index=index)


def noisy(n: int, mean: float = 0.30, seed: int = 0) -> list[float]:
    return list(np.random.default_rng(seed).normal(mean, 0.03, n))


DROP = noisy(60) + [0.15] * 7  # sustained drop on the last 7 days
LAST_DAY = START + timedelta(days=len(DROP) - 1)


@pytest.mark.parametrize(
    ("series", "positives", "state", "trigger", "reason"),
    [
        (DROP, 50, TriggerState(), True, "below its own baseline"),
        (noisy(67), 50, TriggerState(), False, "no sustained drop"),
        (noisy(60) + [0.15] * 2, 50, TriggerState(), False, "streak 2/3"),
        (DROP[:20], 50, TriggerState(), False, "not enough history"),
        (DROP, 20, TriggerState(), False, "too few buyers"),
        (DROP, 50, TriggerState(data_quality_ok=False), False, "data quality"),
        (DROP, 50, TriggerState(candidate_pending=True), False, "already waiting"),
        (
            DROP,
            50,
            TriggerState(last_auto_retrain=LAST_DAY - timedelta(days=10)),
            False,
            "cooldown",
        ),
        (DROP, 50, TriggerState(last_auto_retrain=LAST_DAY - timedelta(days=14)), True, "baseline"),
        (
            DROP,
            50,
            TriggerState(scheduled_training=[LAST_DAY + timedelta(days=5)]),
            False,
            "scheduled",
        ),
        (
            DROP,
            50,
            TriggerState(scheduled_training=[LAST_DAY + timedelta(days=30)]),
            True,
            "baseline",
        ),
    ],
    ids=[
        "drop-triggers",
        "noise-only",
        "drop-too-short",
        "short-history",
        "few-buyers",
        "quality-gate",
        "candidate-pending",
        "in-cooldown",
        "cooldown-over",
        "near-scheduled-training",
        "far-from-scheduled-training",
    ],
)
def test_guards(series, positives, state, trigger, reason):
    decision = decide(daily(series, positives), state)
    assert decision.trigger is trigger
    assert reason in decision.reason
    assert decision.day == START + timedelta(days=len(series) - 1)


def test_every_decision_has_a_reason_and_numbers():
    decision = decide(daily(DROP), TriggerState())
    assert decision.details["recent"] == pytest.approx(0.15)
    assert decision.details["breach_streak"] == 7


def test_simulate_respects_cooldown():
    series = noisy(60) + [0.15] * 40
    triggers = [d.day for d in simulate(daily(series)) if d.trigger]
    assert len(triggers) >= 2
    assert all((b - a).days >= 14 for a, b in zip(triggers, triggers[1:], strict=False))


def test_recall_at_k():
    labels = np.array([1, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.1, 0.7, 0.2])
    assert recall_at_k(scores, labels, k=2) == 0.5
    assert np.isnan(recall_at_k(scores, np.zeros(5), k=2))


# --- Scenarios from hp.synthetic, scored by the pre-drift rule ----------------


def online(scenarios, n_days=100, seed=0):
    df = generate(n_days=n_days, n_users=5000, scenarios=scenarios, seed=seed)
    df["score"] = true_signal(df)
    return daily_online_metrics(df, "score")


def test_concept_shift_triggers_after_it_starts():
    decisions = simulate(online([Scenario("concept_shift", start_day=60, magnitude=0.7)]))
    triggers = [i for i, d in enumerate(decisions) if d.trigger]
    assert triggers, "concept shift should trigger"
    assert min(triggers) >= 60
    assert min(triggers) <= 60 + 10  # caught within ~10 days


def test_tracking_outage_does_not_trigger():
    decisions = simulate(online([Scenario("tracking_outage", 50, end_day=54, magnitude=1.0)]))
    assert not any(d.trigger for d in decisions)
    assert any("too few buyers" in d.reason for d in decisions[50:60])


def test_covariate_shift_alone_does_not_trigger():
    shift = Scenario("covariate_shift", 50, features=("sessions", "product_views"), magnitude=0.5)
    assert not any(d.trigger for d in simulate(online([shift])))
