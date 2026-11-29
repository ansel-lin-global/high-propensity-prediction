"""Synthetic GA4-like data with injectable drift scenarios.

Each row is one user on one anchor date: behaviour aggregated over the look-back
window, plus a label saying whether the user purchased in the next 3 days.
Users are drawn fresh each day; that is enough to exercise drift and retraining
logic without pretending to model real user journeys.

Scenarios:
- ``covariate_shift``: selected numeric features scale by ``1 + magnitude``;
  the purchase rule itself does not change.
- ``concept_shift``: a ``magnitude`` share of the purchase rule moves to a new
  rule over the same features (who buys changes: paid traffic and browsing
  matter more, add-to-cart less). The pre-shift model ranks worse while the
  overall purchase rate stays about the same, and retraining can recover.
- ``tracking_outage``: a ``magnitude`` share of purchase events is lost, as when
  an upstream tag breaks. Behaviour is unchanged; only the labels are wrong.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

NUMERIC_FEATURES = (
    "sessions",
    "product_views",
    "add_to_cart",
    "avg_engagement_sec",
    "days_since_last_visit",
)
CATEGORICAL_FEATURES = ("device_category", "traffic_source")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

_DEVICES = (("mobile", 0.6), ("desktop", 0.35), ("tablet", 0.05))
_SOURCES = (("organic", 0.4), ("paid", 0.3), ("direct", 0.2), ("email", 0.1))
CATEGORIES = {
    "device_category": [v for v, _ in _DEVICES],
    "traffic_source": [v for v, _ in _SOURCES],
}
_INTERCEPT = -5.6  # gives a ~1% purchase rate, in line with e-commerce baselines

ScenarioKind = Literal["covariate_shift", "concept_shift", "tracking_outage"]


@dataclass(frozen=True)
class Scenario:
    kind: ScenarioKind
    start_day: int
    end_day: int | None = None  # exclusive; None means until the last day
    features: tuple[str, ...] = ()  # covariate_shift only
    magnitude: float = 1.0

    def active(self, day: int) -> bool:
        return day >= self.start_day and (self.end_day is None or day < self.end_day)


def generate(
    n_days: int = 120,
    n_users: int = 5000,
    start_date: str = "2026-01-01",
    scenarios: Sequence[Scenario] = (),
    seed: int = 0,
) -> pd.DataFrame:
    for s in scenarios:
        unknown = set(s.features) - set(NUMERIC_FEATURES)
        if unknown:
            raise ValueError(f"unknown numeric feature(s) in scenario: {sorted(unknown)}")

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_days, freq="D")
    days = []
    for day, date in enumerate(dates):
        active = [s for s in scenarios if s.active(day)]
        frame = _one_day(rng, n_users, active)
        frame.insert(0, "anchor_date", date)
        frame.insert(1, "user_id", rng.integers(0, n_users * 20, size=n_users))
        days.append(frame)
    return pd.concat(days, ignore_index=True)


def daily_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per anchor date: row count, purchase rate and the mean of each numeric feature."""
    grouped = df.groupby("anchor_date")
    summary = grouped[list(NUMERIC_FEATURES)].mean()
    summary.insert(0, "positive_rate", grouped["label"].mean())
    summary.insert(0, "n", grouped.size())
    return summary


def _one_day(rng: np.random.Generator, n: int, active: list[Scenario]) -> pd.DataFrame:
    activity = rng.gamma(shape=1.0, scale=1.0, size=n)
    sessions = rng.poisson(1 + 2 * activity)
    product_views = rng.poisson(3 * sessions)
    df = pd.DataFrame(
        {
            "sessions": sessions,
            "product_views": product_views,
            "add_to_cart": rng.binomial(product_views, 0.04),
            "avg_engagement_sec": np.round(rng.lognormal(4 + 0.3 * activity, 0.6), 1),
            "days_since_last_visit": np.minimum(rng.geometric(0.3, size=n) - 1, 9),
            "device_category": _choice(rng, _DEVICES, n),
            "traffic_source": _choice(rng, _SOURCES, n),
        }
    )

    for s in active:
        if s.kind == "covariate_shift":
            for f in s.features:
                scaled = df[f] * (1 + s.magnitude)
                df[f] = scaled.round().astype(int) if df[f].dtype.kind == "i" else scaled

    signal = true_signal(df)
    for s in active:
        if s.kind == "concept_shift":
            # The part of the new rule not already in the old one, rescaled to the
            # old rule's spread, so mixing the two keeps the purchase rate steady.
            centred = signal - signal.mean()
            new = _shifted_signal(df)
            new = new - new.mean()
            new = new - (new @ centred) / (centred @ centred) * centred
            new = new / new.std() * signal.std() + signal.mean()
            m = s.magnitude
            signal = (
                np.sqrt(1 - m) * signal
                + np.sqrt(m) * new
                + (1 - np.sqrt(1 - m) - np.sqrt(m)) * signal.mean()
            )

    label = rng.random(n) < 1 / (1 + np.exp(-(_INTERCEPT + signal)))
    for s in active:
        if s.kind == "tracking_outage":
            label &= rng.random(n) >= s.magnitude

    df["label"] = label.astype(int)
    return df


def true_signal(df: pd.DataFrame) -> np.ndarray:
    """The pre-drift purchase rule. Scoring with it stands in for a model trained before drift."""
    return (
        1.2 * np.log1p(df["add_to_cart"])
        + 0.5 * np.log1p(df["sessions"])
        + 0.3 * np.log(df["avg_engagement_sec"] / 60)
        - 0.15 * df["days_since_last_visit"]
        + 0.6 * (df["traffic_source"] == "email")
        + 0.2 * (df["device_category"] == "desktop")
    ).to_numpy()


def _shifted_signal(df: pd.DataFrame) -> np.ndarray:
    return (
        0.2 * np.log1p(df["add_to_cart"])
        + 0.9 * np.log1p(df["product_views"])
        + 1.0 * (df["traffic_source"] == "paid")
        + 0.1 * df["days_since_last_visit"]
        + 0.5 * (df["device_category"] == "mobile")
    ).to_numpy()


def _choice(rng: np.random.Generator, options: tuple[tuple[str, float], ...], n: int) -> np.ndarray:
    values, probs = zip(*options, strict=True)
    return rng.choice(values, size=n, p=probs)
