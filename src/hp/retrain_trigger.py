"""Decide each day whether concept drift justifies an automatic retrain.

A trigger only produces a *candidate*. Promotion still needs the gate and a
person (docs/adr/003). The rule and its guards are explained in
docs/adr/002-conditional-retrain-trigger.md.

The function is deterministic and has no side effects: it returns a decision
with a reason, and the caller records it whether or not it triggers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TriggerConfig:
    window: int = 7  # days in the recent mean
    baseline: int = 28  # days in the reference mean, before the window
    k: float = 2.0  # breach when recent < baseline - k * sigma (z value; ADR 002)
    consecutive: int = 3  # breach must hold this many days in a row
    min_positives: int = 200  # buyers needed inside the window to trust recall
    cooldown_days: int = 14  # between two automatic retrains
    blackout_days: int = 7  # either side of a scheduled training


@dataclass(frozen=True)
class TriggerState:
    last_auto_retrain: date | None = None
    scheduled_training: Sequence[date] = ()
    candidate_pending: bool = False
    data_quality_ok: bool = True


@dataclass(frozen=True)
class Decision:
    day: date
    trigger: bool
    reason: str
    details: dict = field(default_factory=dict)


def breach_series(daily: pd.DataFrame, config: TriggerConfig) -> pd.DataFrame:
    """Per day: recent mean, baseline mean, sigma, and whether recent is below the line.

    Sigma is the standard error of (recent mean - baseline mean), from the
    market's own day-to-day spread in the baseline period. ``k`` is therefore a
    z value, and each market gets a threshold that matches its own noise.
    """
    recall = daily["recall_at_k"]
    recent = recall.rolling(config.window, min_periods=config.window).mean()
    earlier = recall.shift(config.window)
    # A few missing days (no buyers, so no recall) should not blank out the baseline.
    reference = earlier.rolling(config.baseline, min_periods=config.baseline * 3 // 4)
    baseline = reference.mean()
    sigma = reference.std() * np.sqrt(1 / config.window + 1 / config.baseline)
    line = baseline - config.k * sigma
    out = pd.DataFrame({"recent": recent, "baseline": baseline, "sigma": sigma, "line": line})
    out["breach"] = out["recent"] < out["line"]
    out["window_positives"] = (
        daily["positive_count"].rolling(config.window, min_periods=config.window).sum()
    )
    return out


def decide(
    daily: pd.DataFrame, state: TriggerState, config: TriggerConfig = TriggerConfig()
) -> Decision:
    """Decision for the last day in ``daily`` (indexed by date, columns recall_at_k, positive_count)."""
    today = pd.Timestamp(daily.index[-1]).date()
    s = breach_series(daily, config)
    last = s.iloc[-1]
    details = {k: _plain(v) for k, v in last.items()}

    def no(reason: str) -> Decision:
        return Decision(today, False, reason, details)

    if not state.data_quality_ok:
        return no("blocked: data quality gate failed")
    if pd.isna(last["window_positives"]) or pd.isna(last["line"]):
        return no("not enough history")
    if last["window_positives"] < config.min_positives:
        return no(
            f"too few buyers to trust recall: {int(last['window_positives'])} < {config.min_positives}"
        )
    streak = _trailing_true(s["breach"])
    details["breach_streak"] = streak
    if streak < config.consecutive:
        return no(f"no sustained drop: breach streak {streak}/{config.consecutive}")
    if state.candidate_pending:
        return no("suppressed: a candidate is already waiting for approval")
    if state.last_auto_retrain and (today - state.last_auto_retrain).days < config.cooldown_days:
        return no(f"suppressed: cooldown since {state.last_auto_retrain}")
    for scheduled in state.scheduled_training:
        if abs((today - scheduled).days) <= config.blackout_days:
            return no(f"suppressed: scheduled training on {scheduled}")
    return Decision(today, True, "recall@k below its own baseline", details)


def simulate(
    daily: pd.DataFrame,
    config: TriggerConfig = TriggerConfig(),
    scheduled_training: Sequence[date] = (),
) -> list[Decision]:
    """Replay ``decide`` day by day, as the daily job would, honouring the cooldown.

    Candidates are assumed to be resolved the same day, so ``candidate_pending``
    never blocks here; the demo models the approval wait.
    """
    decisions = []
    last: date | None = None
    for i in range(1, len(daily) + 1):
        d = decide(daily.iloc[:i], TriggerState(last, scheduled_training), config)
        if d.trigger:
            last = d.day
        decisions.append(d)
    return decisions


def _trailing_true(flags: pd.Series) -> int:
    count = 0
    for value in reversed(flags.to_list()):
        if not value:
            break
        count += 1
    return count


def _plain(value):
    if pd.isna(value):
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    return round(float(value), 4)
