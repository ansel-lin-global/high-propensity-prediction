"""Naive drift logic the package is designed against.

Each function reproduces exactly one pitfall described in docs/adr/001, so a
regression test can show it failing where `hp.drift` passes. Not used by the
package.
"""

import numpy as np
import pandas as pd


def psi_independent_bins(reference, current, bins=10):
    """Pitfall: each sample is binned over its own range, so a pure shift is invisible."""
    ref = np.histogram(reference, bins=bins)[0] / len(reference) + 1e-6
    cur = np.histogram(current, bins=bins)[0] / len(current) + 1e-6
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def js_squared(distance: float) -> float:
    """Pitfall: the JS distance was squared, but thresholds were set for the distance."""
    return distance**2


def baseline_including_today(series: pd.Series, window: int = 7) -> pd.Series:
    """Pitfall: the rolling baseline includes the day being judged."""
    return series.rolling(window).mean()


def weighted_sum(values, importance):
    """Pitfall: a plain weighted sum, so one severe feature equals many mild ones."""
    total = sum(importance.values())
    return sum(values[f] * importance[f] / total for f in values)


def concept_flag_count(flags: dict[str, bool]) -> bool:
    """Pitfall: retrain when >= 3 flags fire, even if they share one upstream source."""
    return sum(flags.values()) >= 3
