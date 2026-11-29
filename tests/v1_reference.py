"""The v1 drift logic, reproduced only so regression tests can show what v2 fixes.

Each function keeps exactly one defect described in docs/adr/001. Not used by
the package.
"""

import numpy as np
import pandas as pd


def psi_independent_bins(reference, current, bins=10):
    """Defect: each sample is binned over its own range, so a pure shift is invisible."""
    ref = np.histogram(reference, bins=bins)[0] / len(reference) + 1e-6
    cur = np.histogram(current, bins=bins)[0] / len(current) + 1e-6
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def js_squared(distance: float) -> float:
    """Defect: the JS distance was squared, but thresholds were set for the distance."""
    return distance**2


def baseline_including_today(series: pd.Series, window: int = 7) -> pd.Series:
    """Defect: the rolling baseline includes the day being judged."""
    return series.rolling(window).mean()


def weighted_sum(values, importance):
    """Defect: a plain weighted sum, so one severe feature equals many mild ones."""
    total = sum(importance.values())
    return sum(values[f] * importance[f] / total for f in values)


def concept_flag_count(flags: dict[str, bool]) -> bool:
    """Defect: retrain when >= 3 flags fire, even if they share one upstream source."""
    return sum(flags.values()) >= 3
