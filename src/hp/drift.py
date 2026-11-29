"""Drift signals as diagnostic evidence, not as a retrain switch.

Design (see docs/adr/001-drift-scoring-redesign.md):
- Numeric features: PSI on bins taken from the reference sample, so both samples
  are counted on the same intervals.
- Categorical features: Jensen-Shannon *distance* (base 2, in [0, 1]).
- Each feature is compared with its own noise floor, estimated by resampling the
  reference, instead of folklore thresholds like PSI 0.1 / 0.25.
- Per-feature results are always kept. The importance-weighted p-norm aggregate
  is a summary for reports; nothing triggers on it.
- Concept signals are reported one by one with the data source they come from,
  and baselines never include the window being evaluated.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

_EPS = 1e-6


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with bin edges from reference quantiles."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate(([-np.inf], inner, [np.inf]))
    ref = _shares(np.histogram(reference, edges)[0])
    cur = _shares(np.histogram(current, edges)[0])
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def js_distance(reference: Sequence, current: Sequence) -> float:
    """Jensen-Shannon distance between two categorical samples (base 2, 0..1)."""
    ref_counts = pd.Series(reference).value_counts()
    cur_counts = pd.Series(current).value_counts()
    categories = ref_counts.index.union(cur_counts.index)
    p = ref_counts.reindex(categories, fill_value=0).to_numpy(float)
    q = cur_counts.reindex(categories, fill_value=0).to_numpy(float)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    divergence = (_kl(p, m) + _kl(q, m)) / 2
    return float(np.sqrt(max(divergence, 0.0)))


def noise_floor(
    reference: np.ndarray | Sequence,
    sample_size: int,
    categorical: bool,
    n_boot: int = 200,
    quantile: float = 0.99,
    seed: int = 0,
) -> float:
    """The drift value two same-sized draws from the reference reach by chance.

    A value above this floor is unlikely to be sampling noise at this sample
    size, which a fixed threshold cannot say: PSI from pure noise shrinks as
    samples grow, so a fixed cut-off is too strict for small markets and far too
    loose for large ones.
    """
    rng = np.random.default_rng(seed)
    reference = np.asarray(reference)
    metric = js_distance if categorical else psi
    values = [
        metric(
            rng.choice(reference, sample_size, replace=True),
            rng.choice(reference, sample_size, replace=True),
        )
        for _ in range(n_boot)
    ]
    return float(np.quantile(values, quantile))


def feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: Sequence[str],
    categorical: Sequence[str],
    seed: int = 0,
) -> pd.DataFrame:
    """One row per feature: metric, value, noise floor and whether it exceeds it."""
    rows = []
    for feature in [*numeric, *categorical]:
        is_cat = feature in categorical
        value = (js_distance if is_cat else psi)(reference[feature], current[feature])
        floor = noise_floor(reference[feature], len(current), is_cat, seed=seed)
        rows.append(
            {
                "feature": feature,
                "metric": "js_distance" if is_cat else "psi",
                "value": value,
                "noise_floor": floor,
                "drifted": value > floor,
            }
        )
    return pd.DataFrame(rows).sort_values("value", ascending=False, ignore_index=True)


def aggregate(values: Mapping[str, float], importance: Mapping[str, float], p: float = 3) -> float:
    """Importance-weighted p-norm of per-feature drift values.

    With p > 1 a large drift on one important feature is not averaged away by
    many quiet features, unlike a plain weighted sum (p = 1).
    """
    features = list(values)
    v = np.array([values[f] for f in features], dtype=float)
    w = np.array([importance.get(f, 0.0) for f in features], dtype=float)
    if w.sum() == 0:
        raise ValueError("importance has no weight on the given features")
    w = w / w.sum()
    return float(np.sum(w * np.abs(v) ** p) ** (1 / p))


def trailing_baseline(series: pd.Series, window: int, baseline: int) -> pd.DataFrame:
    """For each day: mean of the last ``window`` days and of the ``baseline`` days before them.

    The baseline stops where the window starts, so a drop inside the window
    cannot pull its own reference down.
    """
    recent = series.rolling(window, min_periods=window).mean()
    reference = series.shift(window).rolling(baseline, min_periods=baseline)
    return pd.DataFrame(
        {"recent": recent, "baseline_mean": reference.mean(), "baseline_std": reference.std()}
    )


# Which upstream query each concept signal is computed from. Signals that share
# a source fail together when that source breaks, so they are one piece of
# evidence, not several.
CONCEPT_SIGNAL_SOURCES = {
    "recall_at_k": "purchase_events",
    "precision_at_k": "purchase_events",
    "conversion_rate": "purchase_events",
    "score_mean": "predictions",
}


def concept_signals(daily: pd.DataFrame, window: int = 7, baseline: int = 28) -> pd.DataFrame:
    """Latest change of each concept signal against its own baseline, with its source.

    ``daily`` is indexed by date with one column per signal in
    ``CONCEPT_SIGNAL_SOURCES``.
    """
    rows = []
    for signal, source in CONCEPT_SIGNAL_SOURCES.items():
        if signal not in daily:
            continue
        last = trailing_baseline(daily[signal], window, baseline).iloc[-1]
        z = (last["recent"] - last["baseline_mean"]) / last["baseline_std"]
        rows.append(
            {
                "signal": signal,
                "source": source,
                "recent": last["recent"],
                "baseline_mean": last["baseline_mean"],
                "z": z,
            }
        )
    return pd.DataFrame(rows)


def independent_sources_moved(signals: pd.DataFrame, z_threshold: float = 2.0) -> list[str]:
    """Distinct sources with at least one signal beyond ``z_threshold`` in either direction."""
    moved = signals[signals["z"].abs() > z_threshold]
    return sorted(moved["source"].unique())


def _shares(counts: np.ndarray) -> np.ndarray:
    shares = counts / counts.sum()
    return np.clip(shares, _EPS, None)


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))
