"""Train a candidate: three algorithms, sliding-window validation, refit the winner.

Callers pass only rows whose labels have resolved (anchor date + 3 days), and
keep the gate's evaluation window out of ``df``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from hp.metrics import recall_at_k
from hp.synthetic import CATEGORICAL_FEATURES, CATEGORIES, NUMERIC_FEATURES

ALGORITHMS = ("lightgbm", "xgboost", "catboost")


def to_matrix(df: pd.DataFrame) -> np.ndarray:
    """Numeric features plus a fixed one-hot encoding, so every model sees the same columns."""
    parts = [df[list(NUMERIC_FEATURES)].to_numpy(float)]
    for feature in CATEGORICAL_FEATURES:
        parts.append(np.stack([(df[feature] == v).to_numpy(float) for v in CATEGORIES[feature]], 1))
    return np.hstack(parts)


def make_model(algorithm: str, seed: int = 0):
    common = {"n_estimators": 200, "learning_rate": 0.05, "random_state": seed}
    if algorithm == "lightgbm":
        return LGBMClassifier(num_leaves=15, min_child_samples=50, verbose=-1, **common)
    if algorithm == "xgboost":
        return XGBClassifier(max_depth=4, min_child_weight=5, eval_metric="logloss", **common)
    if algorithm == "catboost":
        return CatBoostClassifier(
            iterations=common["n_estimators"],
            learning_rate=common["learning_rate"],
            depth=4,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(f"unknown algorithm: {algorithm}")


def undersample(
    x: np.ndarray, y: np.ndarray, negatives_per_positive: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Keep every buyer and a random share of non-buyers. Ranking metrics are unaffected."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    keep = rng.choice(neg, min(len(neg), len(pos) * negatives_per_positive), replace=False)
    idx = np.sort(np.concatenate([pos, keep]))
    return x[idx], y[idx]


def sliding_windows(
    dates: pd.Series, valid_days: int = 7, n_folds: int = 3
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-train / next-week-valid folds, latest last. Validation is always later than training."""
    days = np.sort(dates.unique())
    folds = []
    for i in range(n_folds, 0, -1):
        valid_end = len(days) - (i - 1) * valid_days
        valid = days[valid_end - valid_days : valid_end]
        train = days[: valid_end - valid_days]
        if len(train) < valid_days:
            continue
        folds.append((dates.isin(train).to_numpy(), dates.isin(valid).to_numpy()))
    return folds


@dataclass
class TrainingResult:
    algorithm: str
    model: object
    cv: pd.DataFrame  # one row per (algorithm, fold)

    @property
    def summary(self) -> dict[str, float]:
        return self.cv.groupby("algorithm")["recall_at_k"].mean().to_dict()


def train_candidate(
    df: pd.DataFrame,
    algorithms: tuple[str, ...] = ALGORITHMS,
    k_share: float = 0.05,
    negatives_per_positive: int = 10,
    seed: int = 0,
) -> TrainingResult:
    rng = np.random.default_rng(seed)
    x, y = to_matrix(df), df["label"].to_numpy()
    rows = []
    for fold, (train, valid) in enumerate(sliding_windows(df["anchor_date"])):
        xt, yt = undersample(x[train], y[train], negatives_per_positive, rng)
        k = max(1, int(valid.sum() * k_share))
        for algorithm in algorithms:
            model = make_model(algorithm, seed).fit(xt, yt)
            score = model.predict_proba(x[valid])[:, 1]
            rows.append(
                {
                    "algorithm": algorithm,
                    "fold": fold,
                    "recall_at_k": recall_at_k(score, y[valid], k),
                }
            )
    cv = pd.DataFrame(rows)
    best = cv.groupby("algorithm")["recall_at_k"].mean().idxmax()
    final = make_model(best, seed).fit(*undersample(x, y, negatives_per_positive, rng))
    return TrainingResult(best, final, cv)
