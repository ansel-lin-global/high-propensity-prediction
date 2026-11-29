"""Online metrics computed once the 3-day labels have arrived."""

from __future__ import annotations

import numpy as np
import pandas as pd


def recall_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Share of the day's actual buyers that are in the top ``k`` scores. NaN if nobody bought."""
    labels = np.asarray(labels)
    positives = labels.sum()
    if positives == 0:
        return float("nan")
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(labels[top].sum() / positives)


def daily_online_metrics(df: pd.DataFrame, score_col: str, k_share: float = 0.05) -> pd.DataFrame:
    """Per anchor date: recall@k with k = ``k_share`` of the day's users, and the buyer count."""
    rows = {}
    for date, day in df.groupby("anchor_date"):
        k = max(1, int(len(day) * k_share))
        rows[date] = {
            "recall_at_k": recall_at_k(day[score_col].to_numpy(), day["label"].to_numpy(), k),
            "positive_count": int(day["label"].sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("anchor_date")
