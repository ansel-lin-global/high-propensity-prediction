"""Compare a Challenger with the current Champion before anyone may promote it.

Without a gate, a training run that picks the best of three algorithms by recall
would overwrite production without ever comparing with the model already there.
See docs/adr/003-registry-and-promotion-gate.md.

Both models must be scored on the same evaluation data. Comparing metrics
logged at training time would compare different periods.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from hp.metrics import recall_at_k


@dataclass(frozen=True)
class MetricRule:
    name: str
    # Smallest acceptable (Challenger - Champion). Positive: must improve by at
    # least this much. Negative: may fall behind by at most this much.
    min_delta: float
    primary: bool = False


DEFAULT_RULES = (
    # A promotion costs a reviewer's time and some risk; a candidate that is
    # merely as good as production is not worth it.
    MetricRule("recall_at_k", min_delta=0.01, primary=True),
    MetricRule("precision_at_k", min_delta=-0.002),
    MetricRule("pr_auc", min_delta=-0.005),
)


@dataclass(frozen=True)
class GateReport:
    passed: bool
    reason: str
    rows: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"**Gate: {'PASS' if self.passed else 'FAIL'}**: {self.reason}",
            "",
            "| metric | champion | challenger | delta | required | ok |",
            "|---|---|---|---|---|---|",
        ]
        for r in self.rows:
            champion = "–" if r["champion"] is None else f"{r['champion']:.4f}"
            delta = "–" if r["delta"] is None else f"{r['delta']:+.4f}"
            name = f"**{r['metric']}**" if r["primary"] else r["metric"]
            lines.append(
                f"| {name} | {champion} | {r['challenger']:.4f} | {delta} "
                f"| ≥ {r['min_delta']:+} | {'yes' if r['ok'] else 'no'} |"
            )
        return "\n".join(lines)


def evaluate_metrics(scores: np.ndarray, labels: np.ndarray, k_share: float = 0.05) -> dict:
    labels = np.asarray(labels)
    k = max(1, int(len(labels) * k_share))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return {
        "recall_at_k": recall_at_k(scores, labels, k),
        "precision_at_k": float(labels[top].mean()),
        "pr_auc": float(average_precision_score(labels, scores)),
    }


def compare(
    challenger: Mapping[str, float],
    champion: Mapping[str, float] | None,
    rules: Sequence[MetricRule] = DEFAULT_RULES,
) -> GateReport:
    """Pass when every metric's change against the Champion meets its ``min_delta``."""
    rows = []
    for rule in rules:
        new = challenger[rule.name]
        old = None if champion is None else champion[rule.name]
        delta = None if old is None else new - old
        rows.append(
            {
                "metric": rule.name,
                "primary": rule.primary,
                "champion": old,
                "challenger": new,
                "delta": delta,
                "min_delta": rule.min_delta,
                # Rounded so that a 0.31 vs 0.30 comparison is not lost to float error.
                "ok": delta is None or round(delta, 9) >= rule.min_delta,
            }
        )
    if champion is None:
        return GateReport(True, "no champion yet: first model for this market", rows)
    failed = [r["metric"] for r in rows if not r["ok"]]
    if failed:
        return GateReport(False, f"not enough better than champion on: {', '.join(failed)}", rows)
    return GateReport(
        True, "better than champion on the primary metric, others within limits", rows
    )


def evaluate(
    challenger_model, champion_model, eval_df: pd.DataFrame, feature_fn, **kwargs
) -> GateReport:
    """Score both models on ``eval_df`` and compare. ``feature_fn`` maps rows to model input."""
    x, y = feature_fn(eval_df), eval_df["label"].to_numpy()
    new = evaluate_metrics(challenger_model.predict_proba(x)[:, 1], y)
    old = (
        None
        if champion_model is None
        else evaluate_metrics(champion_model.predict_proba(x)[:, 1], y)
    )
    return compare(new, old, **kwargs)
