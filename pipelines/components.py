"""KFP v2 components: thin wrappers around the same ``hp`` functions the demo runs.

Each component runs in an image built from this repo (see Dockerfile), so the
logic lives in ``src/hp`` and is unit-tested there; nothing here is logic.
In a deployment the input datasets are warehouse extracts; here they are files.
"""

import os

from kfp import dsl
from kfp.dsl import Dataset, Input, Markdown, Output

HP_IMAGE = os.environ.get("HP_IMAGE", "hp:latest")


@dsl.component(base_image=HP_IMAGE)
def train_and_gate(
    market: str,
    tracking_uri: str,
    trigger: str,
    training_rows: Input[Dataset],
    holdout_rows: Input[Dataset],
    gate_report: Output[Markdown],
) -> str:
    """Train a candidate, score it and the champion on the holdout, record the gate."""
    import pandas as pd

    from hp.promotion_gate import evaluate
    from hp.registry import Registry
    from hp.train import to_matrix, train_candidate

    train_df = pd.read_parquet(training_rows.path)
    holdout = pd.read_parquet(holdout_rows.path)
    registry = Registry(tracking_uri)
    champion = registry.champion(market)
    champion_model = None if champion is None else registry.load(champion)

    result = train_candidate(train_df)
    report = evaluate(result.model, champion_model, holdout, to_matrix)
    ref = registry.register_candidate(
        market, result.algorithm, result.model, metrics=result.summary, params={"trigger": trigger}
    )
    registry.record_gate(ref, report)
    with open(gate_report.path, "w") as f:
        f.write(report.to_markdown())
    return f"{ref.name}/{ref.version}"


@dsl.component(base_image=HP_IMAGE)
def score_audience(
    market: str, tracking_uri: str, k_share: float, users: Input[Dataset], audience: Output[Dataset]
):
    """Score today's users with the market's champion and keep the top ``k_share``."""
    import pandas as pd

    from hp.registry import Registry
    from hp.train import to_matrix

    registry = Registry(tracking_uri)
    ref = registry.champion(market)
    df = pd.read_parquet(users.path)
    df["score"] = registry.load(ref).predict_proba(to_matrix(df))[:, 1]
    top = df.nlargest(max(1, int(len(df) * k_share)), "score")
    top.assign(model=f"{ref.name}/v{ref.version}")[
        ["anchor_date", "user_id", "score", "model"]
    ].to_parquet(audience.path)


@dsl.component(base_image=HP_IMAGE)
def feature_drift_report(
    reference_rows: Input[Dataset], current_rows: Input[Dataset], report: Output[Dataset]
):
    """Per-feature drift against the champion's training data. Evidence only."""
    import pandas as pd

    from hp.drift import feature_drift
    from hp.synthetic import CATEGORICAL_FEATURES, NUMERIC_FEATURES

    result = feature_drift(
        pd.read_parquet(reference_rows.path),
        pd.read_parquet(current_rows.path),
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
    )
    result.to_csv(report.path, index=False)


@dsl.component(base_image=HP_IMAGE)
def retrain_decision(
    online_metrics: Input[Dataset],
    last_auto_retrain: str,
    retrain_in_progress: bool,
    data_quality_ok: bool,
    decision: Output[Dataset],
) -> bool:
    """Today's trigger decision, written whether or not it triggers."""
    import json
    from datetime import date

    import pandas as pd

    from hp.retrain_trigger import TriggerState, decide

    daily = pd.read_csv(online_metrics.path, parse_dates=["anchor_date"]).set_index("anchor_date")
    state = TriggerState(
        last_auto_retrain=date.fromisoformat(last_auto_retrain) if last_auto_retrain else None,
        candidate_pending=retrain_in_progress,
        data_quality_ok=data_quality_ok,
    )
    d = decide(daily, state)
    with open(decision.path, "w") as f:
        json.dump({"day": str(d.day), "trigger": d.trigger, "reason": d.reason, **d.details}, f)
    return d.trigger
