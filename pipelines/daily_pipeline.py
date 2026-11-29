"""Daily: score the audience, report drift, record the retrain decision.

A ``True`` decision is picked up by the scheduler, which starts
``training_pipeline`` once the training window covers the change (ADR 002).
"""

from kfp import dsl

from pipelines.components import feature_drift_report, retrain_decision, score_audience


@dsl.pipeline(name="hp-daily", description="Score, monitor and decide on retraining")
def daily_pipeline(
    market: str,
    tracking_uri: str,
    users_uri: str,
    reference_rows_uri: str,
    online_metrics_uri: str,
    last_auto_retrain: str = "",
    retrain_in_progress: bool = False,
    data_quality_ok: bool = True,
    k_share: float = 0.05,
):
    users = dsl.importer(artifact_uri=users_uri, artifact_class=dsl.Dataset)
    reference = dsl.importer(artifact_uri=reference_rows_uri, artifact_class=dsl.Dataset)
    online = dsl.importer(artifact_uri=online_metrics_uri, artifact_class=dsl.Dataset)

    score_audience(market=market, tracking_uri=tracking_uri, k_share=k_share, users=users.output)
    feature_drift_report(reference_rows=reference.output, current_rows=users.output)
    retrain_decision(
        online_metrics=online.output,
        last_auto_retrain=last_auto_retrain,
        retrain_in_progress=retrain_in_progress,
        data_quality_ok=data_quality_ok,
    )
