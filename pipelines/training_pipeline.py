"""Training: produce a candidate and its gate report. Never promotes."""

from kfp import dsl

from pipelines.components import train_and_gate


@dsl.pipeline(name="hp-training", description="Train a candidate and run the promotion gate")
def training_pipeline(
    market: str,
    tracking_uri: str,
    training_rows_uri: str,
    holdout_rows_uri: str,
    trigger: str = "scheduled",
):
    training = dsl.importer(artifact_uri=training_rows_uri, artifact_class=dsl.Dataset)
    holdout = dsl.importer(artifact_uri=holdout_rows_uri, artifact_class=dsl.Dataset)
    train_and_gate(
        market=market,
        tracking_uri=tracking_uri,
        trigger=trigger,
        training_rows=training.output,
        holdout_rows=holdout.output,
    )
