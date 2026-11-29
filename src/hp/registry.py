"""Model registry on MLflow: one version line per (market, algorithm), one pointer per market.

- Line: registered model ``hp-<market>-<algorithm>``. Each candidate is a version.
- Production pointer: the ``champion`` alias. Exactly one line per market holds
  it; ``promote`` moves it and clears it everywhere else in that market.
  Switching a market from LightGBM to CatBoost is moving the pointer, not
  rebuilding anything.
- A version can only be promoted after its gate report says it passed, and only
  by a named person.

See docs/adr/003-registry-and-promotion-gate.md.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

from hp.promotion_gate import GateReport  # noqa: E402

CHAMPION = "champion"
DEFAULT_URI = "sqlite:///mlflow.db"


@dataclass(frozen=True)
class ModelRef:
    market: str
    algorithm: str
    version: str

    @property
    def name(self) -> str:
        return line_name(self.market, self.algorithm)

    @property
    def uri(self) -> str:
        return f"models:/{self.name}/{self.version}"


def line_name(market: str, algorithm: str) -> str:
    return f"hp-{market.lower()}-{algorithm.lower()}"


class PromotionError(RuntimeError):
    pass


class Registry:
    def __init__(self, tracking_uri: str = DEFAULT_URI, artifact_root: str | None = None):
        self.uri = tracking_uri
        if artifact_root is None and tracking_uri.startswith("sqlite:///"):
            db = Path(tracking_uri.removeprefix("sqlite:///"))
            artifact_root = str(db.resolve().parent / "mlartifacts")
        self.artifact_root = artifact_root
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri, tracking_uri)

    # --- candidates -----------------------------------------------------------

    def register_candidate(
        self, market: str, algorithm: str, model, metrics: dict, params: dict | None = None
    ) -> ModelRef:
        self._experiment(f"hp-{market.lower()}")
        with mlflow.start_run(run_name=f"{algorithm}-candidate"):
            mlflow.log_params(params or {})
            mlflow.log_metrics(metrics)
            info = mlflow.sklearn.log_model(
                model,
                name="model",
                registered_model_name=line_name(market, algorithm),
                pip_requirements=["scikit-learn", "lightgbm", "xgboost", "catboost"],
                # skops (MLflow's default) rejects xgboost/catboost types. These
                # artifacts are written and read only by this project (ADR 003).
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )
        ref = ModelRef(market.upper(), algorithm.lower(), str(info.registered_model_version))
        self._tag(ref, market=ref.market, algorithm=ref.algorithm)
        return ref

    def record_gate(self, ref: ModelRef, report: GateReport) -> None:
        self._tag(
            ref,
            gate_passed=str(report.passed).lower(),
            gate_reason=report.reason,
            gate_report=json.dumps(report.to_dict()),
        )

    def load(self, ref: ModelRef):
        return mlflow.sklearn.load_model(ref.uri)

    # --- pointer --------------------------------------------------------------

    def champion(self, market: str) -> ModelRef | None:
        holders = [
            ModelRef(market.upper(), name.split("-", 2)[2], str(v.version))
            for name in self._lines(market)
            for v in [self._alias(name)]
            if v is not None
        ]
        if len(holders) > 1:
            raise PromotionError(f"{market}: {len(holders)} lines hold the champion alias")
        return holders[0] if holders else None

    def promote(self, ref: ModelRef, approved_by: str) -> None:
        if not approved_by:
            raise PromotionError("promotion needs a named approver")
        tags = self.client.get_model_version(ref.name, ref.version).tags
        if tags.get("gate_passed") != "true":
            raise PromotionError(
                f"{ref.name} v{ref.version} has not passed the gate: "
                f"{tags.get('gate_reason', 'no gate report')}"
            )
        self._move_pointer(ref)
        self._tag(ref, promoted_at=_now(), promoted_by=approved_by)

    def rollback(self, market: str, by: str) -> ModelRef:
        """Move the pointer back to the most recently promoted version before the current one."""
        current = self.champion(market)
        if current is None:
            raise PromotionError(f"{market}: nothing in production to roll back")
        previous = [
            (v.tags["promoted_at"], ModelRef(market.upper(), name.split("-", 2)[2], str(v.version)))
            for name in self._lines(market)
            for v in self.client.search_model_versions(f"name = '{name}'")
            if "promoted_at" in v.tags
            and "rolled_back_at" not in v.tags
            and not (name == current.name and str(v.version) == current.version)
        ]
        if not previous:
            raise PromotionError(f"{market}: no earlier promoted version to roll back to")
        target = max(previous, key=lambda p: p[0])[1]
        self._tag(current, rolled_back_at=_now(), rolled_back_by=by)
        self._move_pointer(target)
        return target

    # --- internals ------------------------------------------------------------

    def _experiment(self, name: str) -> None:
        if self.client.get_experiment_by_name(name) is None:
            location = None if self.artifact_root is None else f"{self.artifact_root}/{name}"
            self.client.create_experiment(name, artifact_location=location)
        mlflow.set_experiment(name)

    def _move_pointer(self, ref: ModelRef) -> None:
        for name in self._lines(ref.market):
            if name != ref.name and self._alias(name) is not None:
                self.client.delete_registered_model_alias(name, CHAMPION)
        self.client.set_registered_model_alias(ref.name, CHAMPION, ref.version)

    def _lines(self, market: str) -> list[str]:
        prefix = f"hp-{market.lower()}-"
        found = self.client.search_registered_models(filter_string=f"name LIKE '{prefix}%'")
        return sorted(m.name for m in found)

    def _alias(self, name: str):
        try:
            return self.client.get_model_version_by_alias(name, CHAMPION)
        except mlflow.exceptions.MlflowException:
            return None

    def _tag(self, ref: ModelRef, **tags: str) -> None:
        for key, value in tags.items():
            self.client.set_model_version_tag(ref.name, ref.version, key, value)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect and move production pointers.")
    parser.add_argument("--uri", default=DEFAULT_URI)
    sub = parser.add_subparsers(dest="command", required=True)
    status = sub.add_parser("status", help="show the champion of a market")
    status.add_argument("market")
    promote = sub.add_parser("promote", help="approve a candidate that passed the gate")
    promote.add_argument("market")
    promote.add_argument("algorithm")
    promote.add_argument("version")
    promote.add_argument("--by", required=True)
    rollback = sub.add_parser("rollback", help="restore the previous champion")
    rollback.add_argument("market")
    rollback.add_argument("--by", required=True)
    args = parser.parse_args(argv)

    registry = Registry(args.uri)
    if args.command == "status":
        ref = registry.champion(args.market)
        print(f"{args.market.upper()}: " + (f"{ref.name} v{ref.version}" if ref else "no champion"))
    elif args.command == "promote":
        ref = ModelRef(args.market.upper(), args.algorithm.lower(), args.version)
        registry.promote(ref, args.by)
        print(f"{ref.market}: production → {ref.name} v{ref.version} (approved by {args.by})")
    else:
        ref = registry.rollback(args.market, args.by)
        print(f"{ref.market}: rolled back to {ref.name} v{ref.version}")


if __name__ == "__main__":
    main()
