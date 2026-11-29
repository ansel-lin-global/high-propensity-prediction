"""Run the whole loop on synthetic data, one simulated day at a time.

Each day: apply due approvals, score today's users with the champion, measure
recall@k for the day whose labels just resolved, check data quality, write a
weekly feature-drift report, and ask the retrain trigger. A trigger trains a
candidate, runs the promotion gate, and waits for a (simulated) reviewer.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from hp import drift
from hp.metrics import daily_online_metrics
from hp.promotion_gate import GateReport, evaluate
from hp.registry import ModelRef, Registry
from hp.retrain_trigger import Decision, TriggerState, decide
from hp.synthetic import CATEGORICAL_FEATURES, NUMERIC_FEATURES, Scenario, generate
from hp.train import to_matrix, train_candidate

MARKET = "DEMO"
LABEL_LAG = 3  # a purchase label resolves 3 days after the anchor date
TRAIN_DAYS = 21
HOLDOUT_DAYS = 7  # the gate's evaluation window, never used for training
FIRST_DAY = TRAIN_DAYS + HOLDOUT_DAYS + LABEL_LAG
APPROVAL_DELAY = 2  # days a person takes to read the gate report
# A trigger fires about a week after a change, when the training window holds
# almost no post-change data. Training waits until most of it does (ADR 002).
POST_CHANGE_DAYS = 14
REVIEWER = "demo-reviewer"
K_SHARE = 0.05  # audience = top 5% of users
_MARKER = ".hp-demo"


def default_scenarios() -> list[Scenario]:
    return [
        Scenario("covariate_shift", start_day=45, features=("sessions",), magnitude=0.3),
        Scenario("tracking_outage", start_day=55, end_day=58, magnitude=1.0),
        Scenario("concept_shift", start_day=80, magnitude=0.6),
    ]


@dataclass
class Pending:
    ref: ModelRef
    train_df: pd.DataFrame
    ready_day: int


class Loop:
    def __init__(self, data: pd.DataFrame, out: Path, seed: int, verbose: bool = True):
        self.days = [day for _, day in data.groupby("anchor_date")]
        self.dates = [d["anchor_date"].iloc[0].date() for d in self.days]
        self.out, self.seed, self.verbose = out, seed, verbose
        self.registry = Registry(f"sqlite:///{out / 'mlflow.db'}")
        self.champion: ModelRef | None = None
        self.champion_model = None
        self.reference: pd.DataFrame | None = None  # the champion's training data
        self.pending: Pending | None = None
        self.training_due: int | None = None
        self.last_auto: object = None
        self.scored: dict[int, pd.DataFrame] = {}
        self.online: list[dict] = []
        self.decisions: list[Decision] = []
        self.audience: list[pd.DataFrame] = []
        self.events: list[dict] = []
        self._last_reason = ""

    # --- one day --------------------------------------------------------------

    def step(self, t: int) -> None:
        if self.pending and t >= self.pending.ready_day:
            self._promote(t, self.pending)
        if self.training_due is not None and t >= self.training_due:
            self.training_due = None
            ref, report, train_df = self._train_and_gate(t, "retrain after concept drift")
            if report.passed:
                self.pending = Pending(ref, train_df, t + APPROVAL_DELAY)
                self._log(t, "review", f"{ref.name} v{ref.version} awaits approval")
            else:
                self._log(t, "review", "candidate rejected by the gate; champion stays")
        if self.champion is None and self.pending is None:
            ref, report, train_df = self._train_and_gate(t, "initial training")
            if report.passed:
                self._promote(t, Pending(ref, train_df, t))
        if self.champion_model is None:
            return

        today = self.days[t]
        scored = today.assign(score=self.champion_model.predict_proba(to_matrix(today))[:, 1])
        self.scored[t] = scored
        k = max(1, int(len(scored) * K_SHARE))
        self.audience.append(
            scored.nlargest(k, "score")[["anchor_date", "user_id", "score"]].assign(
                model=f"{self.champion.name}/v{self.champion.version}"
            )
        )

        if t % 7 == 0:
            self._drift_report(t)

        resolved = t - LABEL_LAG
        if resolved not in self.scored:
            return
        row = daily_online_metrics(self.scored[resolved], "score", K_SHARE).reset_index().iloc[0]
        self.online.append(row.to_dict())
        daily = pd.DataFrame(self.online).set_index("anchor_date")

        state = TriggerState(
            last_auto_retrain=self.last_auto,
            candidate_pending=self.pending is not None or self.training_due is not None,
            data_quality_ok=self._labels_look_healthy(daily),
        )
        decision = decide(daily, state)
        self.decisions.append(decision)
        self._narrate_decision(t, decision)
        if decision.trigger:
            self.last_auto = decision.day
            self.training_due = t + POST_CHANGE_DAYS
            self._log(
                t,
                "schedule",
                f"training on {self.dates[min(self.training_due, len(self.dates) - 1)]} "
                f"(day {self.training_due}), once the window covers the change",
            )

    # --- pieces ---------------------------------------------------------------

    def _labelled(self, last: int, n: int) -> pd.DataFrame:
        return pd.concat(self.days[last - n + 1 : last + 1], ignore_index=True)

    def _train_and_gate(self, t: int, why: str) -> tuple[ModelRef, GateReport, pd.DataFrame]:
        last_label = t - LABEL_LAG
        holdout = self._labelled(last_label, HOLDOUT_DAYS)
        train_df = self._labelled(last_label - HOLDOUT_DAYS, TRAIN_DAYS)
        result = train_candidate(train_df, seed=self.seed)
        cv = " | ".join(f"{a} {r:.3f}" for a, r in sorted(result.summary.items()))
        self._log(t, "train", f"{why}: CV recall@k {cv} → {result.algorithm}")

        report = evaluate(result.model, self.champion_model, holdout, to_matrix)
        ref = self.registry.register_candidate(
            MARKET,
            result.algorithm,
            result.model,
            metrics={f"cv_recall_{a}": r for a, r in result.summary.items()},
            params={
                "trigger": why,
                "train_start": str(train_df["anchor_date"].min().date()),
                "train_end": str(train_df["anchor_date"].max().date()),
            },
        )
        self.registry.record_gate(ref, report)
        path = self.out / "gate_reports" / f"{self.dates[t]}-{ref.name}-v{ref.version}.md"
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            f"# {ref.name} v{ref.version}\n\nTrigger: {why}\n\n{report.to_markdown()}\n"
        )

        primary = report.rows[0]
        vs = "" if primary["delta"] is None else f" (recall@k {primary['delta']:+.3f} vs champion)"
        self._log(t, "gate", f"{'PASS' if report.passed else 'FAIL'}: {report.reason}{vs}")
        self.events.append(
            {"day": t, "event": "gate", "passed": report.passed, "ref": ref, "why": why}
        )
        return ref, report, train_df

    def _promote(self, t: int, pending: Pending) -> None:
        self.registry.promote(pending.ref, approved_by=REVIEWER)
        self.champion = self.registry.champion(MARKET)
        self.champion_model = self.registry.load(self.champion)
        self.reference = pending.train_df
        self.pending = None
        self._log(t, "promote", f"production → {self.champion.name} v{self.champion.version}")
        self.events.append({"day": t, "event": "promote", "ref": self.champion})

    def _drift_report(self, t: int) -> None:
        result = drift.feature_drift(
            self.reference, self.days[t], NUMERIC_FEATURES, CATEGORICAL_FEATURES, seed=self.seed
        )
        path = self.out / "drift" / f"{self.dates[t]}.csv"
        path.parent.mkdir(exist_ok=True)
        result.to_csv(path, index=False)
        drifted = result[result["drifted"]]
        if len(drifted):
            top = ", ".join(
                f"{r.feature} {r.metric} {r.value:.3f} (floor {r.noise_floor:.3f})"
                for r in drifted.head(3).itertuples()
            )
            self._log(t, "drift", f"{top}: evidence only")

    @staticmethod
    def _labels_look_healthy(daily: pd.DataFrame) -> bool:
        """Data-quality gate: today's buyer count is not far below its recent median."""
        history = daily["positive_count"].iloc[-29:-1]
        if len(history) < 7:
            return True
        return bool(daily["positive_count"].iloc[-1] >= 0.5 * history.median())

    def _narrate_decision(self, t: int, d: Decision) -> None:
        key = d.reason.split(":")[0]
        if d.trigger:
            self._log(
                t,
                "trigger",
                f"recall@k {d.details['recent']:.3f} < line {d.details['line']:.3f} "
                f"for {d.details['breach_streak']} days",
            )
        elif key != self._last_reason:
            self._log(t, "no retrain", d.reason)
        self._last_reason = "trigger" if d.trigger else key

    def _log(self, t: int, kind: str, message: str) -> None:
        if self.verbose:
            print(f"{self.dates[t]}  day {t:>3}  {kind:<10} {message}")

    # --- outputs --------------------------------------------------------------

    def write_outputs(self) -> None:
        pd.DataFrame(self.online).to_csv(self.out / "online_metrics.csv", index=False)
        if self.audience:
            pd.concat(self.audience).to_csv(self.out / "audience.csv", index=False)
        with (self.out / "decisions.jsonl").open("w") as f:
            for d in self.decisions:
                record = {"day": str(d.day), "trigger": d.trigger, "reason": d.reason, **d.details}
                f.write(json.dumps(record) + "\n")


def run(
    days: int = 150,
    users: int = 5000,
    seed: int = 0,
    out: Path = Path("out/demo"),
    verbose: bool = True,
) -> Loop:
    _prepare(out)
    scenarios = default_scenarios()
    if verbose:
        print(f"{days} days × {users:,} users, market {MARKET}. Scenarios:")
        for s in scenarios:
            end = "end" if s.end_day is None else f"day {s.end_day}"
            print(f"  {s.kind:<16} day {s.start_day} → {end}, magnitude {s.magnitude}")
        print()
    data = generate(n_days=days, n_users=users, scenarios=scenarios, seed=seed)
    loop = Loop(data, out, seed, verbose)
    for t in range(FIRST_DAY, days):
        loop.step(t)
    loop.write_outputs()
    if verbose:
        _summary(loop)
    return loop


def _prepare(out: Path) -> None:
    """Start from an empty output directory, but never delete one this demo did not create."""
    if out.exists():
        if not (out / _MARKER).exists():
            raise SystemExit(f"{out} exists and was not created by the demo; choose another --out")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / _MARKER).touch()


def _summary(loop: Loop) -> None:
    reasons = pd.Series([d.reason.split(":")[0] for d in loop.decisions]).value_counts()
    print("\nDaily decisions:")
    for reason, n in reasons.items():
        print(f"  {n:>4}  {reason}")
    recall = pd.DataFrame(loop.online).set_index("anchor_date")["recall_at_k"]
    weekly = recall.groupby(np.arange(len(recall)) // 14).mean()
    print("\nOnline recall@k, two-week means: " + " ".join(f"{v:.2f}" for v in weekly))
    print(f"\nProduction now: {loop.champion.name} v{loop.champion.version}")
    print(
        f"Outputs in {loop.out}/ (MLflow UI: uv run mlflow ui --backend-store-uri sqlite:///{loop.out}/mlflow.db)"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=150)
    parser.add_argument("--users", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("out/demo"))
    args = parser.parse_args(argv)
    if args.days <= FIRST_DAY:
        parser.error(f"--days must be more than {FIRST_DAY} (needed before the first training)")
    run(args.days, args.users, args.seed, args.out)


if __name__ == "__main__":
    main()
