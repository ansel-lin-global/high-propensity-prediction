"""Backtest the retrain trigger's k on synthetic data.

For each k: false triggers on data with no drift, and how often and how fast a
concept shift is caught. Run: uv run python scripts/backtest_trigger.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from hp.metrics import daily_online_metrics
from hp.retrain_trigger import TriggerConfig, simulate
from hp.synthetic import Scenario, generate, true_signal

SHIFT_DAY = 90


def online(scenarios: list[Scenario], n_days: int, seed: int) -> pd.DataFrame:
    df = generate(n_days=n_days, n_users=5000, scenarios=scenarios, seed=seed)
    df["score"] = true_signal(df)
    return daily_online_metrics(df, "score")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--k", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5, 3.0])
    parser.add_argument("--magnitudes", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    args = parser.parse_args()

    quiet = [online([], args.days, s) for s in range(args.seeds)]
    shifted = {
        m: [
            online([Scenario("concept_shift", SHIFT_DAY, magnitude=m)], args.days, 1000 + s)
            for s in range(args.seeds)
        ]
        for m in args.magnitudes
    }
    horizon = args.days - SHIFT_DAY

    rows = []
    for k in args.k:
        config = TriggerConfig(k=k)
        false = sum(sum(d.trigger for d in simulate(q, config)) for q in quiet)
        row = {"k": k, "false triggers / 100 days": 100 * false / (args.seeds * args.days)}
        for m, runs in shifted.items():
            delays = []
            for run in runs:
                hits = [
                    i for i, d in enumerate(simulate(run, config)) if d.trigger and i >= SHIFT_DAY
                ]
                if hits:
                    delays.append(hits[0] - SHIFT_DAY)
            row[f"caught m={m}"] = f"{len(delays)}/{len(runs)}"
            row[f"median delay m={m}"] = np.median(delays) if delays else np.nan
        rows.append(row)

    print(
        f"{args.seeds} seeds x {args.days} days, concept shift on day {SHIFT_DAY} "
        f"({horizon} days to catch it)\n"
    )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
