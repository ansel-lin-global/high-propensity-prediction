"""Run the loop end to end on synthetic data.

For now this only generates data and prints a weekly summary; later issues add
training, drift, the retrain trigger and the promotion gate.
"""

from __future__ import annotations

import argparse

from hp.synthetic import Scenario, daily_summary, generate


def default_scenarios(n_days: int) -> list[Scenario]:
    third = n_days // 3
    return [
        Scenario("covariate_shift", start_day=third, features=("sessions",), magnitude=0.3),
        Scenario("tracking_outage", start_day=third + 5, end_day=third + 8, magnitude=1.0),
        Scenario("concept_shift", start_day=2 * third, magnitude=0.7),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--users", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    scenarios = default_scenarios(args.days)
    print("Scenarios:")
    for s in scenarios:
        end = "end" if s.end_day is None else f"day {s.end_day}"
        print(f"  {s.kind:<16} day {s.start_day} → {end}  magnitude={s.magnitude}")

    df = generate(n_days=args.days, n_users=args.users, scenarios=scenarios, seed=args.seed)
    weekly = daily_summary(df).resample("W").mean()
    print(f"\nGenerated {len(df):,} rows. Weekly means:")
    print(weekly[["positive_rate", "sessions", "add_to_cart"]].round(4).to_string())


if __name__ == "__main__":
    main()
