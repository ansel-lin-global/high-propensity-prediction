"""Read-only lookups over the loop's outputs. The MCP server only wraps these.

None of these can train, promote or change anything (ADR 004). They read what
the deterministic loop already decided and recorded.
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from hp.registry import Registry

MAX_LOOKBACK_DAYS = 30


class ToolInputError(ValueError):
    """Bad arguments. The message is written for the caller, human or LLM, to act on."""


def output_dir() -> Path:
    return Path(os.environ.get("HP_DEMO_OUT", "out/demo"))


def get_propensity_audience(
    as_of: str,
    lookback_days: int = 14,
    min_days_in_top_k: int = 3,
    limit: int = 100,
    out: Path | None = None,
) -> dict:
    """Users in the daily top-k on at least ``min_days_in_top_k`` of the window ending ``as_of``."""
    if not 1 <= lookback_days <= MAX_LOOKBACK_DAYS:
        raise ToolInputError(
            f"lookback_days must be between 1 and {MAX_LOOKBACK_DAYS}, got {lookback_days}. "
            f"Ask for {MAX_LOOKBACK_DAYS} days or fewer."
        )
    if not 1 <= min_days_in_top_k <= lookback_days:
        raise ToolInputError(
            f"min_days_in_top_k must be between 1 and lookback_days ({lookback_days}), "
            f"got {min_days_in_top_k}."
        )
    end = _parse_day(as_of)
    start = end - timedelta(days=lookback_days - 1)

    audience = pd.read_csv((out or output_dir()) / "audience.csv", parse_dates=["anchor_date"])
    window = audience[audience["anchor_date"].dt.date.between(start, end)]
    if window.empty:
        return {"status": "no_data", "window": [str(start), str(end)], "row_count": 0, "users": []}

    per_user = (
        window.groupby("user_id")
        .agg(days_in_top_k=("anchor_date", "nunique"), mean_score=("score", "mean"))
        .query("days_in_top_k >= @min_days_in_top_k")
        .sort_values(["days_in_top_k", "mean_score"], ascending=False)
        .reset_index()
    )
    latest = window.sort_values("anchor_date").iloc[-1]
    return {
        "status": "ok",
        "window": [str(start), str(end)],
        "days_with_data": int(window["anchor_date"].nunique()),
        "scored_by": latest["model"],
        "row_count": len(per_user),
        "users": per_user.head(limit).round({"mean_score": 4}).to_dict(orient="records"),
    }


def get_model_status(market: str = "DEMO", out: Path | None = None) -> dict:
    """The market's production model, how it got there, and today's retrain decision."""
    out = out or output_dir()
    registry = Registry(f"sqlite:///{out / 'mlflow.db'}")
    champion = registry.champion(market)
    if champion is None:
        return {"market": market, "status": "no_champion"}
    tags = registry.client.get_model_version(champion.name, champion.version).tags
    decisions = _decisions(out)
    last = decisions[-1] if decisions else None
    return {
        "market": market,
        "status": "ok",
        "champion": {
            "model": f"{champion.name}/v{champion.version}",
            "algorithm": champion.algorithm,
            "promoted_at": tags.get("promoted_at"),
            "promoted_by": tags.get("promoted_by"),
            "gate": tags.get("gate_reason"),
        },
        "awaiting_approval": _awaiting_approval(registry, market, champion),
        "latest_decision": None
        if last is None
        else {"day": last["day"], "trigger": last["trigger"], "reason": last["reason"]},
    }


def explain_retrain_decision(day: str | None = None, out: Path | None = None) -> dict:
    """Why the loop did or did not retrain on ``day`` (default: the latest decision)."""
    out = out or output_dir()
    decisions = _decisions(out)
    if not decisions:
        return {"status": "no_data"}
    if day is None:
        record = decisions[-1]
    else:
        wanted = str(_parse_day(day))
        found = [d for d in decisions if d["day"] == wanted]
        if not found:
            first, last = decisions[0]["day"], decisions[-1]["day"]
            raise ToolInputError(
                f"no decision on {wanted}; decisions exist from {first} to {last}."
            )
        record = found[0]

    on = date.fromisoformat(record["day"])
    numbers = {
        k: record.get(k)
        for k in ("recent", "baseline", "line", "breach_streak", "window_positives")
        if record.get(k) is not None
    }
    result = {
        "status": "ok",
        "day": record["day"],
        "trigger": record["trigger"],
        "reason": record["reason"],
        "numbers": numbers,
        "feature_drift": _drift_near(out, on),
        "note": "Feature drift is evidence only; it never triggers a retrain on its own.",
    }
    if record["trigger"]:
        result["follow_up"] = [
            p.stem
            for p in sorted((out / "gate_reports").glob("*.md"))
            if p.stem[:10] >= record["day"]
        ][:1]
    return result


def _parse_day(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ToolInputError(f"dates are YYYY-MM-DD, got {value!r}.") from None


def _decisions(out: Path) -> list[dict]:
    path = out / "decisions.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _drift_near(out: Path, on: date) -> dict | None:
    reports = sorted(p for p in (out / "drift").glob("*.csv") if p.stem <= str(on))
    if not reports:
        return None
    report = pd.read_csv(reports[-1])
    drifted = report[report["drifted"]].head(3)
    return {
        "report_date": reports[-1].stem,
        "drifted_features": drifted[["feature", "metric", "value", "noise_floor"]]
        .round(4)
        .to_dict(orient="records"),
    }


def _awaiting_approval(registry: Registry, market: str, champion) -> list[str]:
    waiting = []
    for name in registry._lines(market):
        for v in registry.client.search_model_versions(f"name = '{name}'"):
            passed = v.tags.get("gate_passed") == "true" and "promoted_at" not in v.tags
            if passed and (name, str(v.version)) != (champion.name, champion.version):
                waiting.append(f"{name}/v{v.version}")
    return waiting
