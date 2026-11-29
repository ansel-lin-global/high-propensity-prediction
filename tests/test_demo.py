import json

import pandas as pd
import pytest

from hp.demo import _MARKER, FIRST_DAY, run


@pytest.fixture(scope="module")
def loop(tmp_path_factory):
    return run(days=130, users=4000, out=tmp_path_factory.mktemp("demo") / "out", verbose=False)


def test_the_loop_recovers_from_concept_drift(loop):
    promotions = [e for e in loop.events if e["event"] == "promote"]
    retrains = [e for e in loop.events if e["event"] == "gate" and e["why"] != "initial training"]
    # The initial model, then at least one retrain. A second trigger after the
    # cooldown is fine: the baseline still holds pre-shift days.
    assert len(promotions) >= 2
    assert retrains and retrains[0]["passed"]
    assert loop.champion == promotions[-1]["ref"]


def test_training_waits_for_post_change_data(loop):
    trigger_day = next(i for i, d in enumerate(loop.decisions) if d.trigger)
    retrain = next(
        e for e in loop.events if e["event"] == "gate" and e["why"] != "initial training"
    )
    first_decision_day = FIRST_DAY + 3
    assert retrain["day"] - (first_decision_day + trigger_day) == 14


def test_tracking_outage_is_blocked_by_the_quality_gate(loop):
    assert any(d.reason.startswith("blocked: data quality") for d in loop.decisions)


def test_outputs_are_written(loop):
    out = loop.out
    decisions = (out / "decisions.jsonl").read_text().splitlines()
    assert len(decisions) == len(loop.decisions)
    assert {"day", "trigger", "reason"} <= set(json.loads(decisions[-1]))
    audience = pd.read_csv(out / "audience.csv")
    assert audience["model"].str.startswith("hp-demo-").all()
    assert len(list((out / "gate_reports").glob("*.md"))) >= 2
    assert list((out / "drift").glob("*.csv"))


def test_refuses_to_wipe_a_directory_it_did_not_create(tmp_path):
    (tmp_path / "notes.txt").write_text("keep me")
    with pytest.raises(SystemExit):
        run(days=40, users=100, out=tmp_path, verbose=False)
    assert (tmp_path / "notes.txt").exists()
    assert not (tmp_path / _MARKER).exists()
