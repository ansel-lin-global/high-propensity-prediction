import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from hp.promotion_gate import compare
from hp.registry import ModelRef, PromotionError, Registry, main

METRICS = {"recall_at_k": 0.3, "precision_at_k": 0.06, "pr_auc": 0.08}


@pytest.fixture
def registry(tmp_path):
    return Registry(f"sqlite:///{tmp_path / 'mlflow.db'}")


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    return LogisticRegression().fit(rng.random((40, 2)), np.r_[np.zeros(20), np.ones(20)])


def candidate(registry, model, algorithm="lightgbm", market="TW", passed=True) -> ModelRef:
    ref = registry.register_candidate(market, algorithm, model, METRICS)
    challenger = METRICS if passed else {**METRICS, "recall_at_k": 0.1}
    registry.record_gate(ref, compare(challenger, METRICS))
    return ref


def test_promote_requires_a_passed_gate(registry, model):
    failed = candidate(registry, model, passed=False)
    with pytest.raises(PromotionError, match="not passed the gate"):
        registry.promote(failed, approved_by="analyst")
    assert registry.champion("TW") is None


def test_promote_requires_an_approver(registry, model):
    with pytest.raises(PromotionError, match="approver"):
        registry.promote(candidate(registry, model), approved_by="")


def test_exactly_one_champion_per_market_across_algorithms(registry, model):
    lgbm = candidate(registry, model, "lightgbm")
    registry.promote(lgbm, "analyst")
    cat = candidate(registry, model, "catboost")
    registry.promote(cat, "analyst")
    assert registry.champion("TW") == cat
    assert registry._alias(lgbm.name) is None


def test_markets_are_independent(registry, model):
    tw = candidate(registry, model, market="TW")
    jp = candidate(registry, model, market="JP")
    registry.promote(tw, "analyst")
    registry.promote(jp, "analyst")
    assert registry.champion("TW") == tw
    assert registry.champion("JP") == jp


def test_champion_traces_back_to_its_gate_and_approver(registry, model):
    ref = candidate(registry, model)
    registry.promote(ref, "analyst")
    tags = registry.client.get_model_version(ref.name, ref.version).tags
    assert tags["gate_passed"] == "true"
    assert tags["promoted_by"] == "analyst"
    assert "recall_at_k" in tags["gate_report"]


def test_rollback_restores_the_previous_champion(registry, model):
    first = candidate(registry, model, "lightgbm")
    registry.promote(first, "analyst")
    second = candidate(registry, model, "catboost")
    registry.promote(second, "analyst")
    assert registry.rollback("TW", by="oncall") == first
    assert registry.champion("TW") == first
    with pytest.raises(PromotionError, match="no earlier"):
        registry.rollback("TW", by="oncall")  # second was rolled back; nothing before first


def test_loaded_champion_predicts(registry, model):
    ref = candidate(registry, model)
    registry.promote(ref, "analyst")
    loaded = registry.load(registry.champion("TW"))
    assert loaded.predict_proba(np.zeros((1, 2))).shape == (1, 2)


def test_cli_promote_and_status(registry, model, capsys):
    ref = candidate(registry, model)
    main(["--uri", registry.uri, "promote", "TW", "lightgbm", ref.version, "--by", "analyst"])
    main(["--uri", registry.uri, "status", "TW"])
    out = capsys.readouterr().out
    assert "approved by analyst" in out
    assert "TW: hp-tw-lightgbm v1" in out
