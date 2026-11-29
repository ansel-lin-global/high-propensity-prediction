import numpy as np
import pandas as pd
import pytest

from hp.metrics import daily_online_metrics
from hp.synthetic import Scenario, generate
from hp.train import (
    ALGORITHMS,
    make_model,
    sliding_windows,
    to_matrix,
    train_candidate,
    undersample,
)


def test_matrix_has_fixed_columns_even_if_a_category_is_missing():
    df = generate(n_days=1, n_users=50)
    full = to_matrix(df)
    only_mobile = to_matrix(df.assign(device_category="mobile"))
    assert full.shape == only_mobile.shape == (50, 5 + 3 + 4)


def test_sliding_windows_never_validate_on_the_past():
    dates = pd.Series(pd.date_range("2026-01-01", periods=28).repeat(3))
    folds = sliding_windows(dates)
    assert len(folds) == 3
    for train, valid in folds:
        assert dates[train].max() < dates[valid].min()
        assert dates[valid].nunique() == 7
    assert dates[folds[-1][1]].max() == dates.max()


def test_undersample_keeps_every_buyer():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(10), np.zeros(1000)].astype(int)
    x = np.arange(len(y))[:, None]
    xs, ys = undersample(x, y, 5, rng)
    assert ys.sum() == 10
    assert len(ys) == 60


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_each_algorithm_fits(algorithm):
    df = generate(n_days=3, n_users=2000)
    model = make_model(algorithm).fit(to_matrix(df), df["label"])
    assert model.predict_proba(to_matrix(df)).shape == (len(df), 2)


def test_candidate_learns_the_purchase_rule():
    df = generate(n_days=28, n_users=3000, seed=1)
    result = train_candidate(df)
    assert result.algorithm in ALGORITHMS
    assert set(result.summary) == set(ALGORITHMS)
    assert min(result.summary.values()) > 0.15  # random would be 0.05


def test_retraining_recovers_from_a_concept_shift():
    """The reason a concept-drift trigger exists: a model trained after the shift ranks better."""
    df = generate(
        n_days=56, n_users=4000, seed=2, scenarios=[Scenario("concept_shift", 28, magnitude=0.7)]
    )
    day = (df["anchor_date"] - df["anchor_date"].min()).dt.days
    before, after, holdout = df[day < 21], df[(day >= 28) & (day < 49)], df[day >= 49]

    def holdout_recall(model):
        scored = holdout.assign(score=model.predict_proba(to_matrix(holdout))[:, 1])
        return daily_online_metrics(scored, "score")["recall_at_k"].mean()

    old = train_candidate(before, algorithms=("lightgbm",)).model
    new = train_candidate(after, algorithms=("lightgbm",)).model
    assert holdout_recall(new) > holdout_recall(old) + 0.03
