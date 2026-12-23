"""Sanity checks: the metric, the folds, the absence of leakage and the prediction file format.

    python -m pytest knockdown/test_checks.py
"""
import numpy as np
import pandas as pd
import pytest

from . import config as cfg, gaussian, kernel, net
from .data import Dataset, row_pearson, write_predictions
from .pairs import PairFeatures
from .validation import Scorer, make_folds


@pytest.fixture(scope="module")
def ds():
    return Dataset()


@pytest.fixture(scope="module")
def folds(ds):
    return make_folds(ds)


def test_metric_is_the_row_wise_pearson_skipping_missing_truth():
    rng = np.random.default_rng(0)
    pred, truth = rng.normal(size=(5, 40)), rng.normal(size=(5, 40))
    truth[2, 7] = np.nan
    expected = [np.corrcoef(p[np.isfinite(t)], t[np.isfinite(t)])[0, 1] for p, t in zip(pred, truth)]
    assert np.allclose(row_pearson(pred, truth), expected)
    assert row_pearson(np.ones((1, 40)), truth[:1])[0] == 0.0  # a constant row scores zero


def test_folds_cover_training_entries_and_split_each_gene(ds, folds):
    scored = ds.train[: cfg.N_SCORED]
    assert (folds[: cfg.N_SCORED][scored] >= 0).all() and (folds[~ds.train] == -1).all()
    for k in range(ds.n_kd):
        used = folds[: cfg.N_SCORED, k][scored[:, k]]
        assert len(set(used)) == len(used), "two entries of one gene share a fold"


def test_score_weights_follow_the_test_distribution(ds):
    weights = Scorer(ds).weights
    assert np.isclose(weights.sum(), 1.0) and (weights[~ds.train[: cfg.N_SCORED]] == 0).all()
    share = ds.test[: cfg.N_SCORED].sum(1) / ds.test.sum()
    assert np.allclose(weights.sum(1), share, atol=0.01)


class Scrambled:
    """A view of the dataset whose hidden responses are replaced by noise."""

    def __init__(self, ds, visible):
        self.__dict__.update(ds.__dict__)
        noise = np.random.default_rng(1).normal(size=ds.response.shape).astype(np.float32)
        self.response = np.where(visible[:, :, None], ds.response, noise)
        self.n_cells = np.where(visible, ds.n_cells, 12345.0).astype(np.float32)

    n_kd = Dataset.n_kd
    masked_response = Dataset.masked_response
    has_support = Dataset.has_support


def test_no_model_reads_a_hidden_response(ds, folds):
    """Predictions for held-out entries must be identical whatever the held-out responses contain."""
    visible, target = ds.train & (folds != 0), folds == 0
    scrambled = Scrambled(ds, visible)
    tiny_net = dict(cfg.NET, n_seeds=1, epochs=1)
    models = {
        "kernel": lambda d: kernel.fit_predict(d, visible, target, cfg.KERNEL_MODELS),
        "gaussian": lambda d: gaussian.fit_predict(d, visible, target, **cfg.GAUSSIAN),
        "pcnet": lambda d: net.fit_predict(d, visible, target, tiny_net),
    }
    for name, fit_predict in models.items():
        clean, noisy = fit_predict(ds), fit_predict(scrambled)
        for model in clean:
            assert np.array_equal(clean[model], noisy[model]), f"{name}/{model} depends on hidden responses"
    line, kds = 1, np.where(target[1])[0][:20]
    stage1 = {"stack": np.zeros((len(kds), len(ds.scored)), np.float32)}
    clean, noisy = (PairFeatures(d, visible).build(line, kds, stage1) for d in (ds, scrambled))
    assert np.array_equal(clean, noisy, equal_nan=True), "pair features depend on hidden responses"


def test_prediction_file_format(ds, tmp_path):
    pred = np.random.default_rng(0).normal(size=(cfg.N_SCORED, ds.n_kd, len(ds.scored))).astype(np.float32)
    path = tmp_path / "predictions.csv"
    write_predictions(ds, pred, path)
    written, sample = pd.read_csv(path), pd.read_csv(ds.template_path, usecols=["id"])
    assert list(written.columns) == list(pd.read_csv(ds.template_path, nrows=0).columns)
    assert (written.id == sample.id).all() and np.isfinite(written.iloc[:, 1:].to_numpy()).all()
    pred[ds.test_line[0], ds.test_kd[0]] = 1.0
    with pytest.raises(AssertionError):
        write_predictions(ds, pred, path)
