"""Stage-1 stack: a non-negative linear blend of the stage-1 models, one set of weights per target line.

The weights are fitted by non-negative least squares on out-of-fold predictions, with predictions and truth
both standardised row by row (the metric is a row-wise correlation).
"""
import numpy as np
from scipy.optimize import nnls

from . import config as cfg
from .data import row_standardise


class LinearStack:
    def fit(self, preds, truth):
        """preds: list of (n, G) out-of-fold predictions, truth (n, G); both row-standardised."""
        self.mean = truth.mean(0)
        X = np.stack([(p - self.mean).ravel() for p in preds], axis=1)
        self.weights = nnls(X, (truth - self.mean).ravel())[0]
        return self

    def predict(self, preds):
        return sum(w * (p - self.mean) for w, p in zip(self.weights, preds)) + self.mean


def cross_fit(ds, folds, oof, test):
    """Stack the models in `oof` / `test` ({name: (4, K, 500)}).

    The out-of-fold stack of a fold is fitted on the other folds only; the test stack on all training entries.
    Returns the stacked predictions and the final weights per line.
    """
    names = list(oof)
    oof_z = [row_standardise(oof[k].astype(np.float64)) for k in names]
    test_z = [row_standardise(test[k].astype(np.float64)) for k in names]
    stacked_oof = np.zeros(oof_z[0].shape, np.float32)
    stacked_test = np.zeros_like(stacked_oof)
    weights = {}
    for line in range(cfg.N_SCORED):
        truth = row_standardise(np.nan_to_num(ds.response[line][:, ds.scored]).astype(np.float64))
        for fold in range(folds.max() + 1):
            fit_rows = np.where(ds.train[line] & (folds[line] != fold))[0]
            held_out = np.where(folds[line] == fold)[0]
            model = LinearStack().fit([p[line, fit_rows] for p in oof_z], truth[fit_rows])
            stacked_oof[line, held_out] = model.predict([p[line, held_out] for p in oof_z])
        fit_rows, test_rows = np.where(ds.train[line])[0], np.where(ds.test[line])[0]
        model = LinearStack().fit([p[line, fit_rows] for p in oof_z], truth[fit_rows])
        stacked_test[line, test_rows] = model.predict([p[line, test_rows] for p in test_z])
        weights[cfg.SCORED_LINES[line]] = dict(zip(names, model.weights.round(3)))
    return stacked_oof, stacked_test, weights
