"""Cross-validation: folds that mimic the test situation, the test-weighted score and cross-fitting."""
import numpy as np

from . import config as cfg
from .data import row_pearson


def make_folds(ds, n_folds=cfg.N_FOLDS, seed=cfg.SEED):
    """Fold of every scored-line training entry, -1 elsewhere.

    The entries of one knocked-down gene go to different folds: a held-out entry keeps all the other lines of
    its gene as support, which is exactly the situation of a test entry.
    """
    rng = np.random.default_rng(seed)
    folds = np.full(ds.train.shape, -1, int)
    for k in range(ds.n_kd):
        lines = np.where(ds.train[: cfg.N_SCORED, k])[0]
        if len(lines):
            folds[lines, k] = rng.permutation(n_folds)[: len(lines)]
    return folds


class Scorer:
    """Scores out-of-fold predictions with the evaluation metric.

    Test entries have, on average, more support lines than a held-out training entry. The headline score
    therefore reweights every stratum (target line, number of scored support lines, extra lines present)
    to its frequency among the test entries.
    """

    def __init__(self, ds):
        self.ds = ds
        ns = cfg.N_SCORED
        n_scored_support = ds.train[:ns].sum(0)
        has_extra = (ds.train[ns:].sum(0) > 0).astype(int)
        line = np.arange(ns)[:, None]
        stratum_cv = line * 100 + (n_scored_support[None] - 1) * 10 + has_extra[None]
        stratum_test = line * 100 + n_scored_support[None] * 10 + has_extra[None]
        cv_values, cv_counts = np.unique(stratum_cv[ds.train[:ns]], return_counts=True)
        test_values, test_counts = np.unique(stratum_test[ds.test[:ns]], return_counts=True)
        test_share = dict(zip(test_values, test_counts / test_counts.sum()))
        ratio = {s: test_share.get(s, 0.0) / (c / cv_counts.sum()) for s, c in zip(cv_values, cv_counts)}
        weights = np.where(ds.train[:ns], np.vectorize(lambda s: ratio.get(s, 0.0))(stratum_cv), 0.0)
        self.weights = weights / weights.sum()
        self.truth = ds.response[:ns][:, :, ds.scored]

    def per_entry(self, pred):
        """pred (4, K, 500) -> (4, K) Pearson, NaN where the entry is not a training entry."""
        ns = cfg.N_SCORED
        r = np.full(self.ds.train[:ns].shape, np.nan)
        for line in range(ns):
            kds = np.where(self.ds.train[line])[0]
            r[line, kds] = row_pearson(pred[line, kds].astype(np.float64), self.truth[line, kds].astype(np.float64))
        return r

    def score(self, pred, mask=None):
        """Test-weighted mean Pearson and its per-line values, optionally restricted to `mask` (L, K)."""
        ns = cfg.N_SCORED
        r = np.nan_to_num(self.per_entry(pred))
        w = self.weights if mask is None else self.weights * mask[:ns]
        return float((r * w).sum() / w.sum()), [float((r[l] * w[l]).sum() / w[l].sum()) for l in range(ns)]

    def report(self, name, pred, mask=None):
        total, per_line = self.score(pred, mask)
        lines = " ".join(f"{cfg.SCORED_LINES[l]}={per_line[l]:.4f}" for l in range(cfg.N_SCORED))
        print(f"{name:<28s} {total:.5f} | {lines}", flush=True)
        return total


def cross_fit(fit_predict, ds, folds):
    """Run a model through the folds, then on all the training data.

    fit_predict(visible, target) must return {name: (4, K, 500)} predictions for the `target` entries, using
    only the responses of the `visible` entries. Returns the out-of-fold predictions of the training entries
    and the predictions of the test entries, both as {name: (4, K, 500)}.
    """
    oof = {}
    for fold in range(folds.max() + 1):
        for name, pred in fit_predict(ds.train & (folds != fold), folds == fold).items():
            oof[name] = oof.get(name, 0) + pred
    return oof, fit_predict(ds.train, ds.test)
