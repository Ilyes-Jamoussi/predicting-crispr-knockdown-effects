"""Final blend: a convex combination of the stage-2 models, one weight per target line."""
import numpy as np

from . import config as cfg
from .data import row_pearson, row_standardise

GRID = np.linspace(0.0, 1.0, 21)


def best_weight(a, b, truth, entry_weights):
    """Weight of `a` in w * a + (1 - w) * b maximising the weighted mean row correlation with the truth."""
    scores = [(row_pearson(w * a + (1 - w) * b, truth) * entry_weights).sum() for w in GRID]
    return float(GRID[int(np.argmax(scores))])


def cross_fit(ds, folds, scorer, oof, test):
    """Blend two models given as {name: (4, K, 500)}; the out-of-fold weight of a fold comes from the other folds.

    Returns the blended out-of-fold and test predictions, and the final weight of the first model per line.
    """
    (name_a, oof_a), (name_b, oof_b) = [(k, row_standardise(v.astype(np.float64))) for k, v in oof.items()]
    test_a, test_b = (row_standardise(test[k].astype(np.float64)) for k in (name_a, name_b))
    blended_oof, blended_test, weights = np.zeros(oof_a.shape, np.float32), np.zeros(oof_a.shape, np.float32), {}
    for line in range(cfg.N_SCORED):
        rows = np.where(ds.train[line])[0]
        truth = ds.response[line, rows][:, ds.scored].astype(np.float64)
        a, b, w_entry, fold = oof_a[line, rows], oof_b[line, rows], scorer.weights[line, rows], folds[line, rows]
        for f in range(folds.max() + 1):
            fit, held = fold != f, fold == f
            w = best_weight(a[fit], b[fit], truth[fit], w_entry[fit])
            blended_oof[line, rows[held]] = w * a[held] + (1 - w) * b[held]
        w = best_weight(a, b, truth, w_entry)
        test_rows = np.where(ds.test[line])[0]
        blended_test[line, test_rows] = w * test_a[line, test_rows] + (1 - w) * test_b[line, test_rows]
        weights[cfg.SCORED_LINES[line]] = {name_a: round(w, 2), name_b: round(1 - w, 2)}
    return blended_oof, blended_test, weights
