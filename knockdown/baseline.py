"""Baseline: the mean response of the same knockdown in the other lines where it was measured."""
import numpy as np

from . import config as cfg


def predict(ds):
    """(4, K, 500) baseline prediction for every entry of the scored lines, zero when no other line is available."""
    response = ds.response[:, :, ds.scored]
    known = ds.train[:, :, None] & np.isfinite(response)
    total, count = np.where(known, response, 0.0).sum(0), known.sum(0)
    pred = np.zeros((cfg.N_SCORED, ds.n_kd, len(ds.scored)), np.float32)
    for line in range(cfg.N_SCORED):
        own = np.where(known[line], response[line], 0.0)
        pred[line] = (total - own) / np.maximum(count - known[line], 1)
    return pred
