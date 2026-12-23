"""Stage 2: pair-level models that correct the stacked stage-1 prediction gene by gene."""
import numpy as np

from . import config as cfg
from . import gbm, rownet
from .pairs import PairFeatures


def nan_row_standardise(Y):
    centred = Y - np.nanmean(Y, axis=1, keepdims=True)
    sd = np.nanstd(Y, axis=1, keepdims=True)
    return centred / np.where(sd > 0, sd, 1.0)


def design(features, mask, stage1):
    """Pair features of the entries in `mask` (4, K): X (n, 500, F), line (n,), kd (n,)."""
    X, line, kd = [], [], []
    for l in range(cfg.N_SCORED):
        kds = np.where(mask[l])[0]
        if len(kds):
            X.append(features.build(l, kds, {name: pred[l, kds] for name, pred in stage1.items()}))
            line.append(np.full(len(kds), l))
            kd.append(kds)
    return np.concatenate(X), np.concatenate(line), np.concatenate(kd)


def fit_predict(ds, visible, target, stage1):
    """Fit both stage-2 models on the visible entries and predict the target entries: {name: (4, K, 500)}.

    stage1 {model: (4, K, 500)} holds, for every entry, a stage-1 prediction made without its own response.
    """
    features = PairFeatures(ds, visible)
    names = features.names(list(stage1))
    X_train, line_train, kd_train = design(features, visible[: cfg.N_SCORED] & ds.has_support(visible)[: cfg.N_SCORED], stage1)
    y_train = nan_row_standardise(ds.response[line_train, kd_train][:, ds.scored])
    X_target, line_target, kd_target = design(features, target[: cfg.N_SCORED], stage1)
    base_feature = f"pred_z_{next(iter(stage1))}"
    preds = {
        "rownet": rownet.fit_predict(X_train, y_train, line_train, X_target, line_target, names, base_feature),
        "gbm": gbm.fit_predict(X_train, y_train, X_target, names),
    }
    out = {}
    for name, pred in preds.items():
        out[name] = np.zeros((cfg.N_SCORED, ds.n_kd, len(ds.scored)), np.float32)
        out[name][line_target, kd_target] = pred
    return out
