"""Stage 1a: kernel ridge regression on the source profile of a knockdown.

The source profile of a (line, knockdown) entry is a weighted mean of the responses (all measured genes) of the
same knockdown in the other lines. Knockdowns with close source profiles receive close predictions in the
target line: one Gaussian-kernel ridge regression per target line, with the 500 scored genes as outputs.
"""
from dataclasses import dataclass

import numpy as np

from . import config as cfg
from .data import row_pearson


@dataclass(frozen=True)
class KernelModel:
    name: str
    profile: str        # "mean": cell-count weighted mean of the support lines
    #                     "similarity": support lines also weighted by their similarity to the target line
    target: str         # "residual" (response minus the source profile) or "normalised" (unit-norm rows)
    balance_rows: bool  # down-weight knockdowns whose response has a large variance
    gamma: float        # kernel width, relative to the median squared distance between training profiles
    alpha: float        # ridge penalty


def weighted_mean(Y, support, kds, lines, weights):
    """Weighted mean over `lines` of the profiles Y[line, kds]; also returns which rows had any support."""
    num = np.zeros((len(kds), Y.shape[2]))
    den = np.zeros_like(num)
    for m in lines:
        if not support[m].any():
            continue
        profile = Y[m, kds]
        w = (weights[m, kds] * support[m])[:, None]
        finite = np.isfinite(profile)
        num += np.where(finite, profile, 0.0) * w
        den += finite * w
    return num / np.maximum(den, 1e-12), den.max(1) > 0


def line_similarity(Y, visible, scored):
    """(L, L) mean correlation between the responses of two lines over their common knockdowns."""
    n_lines = len(visible)
    rho = np.ones((n_lines, n_lines))
    for a in range(n_lines):
        for b in range(n_lines):
            if a != b:
                both = np.where(visible[a] & visible[b])[0]
                r = row_pearson(np.nan_to_num(Y[a, both][:, scored]).astype(float), np.nan_to_num(Y[b, both][:, scored]).astype(float))
                rho[a, b] = max(r.mean(), 0.02)
    return rho


def source_profile(kind, Y, visible, n_cells, line, kds, similarity=None):
    """Source profile of the entries (line, kds), built from the visible entries of the other lines."""
    support = visible[:, kds].copy()
    support[line] = False
    others = [m for m in range(len(visible)) if m != line]
    sqrt_n = np.sqrt(n_cells)
    if kind == "mean":
        return weighted_mean(Y, support, kds, others, sqrt_n)[0]
    if kind == "similarity":
        return weighted_mean(Y, support, kds, others, sqrt_n * similarity[line][:, None])[0]
    raise ValueError(kind)


def squared_distances(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)


def gaussian_kernels(X_train, X_target, gamma):
    """Kernel matrices (train, train) and (target, train); distances are scaled by their training median."""
    d_train = squared_distances(X_train, X_train)
    scale = np.median(d_train[np.triu_indices(len(X_train), 1)])
    return np.exp(-gamma * d_train / scale), np.exp(-gamma * squared_distances(X_target, X_train) / scale)


def balancing_weights(Y, quantile=0.25, clip=5.0):
    """Inverse-variance row weights, so that a few very strong knockdowns do not dominate the squared loss."""
    var = Y.var(1)
    w = 1.0 / (var + np.quantile(var[var > 0], quantile))
    w = np.minimum(w / w.mean(), clip)
    return w / w.mean()


def kernel_ridge(K_train, K_target, Y, alpha, weights=None):
    """Weighted kernel ridge with an unpenalised intercept; returns the predictions for the target rows."""
    w = np.ones(len(Y)) if weights is None else weights / weights.mean()
    mean = (w[:, None] * Y).sum(0) / w.sum()
    sw = np.sqrt(w)
    eigval, Q = np.linalg.eigh((K_train * sw[:, None]) * sw[None])
    coef = Q @ ((Q.T @ (sw[:, None] * (Y - mean))) / (np.maximum(eigval, 0) + alpha)[:, None])
    return K_target @ (sw[:, None] * coef) + mean


def unit_rows(Y):
    Y = Y - Y.mean(1, keepdims=True)
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)


def fit_predict(ds, visible, target, models):
    """Fit every model on the visible entries and predict the target entries: {name: (4, K, 500)}."""
    models = [KernelModel(**m) for m in models]
    Y = ds.masked_response(visible)
    similarity = line_similarity(Y, visible, ds.scored)
    supported = ds.has_support(visible)
    out = {m.name: np.zeros((cfg.N_SCORED, ds.n_kd, len(ds.scored)), np.float32) for m in models}
    for line in range(cfg.N_SCORED):
        train_kds = np.where(visible[line] & supported[line])[0]
        target_kds = np.where(target[line])[0]
        Y_train = np.nan_to_num(ds.response[line, train_kds][:, ds.scored]).astype(np.float64)
        profiles = {}
        for kind in {m.profile for m in models} | {"mean"}:
            profiles[kind] = tuple(source_profile(kind, Y, visible, ds.n_cells, line, kds, similarity) for kds in (train_kds, target_kds))
        base_train, base_target = (p[:, ds.scored] for p in profiles["mean"])
        for m in models:
            K_train, K_target = gaussian_kernels(*profiles[m.profile], m.gamma)
            weights = balancing_weights(Y_train) if m.balance_rows else None
            if m.target == "residual":
                pred = base_target + kernel_ridge(K_train, K_target, Y_train - base_train, m.alpha, weights)
            elif m.target == "normalised":
                pred = kernel_ridge(K_train, K_target, unit_rows(Y_train), m.alpha, weights)
            else:
                raise ValueError(m.target)
            out[m.name][line, target_kds] = pred
    return out
