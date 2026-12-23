"""Stage 1b: low-rank Gaussian model across lines.

Each line is reduced to its leading principal components. The scores of the six lines are modelled as one
joint Gaussian, fitted by EM because every knockdown is seen in a subset of the lines only. Two predictions
come out of it: the conditional mean of the target line's scores ("gaussian"), and a kernel ridge regression
on the completed scores of the other lines ("kernel_pcs").
"""
import numpy as np

from . import config as cfg
from .kernel import gaussian_kernels, kernel_ridge


def line_pca(Y, visible, rank):
    """Top-`rank` PCA of every line on its visible rows.

    Returns scores (L, K, rank) with NaN rows where the line is not visible, and per line the loadings (G, rank),
    the column means and the standard deviations of the scores.
    """
    n_lines, n_kd, _ = Y.shape
    scores = np.full((n_lines, n_kd, rank), np.nan)
    loadings, means, scales = [], [], []
    for m in range(n_lines):
        rows = np.where(visible[m])[0]
        X = np.nan_to_num(Y[m, rows]).astype(np.float64)
        mean = X.mean(0)
        X -= mean
        eigval, U = np.linalg.eigh(X @ X.T)
        eigval, U = eigval[::-1][:rank], U[:, ::-1][:, :rank]
        singular = np.sqrt(np.maximum(eigval, 1e-12))
        V = X.T @ (U / singular)
        scores[m, rows] = X @ V
        loadings.append(V)
        means.append(mean)
        scales.append(singular / np.sqrt(len(rows)))
    return scores, loadings, means, scales


class JointGaussian:
    """EM for a Gaussian over the concatenated per-line score blocks, with whole blocks missing."""

    def __init__(self, n_iter=25, ridge=1e-2):
        self.n_iter, self.ridge = n_iter, ridge

    @staticmethod
    def _patterns(observed):
        """Yield (rows, observed columns, missing columns) for every pattern of observed lines."""
        n_lines = observed.shape[1]
        codes = (observed * (1 << np.arange(n_lines))).sum(1)
        for code in np.unique(codes):
            lines = np.array([(code >> m) & 1 for m in range(n_lines)], bool)
            yield np.where(codes == code)[0], lines

    def _conditional(self, obs, mis):
        """Regression matrix of the missing block on the observed block."""
        S_oo = self.cov[np.ix_(obs, obs)] + self.ridge * np.eye(len(obs))
        S_mo = self.cov[np.ix_(mis, obs)]
        return np.linalg.solve(S_oo, S_mo.T).T, S_mo

    def fit(self, Z):
        """Z (L, K, r) scores with NaN blocks."""
        n_lines, n_kd, r = Z.shape
        X = Z.transpose(1, 0, 2).reshape(n_kd, n_lines * r)
        observed = ~np.isnan(Z[:, :, 0]).T
        keep = observed.any(1)
        X, observed = X[keep], observed[keep]
        self.mean = np.nanmean(X, 0)
        self.cov = np.cov(np.where(np.isnan(X), self.mean, X).T) + 1e-6 * np.eye(X.shape[1])
        for _ in range(self.n_iter):
            completed = np.empty_like(X)
            extra_cov = np.zeros_like(self.cov)
            for rows, lines in self._patterns(observed):
                obs, mis = np.where(np.repeat(lines, r))[0], np.where(~np.repeat(lines, r))[0]
                completed[rows] = X[rows]
                if len(mis) == 0:
                    continue
                W, S_mo = self._conditional(obs, mis)
                completed[np.ix_(rows, mis)] = self.mean[mis] + (X[np.ix_(rows, obs)] - self.mean[obs]) @ W.T
                extra_cov[np.ix_(mis, mis)] += len(rows) * (self.cov[np.ix_(mis, mis)] - W @ S_mo.T)
            self.mean = completed.mean(0)
            centred = completed - self.mean
            self.cov = (centred.T @ centred + extra_cov) / len(X)
        return self

    def complete(self, Z, exclude_line):
        """Conditional mean of every block given the observed blocks, `exclude_line` being treated as unseen.

        Returns the completed scores (K, L, r) and the (K, L) mask of the blocks that were used as observed.
        """
        n_lines, n_kd, r = Z.shape
        X = Z.transpose(1, 0, 2).reshape(n_kd, n_lines * r)
        observed = ~np.isnan(Z[:, :, 0]).T
        observed[:, exclude_line] = False
        completed = np.tile(self.mean, (n_kd, 1))
        for rows, lines in self._patterns(observed):
            if not lines.any():
                continue
            obs, mis = np.where(np.repeat(lines, r))[0], np.where(~np.repeat(lines, r))[0]
            completed[np.ix_(rows, obs)] = X[np.ix_(rows, obs)]
            if len(mis):
                W, _ = self._conditional(obs, mis)
                completed[np.ix_(rows, mis)] = self.mean[mis] + (X[np.ix_(rows, obs)] - self.mean[obs]) @ W.T
        return completed.reshape(n_kd, n_lines, r), observed


def fit_predict(ds, visible, target, rank, kernel_gamma, kernel_alpha):
    """Predictions for the target entries: {"gaussian": ..., "kernel_pcs": ...}, each (4, K, 500)."""
    Y = ds.masked_response(visible)
    scores, loadings, means, scales = line_pca(Y, visible, rank)
    scores = scores / np.array([s[0] for s in scales])[:, None, None]
    model = JointGaussian().fit(scores)
    out = {name: np.zeros((cfg.N_SCORED, ds.n_kd, len(ds.scored)), np.float32) for name in ("gaussian", "kernel_pcs")}
    for line in range(cfg.N_SCORED):
        target_kds = np.where(target[line])[0]
        completed, observed = model.complete(scores, exclude_line=line)
        V, mean = loadings[line][ds.scored], means[line][ds.scored]
        out["gaussian"][line, target_kds] = (completed[target_kds, line] * scales[line][0]) @ V.T + mean
        others = [m for m in range(len(visible)) if m != line]
        train_kds = np.where(visible[line] & observed.any(1))[0]
        X = completed[:, others].reshape(ds.n_kd, -1)
        Y_train = np.nan_to_num(ds.response[line, train_kds][:, ds.scored]).astype(np.float64)
        K_train, K_target = gaussian_kernels(X[train_kds], X[target_kds], kernel_gamma)
        out["kernel_pcs"][line, target_kds] = kernel_ridge(K_train, K_target, Y_train, kernel_alpha)
    return out
