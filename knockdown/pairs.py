"""Stage-2 features: one row per (entry, scored gene) pair.

The stage-1 models predict a whole entry at once and mostly capture the low-rank part of the response. The
pair-level features expose what they miss: the value of the same readout gene for the same knockdown in the
support lines, raw and as residuals of a low-rank reconstruction, together with descriptors of the gene.
"""
import warnings

import numpy as np

from . import config as cfg
from .data import row_standardise
from .direct import DirectTransfer
from .gaussian import line_pca


class PairFeatures:
    def __init__(self, ds, visible, ranks=cfg.RESIDUAL_RANKS, n_loadings=cfg.N_LOADINGS):
        self.ds, self.visible, self.ranks, self.n_loadings = ds, visible, ranks, n_loadings
        S = ds.scored
        n_lines = len(visible)
        Y = ds.masked_response(visible)
        self.raw = Y[:, :, S].astype(np.float32)
        self.sqrt_n = np.where(visible, np.sqrt(ds.n_cells), 0.0)
        self.log_baseline = np.log1p(np.nan_to_num(ds.baseline[:, S]))
        self.gene_sd = np.stack([np.nanstd(self.raw[m][visible[m]], axis=0) for m in range(n_lines)])
        self.line_mean = ds.line_mean[:, S]
        # residuals of each line's own rank-r reconstruction, in robust standard units
        self.residual, self.residual_z, self.residual_scale, self.direct = {}, {}, {}, {}
        for r in ranks:
            scores, loadings, means, _ = line_pca(Y, visible, r)
            E = np.full(self.raw.shape, np.nan, np.float32)
            for m in range(n_lines):
                rows = np.where(visible[m])[0]
                E[m, rows] = np.nan_to_num(self.raw[m, rows]) - (scores[m, rows] @ loadings[m][S].T + means[m][S])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scale = np.nanmedian(np.abs(E), axis=1) * 1.4826 + 1e-9
            self.residual[r], self.residual_scale[r], self.residual_z[r] = E, scale, E / scale[:, None, :]
            self.direct[r] = DirectTransfer().fit(E.astype(np.float64), visible)
        # leading directions of each scored line's responses, as gene descriptors
        self.loadings = []
        for m in range(cfg.N_SCORED):
            X = np.nan_to_num(self.raw[m, np.where(visible[m])[0]]).astype(np.float64)
            Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)[2]
            self.loadings.append(Vt[:n_loadings].T * np.sqrt(len(S)))

    def names(self, models):
        n_lines = len(self.visible)
        nm = ["line", "n_support_scored", "n_support_extra"] + [f"spread_{k}" for k in models]
        nm += ["log_baseline", "log_baseline_others", "gene_sd", "line_mean"] + [f"loading_{i}" for i in range(self.n_loadings)]
        for r in self.ranks:
            nm += [f"resid_scale_r{r}"] + [f"rho_r{r}_{m}" for m in range(n_lines)] + [f"rho_r{r}_mean"]
        nm += [f"pred_{k}" for k in models] + [f"pred_z_{k}" for k in models]
        nm += [f"raw_{m}" for m in range(n_lines)] + ["raw_mean", "raw_mean_scored", "raw_mean_extra"]
        for r in self.ranks:
            nm += [f"z_r{r}_{m}" for m in range(n_lines)]
            nm += [f"z_r{r}_{s}" for s in ("sum", "signed_sq", "extreme", "n_above_2", "n_below_2", "weighted")]
            nm += [f"resid_r{r}_mean", f"direct_r{r}", f"direct_r{r}_rel"]
        return nm + ["is_knocked_down"]

    def build(self, line, kds, stage1):
        """Features of the entries (line, kds): (len(kds), 500, n_features). stage1: {model: (len(kds), 500)}."""
        ds, n, G = self.ds, len(kds), len(self.ds.scored)
        n_lines = len(self.visible)
        others = [m for m in range(n_lines) if m != line]
        support = self.visible[:, kds].copy()
        support[line] = False
        cols = []

        def per_entry(v):
            cols.append(np.repeat(np.asarray(v, np.float32), G))

        def per_gene(v):
            cols.append(np.tile(np.asarray(v, np.float32), n))

        def per_pair(v):
            cols.append(np.asarray(v, np.float32).reshape(-1))

        def visible_only(A):
            return np.stack([np.where(support[m][:, None], A[m, kds], np.nan) for m in range(n_lines)])

        per_entry(np.full(n, line))
        per_entry(support[: cfg.N_SCORED].sum(0))
        per_entry(support[cfg.N_SCORED:].sum(0))
        spreads = [p.std(1) for p in stage1.values()]
        for s in spreads:
            per_entry(s)
        per_gene(self.log_baseline[line])
        per_gene(self.log_baseline[others].mean(0))
        per_gene(self.gene_sd[line])
        per_gene(self.line_mean[line])
        for i in range(self.n_loadings):
            per_gene(self.loadings[line][:, i])
        for r in self.ranks:
            rho = self.direct[r].rho
            per_gene(self.residual_scale[r][line])
            for m in range(n_lines):
                per_gene(np.full(G, np.nan) if m == line else rho[line, m])
            per_gene(rho[line][others].mean(0))
        for p in stage1.values():
            per_pair(p)
        for p in stage1.values():
            per_pair(row_standardise(p))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # means over lines that are all hidden are NaN on purpose
            raw = visible_only(self.raw)
            for m in range(n_lines):
                per_pair(raw[m])
            per_pair(np.nanmean(raw, 0))
            per_pair(np.nanmean(raw[: cfg.N_SCORED], 0))
            per_pair(np.nanmean(raw[cfg.N_SCORED:], 0))
            w = np.where(support, self.sqrt_n[:, kds], 0.0)[:, :, None]
            for r in self.ranks:
                z = visible_only(self.residual_z[r])
                for m in range(n_lines):
                    per_pair(z[m])
                z0 = np.nan_to_num(z)
                per_pair(z0.sum(0))
                per_pair((z0 * np.abs(z0)).sum(0))
                per_pair(np.take_along_axis(z0, np.abs(z0).argmax(0)[None], 0)[0])
                per_pair((z0 > 2).sum(0))
                per_pair((z0 < -2).sum(0))
                per_pair((z0 * w).sum(0) / np.maximum(w.sum(0), 1e-9))
                per_pair(np.nanmean(visible_only(self.residual[r]), 0))
                direct = self.direct[r].predict(line, kds)
                per_pair(direct)
                per_pair(direct / np.maximum(spreads[0], 1e-6)[:, None])
        is_kd = np.zeros((n, G), np.float32)
        position = {g: i for i, g in enumerate(ds.scored)}
        for i, g in enumerate(ds.kd_gene[kds]):
            if g in position:
                is_kd[i, position[g]] = 1
        per_pair(is_kd)
        return np.stack(cols, axis=1).reshape(n, G, -1)
