"""Gene-wise transfer of what the low-rank structure leaves behind.

After removing each line's own low-rank reconstruction, the residual of readout gene j for a knockdown is
correlated across lines (a direct effect of the knockdown on gene j shows up in every line). Per gene, the
standardised residuals of the lines are modelled as jointly Gaussian with correlations rho_j; the prediction
for the target line is the conditional mean given the residuals observed in the support lines.
"""
import numpy as np


class DirectTransfer:
    def __init__(self, ridge=0.02, min_pairs=30):
        self.ridge, self.min_pairs = ridge, min_pairs

    def fit(self, residual, visible):
        """residual (L, K, J) with NaN where unavailable, visible (L, K)."""
        n_lines, _, n_genes = residual.shape
        filled = np.nan_to_num(residual)
        self.visible = visible
        self.sd = np.sqrt((filled ** 2).sum(1) / visible.sum(1)[:, None]) + 1e-9
        self.standardised = filled / self.sd[:, None, :]
        self.rho = np.zeros((n_lines, n_lines, n_genes))
        for a in range(n_lines):
            for b in range(a + 1, n_lines):
                both = visible[a] & visible[b]
                if both.sum() < self.min_pairs:
                    continue
                r = (self.standardised[a, both] * self.standardised[b, both]).mean(0)
                # shrink the per-gene correlations towards their mean by the share of sampling variance
                signal_share = max(r.var() - 1.0 / both.sum(), 0.0) / max(r.var(), 1e-12)
                self.rho[a, b] = self.rho[b, a] = r.mean() + signal_share * (r - r.mean())
        return self

    def predict(self, line, kds):
        """Conditional mean of the target-line residual for the entries (line, kds): (len(kds), J)."""
        n_lines, n_genes = self.rho.shape[0], self.rho.shape[2]
        support = self.visible[:, kds].copy()
        support[line] = False
        out = np.zeros((len(kds), n_genes))
        codes = (support * (1 << np.arange(n_lines))[:, None]).sum(0)
        for code in np.unique(codes):
            if code == 0:
                continue
            rows = np.where(codes == code)[0]
            lines = [m for m in range(n_lines) if (code >> m) & 1]
            C = np.stack([np.stack([self.rho[a, b] if a != b else np.full(n_genes, 1.0 + self.ridge) for b in lines], -1) for a in lines], -2)
            observed = np.stack([self.standardised[a, kds[rows]] for a in lines], -1)
            coef = np.linalg.solve(C[None], observed[..., None])[..., 0]
            cross = np.stack([self.rho[line, a] for a in lines], -1)
            out[rows] = (coef * cross[None]).sum(-1) * self.sd[line][None]
        return out
