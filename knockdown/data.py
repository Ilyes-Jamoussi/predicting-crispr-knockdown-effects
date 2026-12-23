"""The dataset as aligned arrays, the metric and the prediction writer."""
import numpy as np
import pandas as pd

from . import config as cfg

META_COLUMNS = ["id", "line", "target_gene", "target_symbol", "n_cells", "fold", "extra_line"]


class Dataset:
    """The released responses arranged as a (line, knockdown, gene) tensor.

    response  (L, K, G) float32, NaN where the entry is not released or the gene is the knocked-down one
    train     (L, K) bool, the entry is released for training
    test      (L, K) bool, the entry has to be predicted
    n_cells   (L, K) cells pooled into a released entry, 0 elsewhere
    scored    (500,) indices of the scored genes among the G measured genes
    kd_gene   (K,) index of the knocked-down gene among the measured genes, -1 when it is not measured
    baseline  (L, G) control expression of each line, in counts per 10,000
    line_mean (L, G) average response subtracted by the data providers
    """

    def __init__(self, data_dir=cfg.DATA_DIR):
        genes = pd.read_csv(data_dir / "genes.csv")
        train = pd.read_parquet(data_dir / "train.parquet")
        self.test_table = pd.read_csv(data_dir / "test.csv")
        self.gene_ids = genes.gene_id.to_numpy()
        self.scored = np.where(genes.scored.to_numpy())[0]

        self.knockdowns = np.array(sorted(set(train.target_gene) | set(self.test_table.target_gene)))
        line_index = {name: i for i, name in enumerate(cfg.LINES)}
        kd_index = {gene: i for i, gene in enumerate(self.knockdowns)}
        gene_index = {gene: i for i, gene in enumerate(self.gene_ids)}
        n_lines, n_kd, n_genes = len(cfg.LINES), len(self.knockdowns), len(self.gene_ids)

        li = train.line.map(line_index).to_numpy()
        ki = train.target_gene.map(kd_index).to_numpy()
        self.response = np.full((n_lines, n_kd, n_genes), np.nan, np.float32)
        self.response[li, ki] = train[self.gene_ids].to_numpy(np.float32)
        self.train = np.zeros((n_lines, n_kd), bool)
        self.train[li, ki] = True
        self.n_cells = np.zeros((n_lines, n_kd), np.float32)
        self.n_cells[li, ki] = train.n_cells.to_numpy()

        self.test_line = self.test_table.line.map(line_index).to_numpy()
        self.test_kd = self.test_table.target_gene.map(kd_index).to_numpy()
        self.test = np.zeros((n_lines, n_kd), bool)
        self.test[self.test_line, self.test_kd] = True
        self.kd_gene = np.array([gene_index.get(gene, -1) for gene in self.knockdowns])

        baseline = pd.read_csv(data_dir / "baseline_expression.csv").set_index("line")
        self.baseline = baseline.loc[list(cfg.LINES), self.gene_ids].to_numpy(np.float64)
        line_mean = pd.read_csv(data_dir / "line_mean_response.csv").set_index("line")
        self.line_mean = line_mean.loc[list(cfg.LINES), self.gene_ids].to_numpy(np.float64)
        self.template_path = data_dir / "sample_submission.csv"

    @property
    def n_kd(self):
        return len(self.knockdowns)

    def masked_response(self, visible):
        """Response tensor with every entry outside `visible` hidden (NaN)."""
        return np.where(visible[:, :, None], self.response, np.nan)

    def has_support(self, visible):
        """(L, K) True when the knockdown is visible in at least one other line."""
        return (visible.sum(0)[None] - visible) > 0


def row_standardise(A):
    """Centre and scale every row (last axis); rows with no spread are left at zero."""
    A = A - A.mean(-1, keepdims=True)
    sd = A.std(-1, keepdims=True)
    return A / np.where(sd > 0, sd, 1.0)


def row_pearson(pred, truth):
    """Pearson correlation of each row over the columns where the truth is finite (the evaluation metric)."""
    ok = np.isfinite(truth)
    n = ok.sum(1)
    p = np.where(ok, pred - (np.where(ok, pred, 0.0).sum(1) / n)[:, None], 0.0)
    t = np.where(ok, truth - (np.where(ok, truth, 0.0).sum(1) / n)[:, None], 0.0)
    den = np.sqrt((p ** 2).sum(1) * (t ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (p * t).sum(1) / den
    return np.where(den > 0, r, 0.0)


def write_predictions(ds, pred, path=cfg.PREDICTION_PATH):
    """Write pred (4, K, 500) at the test entries in the format of the template file, after validation."""
    values = pred[ds.test_line, ds.test_kd].astype(np.float64)
    sample = pd.read_csv(ds.template_path, usecols=["id"])
    columns = list(pd.read_csv(ds.template_path, nrows=0).columns)
    assert np.isfinite(values).all(), "non-finite prediction"
    assert (values.std(1) > 0).all(), "constant row: it would score zero"
    assert columns[1:] == list(ds.gene_ids[ds.scored]), "scored genes do not match the template"
    assert (sample.id.to_numpy() == ds.test_table.id.to_numpy()).all(), "ids do not match the template"
    table = pd.DataFrame(values, columns=columns[1:])
    table.insert(0, "id", ds.test_table.id.to_numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6g")
    return table
