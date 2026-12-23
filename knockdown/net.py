"""Stage 1c: PCNet, a network on the source profile of a knockdown.

Input: the cell-count weighted mean of the support lines, expressed in a common principal-component basis of
all visible profiles, with the support mask and cell counts. Support lines are randomly dropped at every step,
so the same target is seen behind many different inputs. Output: the 500 scored genes of the target line,
confined to the leading principal directions of that line's training responses and trained on the row-wise
correlation. All six lines are training targets (the two extra lines as auxiliary tasks for the shared trunk).
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.extmath import randomized_svd

from . import config as cfg
from .loss import pearson_loss


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x):
        return x + self.net(x)


class PCNet(nn.Module):
    """Shared trunk, then per target line a head (plus a linear shortcut) onto that line's output subspace."""

    def __init__(self, n_inputs, bases, width, depth, dropout, input_dropout):
        super().__init__()
        self.trunk = nn.Sequential(nn.Dropout(input_dropout), nn.Linear(n_inputs, width), nn.GELU(),
                                   *[ResidualBlock(width, dropout) for _ in range(depth)], nn.LayerNorm(width))
        self.heads = nn.ModuleList([nn.Linear(width, b.shape[1]) for b in bases])
        self.shortcuts = nn.ModuleList([nn.Linear(n_inputs, b.shape[1]) for b in bases])
        for t, basis in enumerate(bases):
            self.register_buffer(f"basis_{t}", torch.tensor(basis, dtype=torch.float32))

    def forward(self, x, line):
        h = self.trunk(x)
        out = torch.zeros(len(x), self.basis_0.shape[0])
        for t in range(len(self.heads)):
            rows = line == t
            if rows.any():
                out[rows] = (self.heads[t](h[rows]) + self.shortcuts[t](x[rows])) @ getattr(self, f"basis_{t}").T
        return out


def common_scores(Y, visible, n_components, whitening):
    """Scores (L, K, n_components) of every visible profile in the PCA basis of all visible profiles pooled.

    Component k is divided by sd_k ** whitening (in units of the first component): partial whitening, so the
    trailing components are not drowned by the leading ones.
    """
    lines, kds = np.where(visible)
    profiles = np.nan_to_num(Y[lines, kds]).astype(np.float32)
    profiles -= profiles.mean(0)
    components = randomized_svd(profiles, n_components=n_components, n_iter=3, random_state=cfg.SEED)[2]
    scores = profiles @ components.T
    sd = scores.std(0)
    Z = np.zeros(visible.shape + (n_components,), np.float32)
    Z[lines, kds] = scores / sd[0] / (sd / sd[0]) ** whitening
    return Z


def output_subspace(ds, visible, line, n_dims):
    """Leading principal directions of the row-standardised responses of the visible entries of `line`."""
    Y = np.nan_to_num(ds.response[line, np.where(visible[line])[0]][:, ds.scored]).astype(np.float64)
    Y = (Y - Y.mean(1, keepdims=True)) / (Y.std(1, keepdims=True) + 1e-9)
    return np.linalg.svd(Y - Y.mean(0), full_matrices=False)[2][:n_dims].T.copy()


def train_one(seed, data, params):
    """Train one network and return its row-standardised predictions for the target entries."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Z, log_n, sqrt_n, available = data["scores"], data["log_n"], data["sqrt_n"], data["available"]
    line, kd, truth, valid, reliability = data["line"], data["kd"], data["truth"], data["valid"], data["reliability"]
    n_lines, n = len(available), len(line)

    def inputs(line, kd, support):
        """Network input for entries (line, kd) given the (B, L) mask of the support lines actually used."""
        w = sqrt_n[:, kd].T * support
        mean_profile = (Z[:, kd].permute(1, 0, 2) * w[:, :, None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-6)
        return torch.cat([mean_profile, support, log_n[:, kd].T * support, nn.functional.one_hot(line, n_lines).float()], 1)

    def support_of(line, kd):
        support = available[:, kd].T.clone()
        support[torch.arange(len(line)), line] = 0
        return support

    model = PCNet(Z.shape[2] + 3 * n_lines, data["bases"], params["width"], params["depth"], params["dropout"], params["input_dropout"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    steps = params["epochs"] * int(np.ceil(n / params["batch_size"]))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=params["lr"], total_steps=steps, pct_start=0.15)
    model.train()
    for _ in range(params["epochs"]):
        order = torch.tensor(rng.permutation(n))
        for start in range(0, n, params["batch_size"]):
            b = order[start:start + params["batch_size"]]
            support = support_of(line[b], kd[b])
            # augmentation: for a share of the batch, drop support lines at random (never all of them)
            drop = (torch.rand_like(support) < params["support_dropout"]) & (torch.rand(len(b), 1) < params["augmented_share"])
            reduced = support * ~drop
            support = torch.where(reduced.sum(1, keepdim=True) > 0, reduced, support)
            out = model(inputs(line[b], kd[b], support), line[b])
            loss = (pearson_loss(out, truth[b], valid[b]) * reliability[b]).sum() / reliability[b].sum()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    model.eval()
    with torch.no_grad():
        target_line, target_kd = data["target_line"], data["target_kd"]
        p = model(inputs(target_line, target_kd, support_of(target_line, target_kd)), target_line).numpy()
    return (p - p.mean(1, keepdims=True)) / (p.std(1, keepdims=True) + 1e-9)


def fit_predict(ds, visible, target, params=cfg.NET):
    """Average of `n_seeds` networks trained in parallel: {"pcnet": (4, K, 500)}."""
    ns, n_lines = cfg.N_SCORED, len(visible)
    Y = ds.masked_response(visible)
    lines, kds = np.where(visible & ds.has_support(visible))
    truth = ds.response[lines, kds][:, ds.scored]
    valid = np.isfinite(truth)
    truth = np.nan_to_num(truth)
    truth = (truth - truth.mean(1, keepdims=True)) / (truth.std(1, keepdims=True) + 1e-9)
    n_cells = ds.n_cells[lines, kds]
    median = np.array([np.median(ds.n_cells[l][visible[l]]) for l in range(n_lines)])[lines]
    log_n = np.where(visible, np.log(np.maximum(ds.n_cells, 1)), np.nan)
    target_lines, target_kds = np.where(target[:ns])
    data = dict(
        scores=torch.tensor(common_scores(Y, visible, params["n_components"], params["whitening"])),
        bases=[output_subspace(ds, visible, line, params["n_output_dims"]) for line in range(n_lines)],
        log_n=torch.tensor(np.nan_to_num(log_n - np.nanmedian(log_n, axis=1, keepdims=True)), dtype=torch.float32),
        sqrt_n=torch.tensor(np.where(visible, np.sqrt(ds.n_cells), 0.0), dtype=torch.float32),
        available=torch.tensor(visible, dtype=torch.float32),
        line=torch.tensor(lines), kd=torch.tensor(kds),
        truth=torch.tensor(truth, dtype=torch.float32), valid=torch.tensor(valid, dtype=torch.float32),
        reliability=torch.tensor(n_cells / (n_cells + median), dtype=torch.float32),
        target_line=torch.tensor(target_lines), target_kd=torch.tensor(target_kds),
    )
    seeds = [cfg.SEED + i for i in range(params["n_seeds"])]
    with ProcessPoolExecutor(min(cfg.N_THREADS, len(seeds)), mp_context=multiprocessing.get_context("spawn")) as pool:
        preds = list(pool.map(partial(train_one, data=data, params=params), seeds))
    out = np.zeros((ns, ds.n_kd, len(ds.scored)), np.float32)
    out[target_lines, target_kds] = np.mean(preds, axis=0)
    return {"pcnet": out}
