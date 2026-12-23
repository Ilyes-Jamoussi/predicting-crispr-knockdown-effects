"""Stage 2a: RowNet, a network shared across readout genes and trained on the row-wise correlation.

One training example is one entry: a (500, F) block of pair features. The same MLP is applied to every gene,
with a learned embedding per (line, gene) so that transfer strengths can depend on the gene, and a pooled
summary of the whole entry so that the mix of low-rank and direct signal can depend on the entry. The output
starts from the stacked stage-1 prediction (residual connection), so the network only learns the correction.
"""
import numpy as np
import torch
import torch.nn as nn

from . import config as cfg
from .loss import pearson_loss


class RobustScaler:
    """Median / inter-decile scaling per feature, clipped, with missing values set to the median."""

    def fit(self, X, keep_raw=()):
        sample = X[:: max(1, len(X) // 400_000)]
        self.median = np.nanmedian(sample, axis=0)
        low, high = np.nanpercentile(sample, [10, 90], axis=0)
        self.scale = np.where(high - low > 1e-9, (high - low) / 2.56, 1.0)
        for i in keep_raw:
            self.median[i], self.scale[i] = 0.0, 1.0
        return self

    def transform(self, X):
        return np.nan_to_num(np.clip((X - self.median) / self.scale, -10, 10), nan=0.0).astype(np.float32)


class RowNet(nn.Module):
    def __init__(self, n_features, n_genes, base_index, embedding=16, width=384, depth=4, dropout=0.2):
        super().__init__()
        self.n_genes, self.base_index = n_genes, base_index
        self.embedding = nn.Embedding(cfg.N_SCORED * n_genes, embedding)
        nn.init.normal_(self.embedding.weight, std=0.05)
        self.encoder = nn.Sequential(nn.Linear(n_features + embedding, width), nn.GELU())
        self.context = nn.Sequential(nn.Linear(2 * width, width), nn.GELU())
        layers = []
        for _ in range(depth - 1):
            layers += [nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.base_weight = nn.Parameter(torch.ones(1))

    def forward(self, X, line):
        """X (B, G, F) scaled features, line (B,) index of the target line."""
        gene = line[:, None] * self.n_genes + torch.arange(X.shape[1], device=X.device)[None]
        h = self.encoder(torch.cat([X, self.embedding(gene)], -1))
        h = h + self.context(torch.cat([h, h.mean(1, keepdim=True).expand_as(h)], -1))
        return self.base_weight * X[:, :, self.base_index] + self.head(self.body(h))[..., 0]


def train(X, y, line, base_index, params, seed, device):
    """X (n, G, F) scaled, y (n, G) row-standardised targets with NaN where not scored."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, n_genes, n_features = X.shape
    X_t, line_t = torch.from_numpy(X), torch.from_numpy(line.astype(np.int64))
    y_t, valid_t = torch.from_numpy(np.nan_to_num(y).astype(np.float32)), torch.from_numpy(np.isfinite(y).astype(np.float32))
    model = RowNet(n_features, n_genes, base_index, params["embedding"], params["width"], params["depth"], params["dropout"]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    steps = params["epochs"] * int(np.ceil(n / params["batch_size"]))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=params["lr"], total_steps=steps, pct_start=0.15)
    model.train()
    for _ in range(params["epochs"]):
        order = rng.permutation(n)
        for start in range(0, n, params["batch_size"]):
            batch = torch.from_numpy(order[start:start + params["batch_size"]])
            pred = model(X_t[batch].to(device), line_t[batch].to(device))
            loss = pearson_loss(pred, y_t[batch].to(device), valid_t[batch].to(device)).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    return model


@torch.no_grad()
def predict(model, X, line, device, batch_size=256):
    model.eval()
    out = []
    for start in range(0, len(X), batch_size):
        x = torch.from_numpy(X[start:start + batch_size]).to(device)
        out.append(model(x, torch.from_numpy(line[start:start + batch_size].astype(np.int64)).to(device)).cpu().numpy())
    return np.concatenate(out)


def fit_predict(X_train, y_train, line_train, X_target, line_target, names, base_feature, params=cfg.ROWNET):
    """Average of `n_seeds` networks, each prediction row-standardised: (n_target, 500)."""
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    keep = [i for i, name in enumerate(names) if name != "line"]  # the line enters through the embedding
    base_index = keep.index(names.index(base_feature))
    n_features = len(keep)
    scaler = RobustScaler().fit(X_train[:, :, keep].reshape(-1, n_features), keep_raw=[base_index])
    X_train = scaler.transform(X_train[:, :, keep].reshape(-1, n_features)).reshape(len(X_train), -1, n_features)
    X_target = scaler.transform(X_target[:, :, keep].reshape(-1, n_features)).reshape(len(X_target), -1, n_features)
    out = np.zeros(X_target.shape[:2], np.float32)
    for seed in range(params["n_seeds"]):
        model = train(X_train, y_train, line_train, base_index, params, cfg.SEED + seed, device)
        p = predict(model, X_target, line_target, device)
        out += (p - p.mean(1, keepdims=True)) / (p.std(1, keepdims=True) + 1e-9) / params["n_seeds"]
    return out
