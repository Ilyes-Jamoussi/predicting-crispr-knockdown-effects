"""Paths, seeds and hyper-parameters. Every tunable value of the pipeline lives in this file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
PREDICTION_PATH = ROOT / "predictions.csv"

SCORED_LINES = ("K562", "RPE1", "Jurkat", "HepG2")
EXTRA_LINES = ("HCT116", "HEK293T")
LINES = SCORED_LINES + EXTRA_LINES
N_SCORED = len(SCORED_LINES)

SEED = 0
N_FOLDS = 10
N_THREADS = 8

# stage 1: kernel ridge on the source profile, low-rank Gaussian model, network
KERNEL_MODELS = (
    dict(name="kernel_residual", profile="similarity", target="residual", balance_rows=True, gamma=0.25, alpha=0.1),
    dict(name="kernel_normalised", profile="mean", target="normalised", balance_rows=False, gamma=0.25, alpha=0.1),
)
GAUSSIAN = dict(rank=100, kernel_gamma=0.5, kernel_alpha=0.3)
NET = dict(n_seeds=8, epochs=60, lr=1e-3, weight_decay=0.05, batch_size=128, width=512, depth=3, dropout=0.4, input_dropout=0.1,
           n_components=200, whitening=0.25, n_output_dims=150, support_dropout=0.3, augmented_share=0.5)

# stage 2: pair-level features
RESIDUAL_RANKS = (30, 100)   # ranks of the per-line reconstructions whose residuals are transferred gene by gene
N_LOADINGS = 16              # leading response directions of the target line used as gene descriptors

# stage 2: models
ROWNET = dict(n_seeds=3, epochs=4, lr=2e-3, weight_decay=1e-3, batch_size=64, width=384, depth=4, embedding=16, dropout=0.2)
GBM = dict(
    n_rounds=600,
    booster=dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.6,
                 bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, max_bin=127, seed=SEED, num_threads=N_THREADS,
                 deterministic=True, force_row_wise=True, verbose=-1),
)
