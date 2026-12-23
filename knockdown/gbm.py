"""Stage 2b: gradient-boosted trees on the pair features, one row per (entry, scored gene)."""
import lightgbm as lgb
import numpy as np

from . import config as cfg


def fit_predict(X_train, y_train, X_target, names, params=cfg.GBM):
    """X (n, 500, F) pair features, y (n, 500) row-standardised targets with NaN where not scored: (n_target, 500)."""
    n_features = X_train.shape[2]
    y = y_train.reshape(-1)
    scored = np.isfinite(y)
    data = lgb.Dataset(X_train.reshape(-1, n_features)[scored], y[scored], feature_name=list(names), categorical_feature=["line"])
    booster = lgb.train(params["booster"], data, num_boost_round=params["n_rounds"])
    return booster.predict(X_target.reshape(-1, n_features)).reshape(X_target.shape[:2]).astype(np.float32)
