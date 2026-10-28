"""Random Forest, XGBoost and LSTM regressors behind one fit/predict interface.

All models consume windows of shape (n, window, n_sensors). The tree models
see hand-crafted window summaries; the LSTM sees the raw sequence.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from torch import nn
from xgboost import XGBRegressor

from . import config

# Search spaces shared by the Optuna baseline and the HPO agent so both explore
# the same region. Each entry: (kind, low, high[, log]) or ("cat", choices).
SEARCH_SPACES = {
    "random_forest": {
        "n_estimators": ("int", 50, 400),
        "max_depth": ("int", 4, 30),
        "min_samples_leaf": ("int", 1, 20),
        "max_features": ("float", 0.2, 1.0),
    },
    "xgboost": {
        "n_estimators": ("int", 100, 800),
        "max_depth": ("int", 2, 10),
        "learning_rate": ("float", 0.01, 0.3, True),
        "subsample": ("float", 0.5, 1.0),
        "colsample_bytree": ("float", 0.4, 1.0),
        "min_child_weight": ("float", 1.0, 20.0, True),
    },
    "lstm": {
        "hidden_size": ("int", 16, 128),
        "num_layers": ("int", 1, 3),
        "dropout": ("float", 0.0, 0.5),
        "learning_rate": ("float", 1e-4, 1e-2, True),
        "batch_size": ("cat", [64, 128, 256]),
        "epochs": ("int", 5, 40),
    },
}

DEFAULT_PARAMS = {
    "random_forest": {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 4, "max_features": 0.5},
    "xgboost": {"n_estimators": 400, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8,
                "colsample_bytree": 0.8, "min_child_weight": 5.0},
    "lstm": {"hidden_size": 64, "num_layers": 2, "dropout": 0.2, "learning_rate": 1e-3,
             "batch_size": 128, "epochs": 25},
}


def clip_params(model_type: str, params: dict) -> dict:
    """Fill missing values with defaults and clamp to the search space."""
    space = SEARCH_SPACES[model_type]
    out = dict(DEFAULT_PARAMS[model_type])
    for key, value in (params or {}).items():
        if key not in space:
            continue
        spec = space[key]
        if spec[0] == "cat":
            out[key] = value if value in spec[1] else min(spec[1], key=lambda c: abs(c - float(value)))
        elif spec[0] == "int":
            out[key] = int(np.clip(round(float(value)), spec[1], spec[2]))
        else:
            out[key] = float(np.clip(float(value), spec[1], spec[2]))
    return out


def window_features(X: np.ndarray) -> np.ndarray:
    """Per-sensor last value, mean, std, min, max and linear slope over the window."""
    t = np.arange(X.shape[1], dtype=np.float32)
    t = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
    slope = np.einsum("t,nts->ns", t, X)
    return np.concatenate([X[:, -1], X.mean(1), X.std(1), X.min(1), X.max(1), slope], axis=1)


class TreeModel:
    def __init__(self, model_type: str, params: dict, seed: int = config.SEED):
        self.model_type = model_type
        self.params = clip_params(model_type, params)
        if model_type == "random_forest":
            self.model = RandomForestRegressor(random_state=seed, n_jobs=-1, **self.params)
        else:
            self.model = XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", **self.params)

    def fit(self, X, y, X_val=None, y_val=None):
        self.model.fit(window_features(X), y)
        return self

    def predict(self, X) -> np.ndarray:
        return np.clip(self.model.predict(window_features(X)), 0, None)


class _LSTMNet(nn.Module):
    def __init__(self, n_features, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class LSTMModel:
    def __init__(self, params: dict, seed: int = config.SEED):
        self.params = clip_params("lstm", params)
        self.seed = seed
        self.best_epoch = self.params["epochs"]

    def fit(self, X, y, X_val=None, y_val=None):
        """Train with Adam; if validation data is given, keep the best epoch's weights."""
        torch.manual_seed(self.seed)
        p = self.params
        self.net = _LSTMNet(X.shape[2], p["hidden_size"], p["num_layers"], p["dropout"])
        opt = torch.optim.Adam(self.net.parameters(), lr=p["learning_rate"])
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y / config.RUL_CAP)
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state = float("inf"), None
        for epoch in range(1, p["epochs"] + 1):
            self.net.train()
            for idx in torch.randperm(len(Xt), generator=gen).split(p["batch_size"]):
                opt.zero_grad()
                loss = nn.functional.mse_loss(self.net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
            if X_val is not None:
                val_rmse = float(np.sqrt(np.mean((self.predict(X_val) - y_val) ** 2)))
                if val_rmse < best:
                    best, self.best_epoch = val_rmse, epoch
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, X) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.from_numpy(np.asarray(X, np.float32))).numpy()
        return np.clip(out * config.RUL_CAP, 0, None)


def build(model_type: str, params: dict | None = None, seed: int = config.SEED):
    if model_type == "lstm":
        return LSTMModel(params or {}, seed)
    if model_type in ("random_forest", "xgboost"):
        return TreeModel(model_type, params or {}, seed)
    raise ValueError(f"Unknown model_type {model_type!r}; choose from {config.MODEL_TYPES}")


def refit_params(model_type: str, model) -> dict:
    """Parameters for refitting on all training data (LSTM uses its best epoch)."""
    params = dict(model.params)
    if model_type == "lstm":
        params["epochs"] = model.best_epoch
    return params
