"""Unsupervised detectors that flag tampered sensor windows.

Both detectors are trained on clean training windows only and calibrated so that
about 1% of clean training windows are flagged.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from torch import nn

from . import config


class IsolationForestDetector:
    """Isolation Forest on cross-sensor consistency features.

    Tampered readings usually stay inside each sensor's normal range, so marginal
    window statistics barely move. What breaks is the physical coupling between
    sensors: each sensor is regressed on the others (on clean data), and the
    residuals of the window mean and the last five cycles, plus the std of
    first differences, are what the forest scores.
    """

    name = "isolation_forest"

    def __init__(self, quantile: float = 0.99, seed: int = config.SEED):
        self.quantile, self.seed = quantile, seed

    def _features(self, X) -> np.ndarray:
        X = np.asarray(X, np.float32)
        parts = []
        for summary in (X.mean(1), X[:, -5:].mean(1)):
            parts.append(np.stack([summary[:, j] - reg.predict(np.delete(summary, j, 1))
                                   for j, reg in enumerate(self.regs)], 1))
        parts.append(np.diff(X, axis=1).std(1))
        return np.concatenate(parts, 1)

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        means = X.mean(1)
        self.regs = [Ridge(alpha=1.0).fit(np.delete(means, j, 1), means[:, j]) for j in range(X.shape[2])]
        self.model = IsolationForest(n_estimators=300, random_state=self.seed, n_jobs=-1).fit(self._features(X))
        self.threshold = np.quantile(self.score(X), self.quantile)
        return self

    def score(self, X) -> np.ndarray:
        return -self.model.score_samples(self._features(X))  # higher = more anomalous

    def flag(self, X) -> np.ndarray:
        return self.score(X) > self.threshold


class AutoencoderDetector:
    name = "autoencoder"

    def __init__(self, quantile: float = 0.99, epochs: int = 30, seed: int = config.SEED):
        self.quantile, self.epochs, self.seed = quantile, epochs, seed

    def fit(self, X: np.ndarray) -> "AutoencoderDetector":
        torch.manual_seed(self.seed)
        d = X.shape[1] * X.shape[2]
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 24), nn.ReLU(),
                                 nn.Linear(24, 128), nn.ReLU(), nn.Linear(128, d))
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        Xt = torch.from_numpy(X)
        gen = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(Xt), generator=gen).split(256):
                opt.zero_grad()
                loss = nn.functional.mse_loss(self.net(Xt[idx]), Xt[idx].flatten(1))
                loss.backward()
                opt.step()
        self.threshold = np.quantile(self.score(X), self.quantile)
        return self

    def score(self, X) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            Xt = torch.from_numpy(np.asarray(X, np.float32))
            return ((self.net(Xt) - Xt.flatten(1)) ** 2).mean(1).numpy()

    def flag(self, X) -> np.ndarray:
        return self.score(X) > self.threshold
