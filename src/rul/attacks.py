"""False data injection (FDI) attacks on the test-set sensor streams.

Threat model: the attacker can rewrite the readings of a few sensors (1-3) in the
data stream that reaches the model, but cannot change the model. Attacks act on
the raw test frame (engineering units) over the last ``window`` cycles of each
engine - exactly the readings the model consumes - and push the readings in the
"healthier" direction (the sign of each sensor's correlation with RUL) so a
degrading engine appears to have more life left.

Attack strength is expressed in multiples of each sensor's training standard
deviation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import config, data, models

ATTACKS = ["bias", "drift", "replay", "noise", "fgsm"]


def sensor_profile(train: pd.DataFrame) -> pd.DataFrame:
    """Training std and 'healthier' direction for every sensor."""
    std = train[config.SENSOR_COLS].std().replace(0, 1e-8)
    corr = train[config.SENSOR_COLS].corrwith(train["RUL"]).fillna(0.0)
    return pd.DataFrame({"std": std, "direction": np.sign(corr).replace(0, 1.0)})


def apply(test: pd.DataFrame, kind: str, sensors: list[str], strength: float, profile: pd.DataFrame,
          window: int = config.WINDOW, seed: int = config.SEED) -> pd.DataFrame:
    """Return a tampered copy of the raw test frame (FGSM is handled by :func:`fgsm`)."""
    out = test.copy()
    rank_from_end = test.groupby("unit").cumcount(ascending=False).to_numpy()
    tail = rank_from_end < window
    ramp = 1.0 - rank_from_end / max(window - 1, 1)  # 0 at window start -> 1 at the last cycle
    rng = np.random.default_rng(seed)
    for s in sensors:
        std, direction = profile.loc[s, "std"], profile.loc[s, "direction"]
        col = out[s].to_numpy(float, copy=True)
        if kind == "bias":
            col[tail] += direction * strength * std
        elif kind == "drift":
            col[tail] += direction * strength * std * ramp[tail]
        elif kind == "noise":
            col[tail] += rng.normal(0.0, strength * std, tail.sum())
        elif kind == "replay":
            for unit, idx in test.groupby("unit").indices.items():
                idx = np.sort(idx)
                n = min(window, len(idx))
                col[idx[-n:]] = test[s].to_numpy(float)[idx[:n]]
        else:
            raise ValueError(f"unknown attack {kind!r}")
        out[s] = col
    return out


def fgsm(test: pd.DataFrame, sensors: list[str], strength: float, profile: pd.DataFrame,
         lstm: "models.LSTMModel", model_sensors: list[str], scaler: data.Scaler,
         window: int = config.WINDOW) -> pd.DataFrame:
    """Fast Gradient Sign Method against an LSTM, restricted to the attacked sensors.

    The perturbation maximises the predicted RUL (overestimation). It is computed in
    normalised space and mapped back to engineering units so any model (or the
    anomaly detector) can be evaluated on the same tampered data.
    """
    attack_idx = [model_sensors.index(s) for s in sensors if s in model_sensors]
    out = test.copy()
    if not attack_idx:
        return out
    X = torch.from_numpy(data.test_windows(test, model_sensors, scaler, window)).requires_grad_(True)
    lstm.net.eval()
    lstm.net(X).sum().backward()
    sign = torch.sign(X.grad).numpy()

    units = sorted(test["unit"].unique())
    for j in attack_idx:
        s = model_sensors[j]
        eps_raw = strength * profile.loc[s, "std"]
        col = out[s].to_numpy(float, copy=True)
        for k, unit in enumerate(units):
            idx = np.sort(test.groupby("unit").indices[unit])
            n = min(window, len(idx))
            col[idx[-n:]] += eps_raw * sign[k, -n:, j]
        out[s] = col
    return out


def poison_training(train: pd.DataFrame, sensors: list[str], fraction: float = 0.3,
                    seed: int = config.SEED) -> pd.DataFrame:
    """Data poisoning: shuffle the given sensors in time for a fraction of training engines.

    This erases their degradation trend in the poisoned engines, so the sensors look
    less informative to anyone (or any agent) analysing the training data.
    """
    out = train.copy()
    rng = np.random.default_rng(seed)
    units = train["unit"].unique()
    victims = rng.choice(units, size=int(round(len(units) * fraction)), replace=False)
    for unit in victims:
        idx = out.index[out["unit"] == unit]
        for s in sensors:
            out.loc[idx, s] = rng.permutation(out.loc[idx, s].to_numpy())
    return out


def surrogate_lstm(model_sensors: list[str], X_full: np.ndarray, y_full: np.ndarray) -> "models.LSTMModel":
    """Default LSTM used to craft transfer FGSM attacks against non-LSTM targets."""
    return models.build("lstm", {"epochs": 15}).fit(X_full, y_full)
