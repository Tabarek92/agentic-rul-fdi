"""Shared training/evaluation primitives used by both the baseline and the agents."""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from . import config, data, metrics, models

_DATASETS: dict = {}
_TRAIN_OVERRIDE = None


def set_train_override(train_df) -> None:
    """Swap in manipulated training data (data-poisoning experiment); None restores clean data."""
    global _TRAIN_OVERRIDE
    _TRAIN_OVERRIDE = train_df
    _DATASETS.clear()


def training_frame():
    """The training data every pipeline sees (clean unless poisoned)."""
    return _TRAIN_OVERRIDE if _TRAIN_OVERRIDE is not None else data.raw()[0]


def dataset(sensors=None) -> data.Dataset:
    key = tuple(sensors or config.DEFAULT_SENSORS)
    if key not in _DATASETS:
        _DATASETS[key] = data.prepare(list(key), train_override=_TRAIN_OVERRIDE)
    return _DATASETS[key]


def train_eval(model_type: str, sensors=None, params=None, seed: int = config.SEED) -> dict:
    """One 'training run': fit on the train split, score on the validation split.

    The test set is never touched here, so searches and agents cannot leak it.
    """
    ds = dataset(sensors)
    start = time.perf_counter()
    model = models.build(model_type, params, seed).fit(ds.X_train, ds.y_train, ds.X_val, ds.y_val)
    val = metrics.evaluate(ds.y_val, model.predict(ds.X_val))
    return {
        "model_type": model_type,
        "sensors": list(ds.sensors),
        "params": models.refit_params(model_type, model),
        "val": val,
        "seconds": round(time.perf_counter() - start, 2),
    }


def final_evaluation(model_type: str, sensors, params, seed: int = config.SEED):
    """Refit the chosen configuration on all training engines and score the held-out test set."""
    ds = dataset(sensors)
    model = models.build(model_type, params, seed).fit(ds.X_full, ds.y_full)
    pred = model.predict(ds.X_test)
    return model, pred, metrics.evaluate(ds.y_test, pred)


def save_result(out_dir: Path, name: str, payload: dict, model=None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=_json_default))
    if model is not None:
        with open(out_dir / f"{name}.pkl", "wb") as fh:
            pickle.dump({"model": model, "model_type": payload["model_type"], "sensors": payload["sensors"]}, fh)
    return path


def load_model(path: Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))
