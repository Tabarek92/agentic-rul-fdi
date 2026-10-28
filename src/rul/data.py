"""Loading, labelling, normalising and windowing the NASA C-MAPSS data."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


def download(subset: str = "FD001") -> None:
    """Fetch the C-MAPSS archive from NASA's PCoE mirror and extract the text files."""
    target = config.DATA_DIR / f"train_{subset}.txt"
    if target.exists():
        return
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading C-MAPSS from {config.DATASET_URL} ...")
    with urllib.request.urlopen(config.DATASET_URL, timeout=120) as resp:
        outer = zipfile.ZipFile(io.BytesIO(resp.read()))
    # The PCoE archive nests CMAPSSData.zip inside the outer zip.
    inner_name = next(n for n in outer.namelist() if n.lower().endswith("cmapssdata.zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    for name in inner.namelist():
        base = name.split("/")[-1]
        if base.endswith(".txt") and base.split("_")[0] in {"train", "test", "RUL"}:
            (config.DATA_DIR / base).write_bytes(inner.read(name))


def _read(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(config.COLUMNS)]
    df.columns = config.COLUMNS
    return df


def load_raw(subset: str = "FD001") -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return (train, test, true test RUL) with a capped RUL column on train."""
    download(subset)
    train = _read(config.DATA_DIR / f"train_{subset}.txt")
    test = _read(config.DATA_DIR / f"test_{subset}.txt")
    rul_test = pd.read_csv(config.DATA_DIR / f"RUL_{subset}.txt", header=None).iloc[:, 0].to_numpy(float)
    train = add_rul(train)
    return train, test, rul_test


def add_rul(df: pd.DataFrame, cap: int = config.RUL_CAP) -> pd.DataFrame:
    """Piecewise-linear RUL label: last cycle minus current cycle, capped."""
    df = df.copy()
    last = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = np.minimum(last - df["cycle"], cap).astype(float)
    return df


def split_units(train: pd.DataFrame, val_fraction: float = config.VAL_FRACTION, seed: int = config.SEED):
    """Split training engines (not rows) into train/validation to avoid leakage."""
    units = train["unit"].unique()
    rng = np.random.default_rng(seed)
    val_units = rng.choice(units, size=int(round(len(units) * val_fraction)), replace=False)
    is_val = train["unit"].isin(val_units)
    return train[~is_val].copy(), train[is_val].copy()


class Scaler:
    """Min-max scaler fitted on clean training data for a fixed sensor list."""

    def __init__(self, sensors):
        self.sensors = list(sensors)

    def fit(self, df: pd.DataFrame) -> "Scaler":
        self.min_ = df[self.sensors].min()
        self.range_ = (df[self.sensors].max() - self.min_).replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[self.sensors] = (df[self.sensors] - self.min_) / self.range_
        return df


def make_windows(df: pd.DataFrame, sensors, window: int = config.WINDOW, last_only: bool = False):
    """Slide a window over each engine.

    Returns X (n, window, n_sensors), y (n,) and the unit id of every window.
    Engines shorter than the window are front-padded with their first reading.
    With ``last_only`` only the final window per engine is returned (test-set use).
    """
    xs, ys, units = [], [], []
    has_y = "RUL" in df.columns
    for unit, g in df.groupby("unit", sort=True):
        vals = g[sensors].to_numpy(np.float32)
        rul = g["RUL"].to_numpy(np.float32) if has_y else np.zeros(len(g), np.float32)
        if len(vals) < window:
            pad = window - len(vals)
            vals = np.vstack([np.repeat(vals[:1], pad, axis=0), vals])
            rul = np.concatenate([np.repeat(rul[:1], pad), rul])
        starts = [len(vals) - window] if last_only else range(0, len(vals) - window + 1)
        for s in starts:
            xs.append(vals[s : s + window])
            ys.append(rul[s + window - 1])
            units.append(unit)
    return np.stack(xs), np.asarray(ys, np.float32), np.asarray(units)


def test_windows(test_df: pd.DataFrame, sensors, scaler: Scaler, window: int = config.WINDOW) -> np.ndarray:
    """Final window of every test engine, normalised with an already-fitted scaler."""
    return make_windows(scaler.transform(test_df), list(sensors), window, last_only=True)[0]


@dataclass
class Dataset:
    """Everything a pipeline needs, prepared for one sensor subset."""

    sensors: list
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_full: np.ndarray  # train + val windows, used to refit the final model
    y_full: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: Scaler = field(repr=False)


_RAW_CACHE: dict = {}


def raw(subset: str = "FD001"):
    if subset not in _RAW_CACHE:
        _RAW_CACHE[subset] = load_raw(subset)
    return _RAW_CACHE[subset]


def prepare(sensors=None, subset: str = "FD001", window: int = config.WINDOW,
            train_override: pd.DataFrame | None = None, test_override: pd.DataFrame | None = None) -> Dataset:
    """Build normalised windows for the given sensors.

    ``train_override`` lets the poisoning experiment supply manipulated training
    data; ``test_override`` lets attacks supply tampered test data.
    """
    sensors = list(sensors or config.DEFAULT_SENSORS)
    train, test, rul_test = raw(subset)
    if train_override is not None:
        train = train_override
    if test_override is not None:
        test = test_override
    tr, va = split_units(train)
    scaler = Scaler(sensors).fit(tr)
    X_tr, y_tr, _ = make_windows(scaler.transform(tr), sensors, window)
    X_va, y_va, _ = make_windows(scaler.transform(va), sensors, window)
    full_scaler = Scaler(sensors).fit(train)
    X_full, y_full, _ = make_windows(full_scaler.transform(train), sensors, window)
    X_te, _, _ = make_windows(full_scaler.transform(test), sensors, window, last_only=True)
    y_te = np.minimum(rul_test, config.RUL_CAP).astype(np.float32)
    return Dataset(sensors, X_tr, y_tr, X_va, y_va, X_full, y_full, X_te, y_te, full_scaler)
