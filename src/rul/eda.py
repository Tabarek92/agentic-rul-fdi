"""Exploratory data analysis: sensor statistics and figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config


def sensor_statistics(train: pd.DataFrame) -> pd.DataFrame:
    """Per-sensor spread, correlation with RUL and average within-engine monotonicity."""
    rows = []
    for s in config.SENSOR_COLS:
        std = float(train[s].std())
        corr = float(train[s].corr(train["RUL"])) if std > 1e-8 else 0.0
        mono = []
        for _, g in train.groupby("unit"):
            d = np.diff(g[s].rolling(10, min_periods=1).mean().to_numpy())
            if len(d):
                mono.append(abs((d > 0).sum() - (d < 0).sum()) / len(d))
        rows.append({
            "sensor": s,
            "mean": float(train[s].mean()),
            "std": std,
            "relative_std": std / (abs(float(train[s].mean())) + 1e-8),
            "corr_with_rul": corr,
            "monotonicity": float(np.mean(mono)) if mono else 0.0,
        })
    df = pd.DataFrame(rows).set_index("sensor")
    df["near_constant"] = df["std"] < 0.01
    return df


def key_sensors(train: pd.DataFrame, k: int = 3) -> list[str]:
    """The k most RUL-correlated sensors: the most attractive targets for an attacker."""
    stats = sensor_statistics(train)
    return stats["corr_with_rul"].abs().sort_values(ascending=False).index[:k].tolist()


def make_figures(train: pd.DataFrame, out_dir=config.FIG_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = sensor_statistics(train)

    # Sensor trajectories against cycles for a handful of engines.
    fig, axes = plt.subplots(7, 3, figsize=(14, 18), sharex=True)
    units = train["unit"].unique()[:10]
    for ax, s in zip(axes.ravel(), config.SENSOR_COLS):
        for u in units:
            g = train[train["unit"] == u]
            ax.plot(g["cycle"], g[s], lw=0.8, alpha=0.7)
        flag = " (constant)" if stats.loc[s, "near_constant"] else ""
        ax.set_title(f"{s}{flag}  r={stats.loc[s, 'corr_with_rul']:+.2f}", fontsize=9)
    fig.supxlabel("cycle")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_sensor_trajectories.png", dpi=120)
    plt.close(fig)

    # Correlation heat map of informative sensors and RUL.
    cols = [s for s in config.SENSOR_COLS if not stats.loc[s, "near_constant"]] + ["RUL"]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(train[cols].corr(), cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 6}, ax=ax)
    ax.set_title("FD001 sensor / RUL correlation")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_correlation_heatmap.png", dpi=120)
    plt.close(fig)

    # RUL label construction.
    fig, ax = plt.subplots(figsize=(7, 4))
    g = train[train["unit"] == units[0]]
    ax.plot(g["cycle"], g["cycle"].max() - g["cycle"], "--", label="linear RUL")
    ax.plot(g["cycle"], g["RUL"], label=f"piecewise RUL (cap {config.RUL_CAP})")
    ax.set_xlabel("cycle")
    ax.set_ylabel("RUL")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "eda_rul_label.png", dpi=120)
    plt.close(fig)

    stats.to_csv(config.RESULTS_DIR / "sensor_statistics.csv")
