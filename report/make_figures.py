"""Figures for the written report (report/figures/*.png), built from results/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rul import config, data

OUT = Path(__file__).parent / "figures"
RUNS = config.RESULTS_DIR / "runs"
ACCENT, GREY, DARK = "#D4881E", "#7A8794", "#1B2733"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9AA5B1", "axes.titleweight": "bold", "axes.titlesize": 11})


def _runs(prefix):
    return [json.loads(p.read_text()) for p in sorted(RUNS.glob(f"{prefix}_run*.json"))]


def fig_eda():
    train = data.add_rul(data.raw()[0], cap=10_000)
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    units = sorted(train["unit"].unique())[:12]
    for ax, s in zip(axes[:2], ["s11", "s4"]):
        for u in units:
            g = train[train["unit"] == u]
            ax.plot(-g["RUL"], g[s], color=GREY, lw=0.8, alpha=0.7)
        ax.set_title(f"Sensor {s}, 12 training engines")
        ax.set_xlabel("cycles before failure")
    g = train[train["unit"] == units[0]]
    ax = axes[2]
    ax.plot(g["cycle"], g["RUL"], color=GREY, lw=1, ls="--", label="true remaining cycles")
    ax.plot(g["cycle"], np.minimum(g["RUL"], config.RUL_CAP), color=ACCENT, lw=2, label=f"label, capped at {config.RUL_CAP}")
    ax.set_title("RUL label for engine 1")
    ax.set_xlabel("cycle")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_eda.png", dpi=200)
    plt.close(fig)


def fig_h1():
    base = json.loads((RUNS / "baseline.json").read_text())
    rows = [("C: tuning agent (XGBoost)", [r["test"]["rmse"] for r in _runs("agentic_C")]),
            ("B: feature agent (XGBoost)", [r["test"]["rmse"] for r in _runs("agentic_B")]),
            ("Optuna, XGBoost only", [base["per_model"]["xgboost"]["test"]["rmse"]]),
            ("A: model agent (RF)", [r["test"]["rmse"] for r in _runs("agentic_A")]),
            ("D: agent team (mixed)", [r["test"]["rmse"] for r in _runs("agentic_D")]),
            ("Optuna, all models (LSTM)", [base["test"]["rmse"]])]
    fig, ax = plt.subplots(figsize=(7, 2.9))
    for i, (name, vals) in enumerate(rows):
        y = len(rows) - 1 - i
        m, s = np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0
        c = ACCENT if i == 0 else GREY
        ax.errorbar(m, y, xerr=s, fmt="o", color=c, ms=8, capsize=3, lw=1.5)
        ax.scatter(vals, [y] * len(vals), s=12, color=DARK, alpha=0.5, zorder=3) if len(vals) > 1 else None
        ax.text(14.15, y, f"{m:.2f}", va="center", fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(11, 14.1)
    ax.set_xlabel("test RMSE (cycles), lower is better")
    ax.grid(axis="x", color="#E3E7EA")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_h1.png", dpi=200)
    plt.close(fig)


NAMES = {"baseline": "Baseline (LSTM)", "agentic_A": "A (RF)", "agentic_B": "B (XGBoost)",
         "agentic_C": "C (XGBoost)", "agentic_D": "D (mixed)"}


def _attacks():
    a = pd.read_csv(config.RESULTS_DIR / "attack_results.csv")
    a["pipeline"] = a["pipeline"].str.replace(r"_run\d+$", "", regex=True)
    return a.groupby(["pipeline", "attack", "n_sensors", "strength"], as_index=False)[
        ["rmse", "overestimation_rate"]].mean()


def fig_attacks():
    a = _attacks()
    kinds = ["none", "bias", "drift", "fgsm", "noise", "replay"]
    labels = ["Clean", "Bias", "Drift", "FGSM", "Noise", "Replay"]
    sub = a[(a["attack"] == "none") | ((a["n_sensors"] == 3) & ((a["strength"] == 3) | (a["attack"] == "replay")))]
    pipes = ["baseline", "agentic_A", "agentic_B", "agentic_C"]
    colors = [ACCENT, "#5E6B78", "#9AA5B1", "#C9D0D6"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    w = 0.2
    for ax, metric, title in zip(axes, ["rmse", "overestimation_rate"],
                                 ["Test RMSE (cycles)", "Overestimation rate (share of engines)"]):
        for j, (p, c) in enumerate(zip(pipes, colors)):
            vals = [sub[(sub["pipeline"] == p) & (sub["attack"] == k)][metric].iloc[0] for k in kinds]
            ax.bar(np.arange(len(kinds)) + (j - 1.5) * w, vals, w, color=c, label=NAMES[p])
        ax.set_xticks(range(len(kinds)), labels)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#E3E7EA")
        ax.set_axisbelow(True)
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("Attacks on 3 key sensors at 3 standard deviations", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_attacks.png", dpi=200)
    plt.close(fig)


def fig_strength():
    a = _attacks()
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    pipes = ["baseline", "agentic_A", "agentic_C", "agentic_D"]
    colors = [ACCENT, "#5E6B78", "#9AA5B1", DARK]
    for ax, kind in zip(axes, ["drift", "fgsm"]):
        for p, c in zip(pipes, colors):
            clean = a[(a["pipeline"] == p) & (a["attack"] == "none")]["rmse"].iloc[0]
            g = a[(a["pipeline"] == p) & (a["attack"] == kind) & (a["n_sensors"] == 3)].sort_values("strength")
            ax.plot([0] + g["strength"].tolist(), [clean] + g["rmse"].tolist(), marker="o", ms=4, color=c,
                    lw=2 if p == "baseline" else 1.3, label=NAMES[p])
        ax.set_title(f"{kind.upper() if kind == 'fgsm' else kind.capitalize()} on 3 sensors", loc="left")
        ax.set_xlabel("attack strength (× sensor std)")
        ax.grid(color="#E3E7EA")
    axes[0].set_ylabel("test RMSE (cycles)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_strength.png", dpi=200)
    plt.close(fig)


def fig_detection():
    d = pd.read_csv(config.RESULTS_DIR / "detection_results.csv")
    d = d[d["n_sensors"] == 3].groupby(["detector", "attack", "strength"], as_index=False)["detection_rate"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
    colors = {"bias": ACCENT, "drift": DARK, "fgsm": "#5E6B78", "noise": "#9AA5B1", "replay": "#C77B7B"}
    for ax, (det, title) in zip(axes, [("isolation_forest", "Isolation Forest"), ("autoencoder", "Autoencoder")]):
        for kind, g in d[d["detector"] == det].groupby("attack"):
            g = g.sort_values("strength")
            if kind == "replay":
                ax.axhline(g["detection_rate"].iloc[0], color=colors[kind], ls="--", lw=1.2, label="replay")
            else:
                ax.plot(g["strength"], g["detection_rate"], marker="o", ms=4, color=colors[kind], label=kind)
        ax.set_title(f"{title} (3 sensors attacked)", loc="left")
        ax.set_xlabel("attack strength (× sensor std)")
        ax.set_ylim(0, 1.05)
        ax.grid(color="#E3E7EA")
    axes[0].set_ylabel("share of engines flagged")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_detection.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_eda, fig_h1, fig_attacks, fig_strength, fig_detection):
        f()
    print("figures written to", OUT)
