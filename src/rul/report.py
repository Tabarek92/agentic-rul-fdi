"""Aggregate results into tables and figures."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

RUNS_DIR = config.RESULTS_DIR / "runs"


def load_runs() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob("*.json"))]


def summary_table(runs: list[dict]) -> pd.DataFrame:
    """Mean ± std of test metrics and cost per pipeline (agentic runs are repeated)."""
    rows = []
    for r in runs:
        rows.append({"pipeline": r["pipeline"] + ("_injected" if r.get("prompt_injection") else "")
                     + ("_poisoned" if r.get("poisoned") else ""),
                     "model_type": r["model_type"], "n_sensors": len(r["sensors"]),
                     "val_rmse": r["val"]["rmse"], **{f"test_{k}": v for k, v in r["test"].items()},
                     "training_runs": r["training_runs"], "wall_clock_s": r["wall_clock_seconds"],
                     "llm_calls": r.get("llm_usage", {}).get("llm_calls", 0),
                     "llm_tokens": r.get("llm_usage", {}).get("input_tokens", 0)
                     + r.get("llm_usage", {}).get("output_tokens", 0)})
    df = pd.DataFrame(rows)
    num = df.select_dtypes("number").columns
    agg = df.groupby("pipeline")[list(num)].agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    for col in num:
        m, s = agg[(col, "mean")], agg[(col, "std")].fillna(0)
        out[col] = [f"{a:.2f} ± {b:.2f}" if b else f"{a:.2f}" for a, b in zip(m, s)]
    out["runs"] = df.groupby("pipeline").size()
    out["models_chosen"] = df.groupby("pipeline")["model_type"].agg(lambda x: ", ".join(sorted(set(x))))
    return out


def plot_predictions(runs: list[dict], out_dir=config.FIG_DIR) -> None:
    from . import data

    y = np.minimum(data.raw()[2], config.RUL_CAP)
    firsts = {}
    for r in runs:
        firsts.setdefault(r["pipeline"], r)
    n = len(firsts)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 8), squeeze=False)
    for i, (name, r) in enumerate(firsts.items()):
        pred = np.asarray(r["test_predictions"])
        ax = axes[0, i]
        ax.scatter(y, pred, s=12, alpha=0.7)
        ax.plot([0, config.RUL_CAP], [0, config.RUL_CAP], "k--", lw=1)
        ax.set_title(f"{name}\n{r['model_type']}  RMSE {r['test']['rmse']:.1f}", fontsize=9)
        ax.set_xlabel("true RUL")
        ax.set_ylabel("predicted RUL")
        axes[1, i].hist(pred - y, bins=25, alpha=0.8)
        axes[1, i].axvline(0, color="k", lw=1)
        axes[1, i].set_xlabel("error (pred - true)")
    fig.tight_layout()
    fig.savefig(out_dir / "predictions_and_errors.png", dpi=120)
    plt.close(fig)


def plot_comparison(runs: list[dict], out_dir=config.FIG_DIR) -> None:
    df = pd.DataFrame([{"pipeline": r["pipeline"], "rmse": r["test"]["rmse"], "nasa": r["test"]["nasa_score"]}
                       for r in runs if not r.get("prompt_injection") and not r.get("poisoned")])
    g = df.groupby("pipeline").agg(["mean", "std"]).fillna(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col in zip(axes, ["rmse", "nasa"]):
        ax.bar(g.index, g[(col, "mean")], yerr=g[(col, "std")], capsize=4)
        ax.set_title(f"Test {col.upper()} (mean ± std)")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_dir / "pipeline_comparison.png", dpi=120)
    plt.close(fig)


def plot_attacks(attack_df: pd.DataFrame, det_df: pd.DataFrame, out_dir=config.FIG_DIR) -> None:
    kinds = [k for k in attack_df["attack"].unique() if k not in ("none", "replay")]
    n_max = attack_df["n_sensors"].max()
    sub = attack_df[attack_df["n_sensors"] == n_max]
    for metric in ["rmse", "overestimation_rate"]:
        fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 3.8), sharey=True, squeeze=False)
        for ax, kind in zip(axes[0], kinds):
            for name, g in sub[sub["attack"] == kind].groupby("pipeline"):
                clean = attack_df[(attack_df["pipeline"] == name) & (attack_df["attack"] == "none")][metric].iloc[0]
                g = g.sort_values("strength")
                ax.plot([0] + g["strength"].tolist(), [clean] + g[metric].tolist(), marker="o", label=name)
            ax.set_title(f"{kind} ({n_max} sensors)")
            ax.set_xlabel("attack strength (× sensor std)")
        axes[0, 0].set_ylabel(metric)
        axes[0, -1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / f"attack_{metric}.png", dpi=120)
        plt.close(fig)

    d = det_df[det_df["n_sensors"] == n_max].groupby(["detector", "attack", "strength"])["detection_rate"].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (det, g) in zip(axes, d.groupby("detector")):
        for kind, gg in g.groupby("attack"):
            ax.plot(gg["strength"], gg["detection_rate"], marker="o", label=kind)
        ax.set_title(f"{det} detection rate ({n_max} sensors)")
        ax.set_xlabel("attack strength (× sensor std)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("share of test engines flagged")
    fig.tight_layout()
    fig.savefig(out_dir / "detection_rate.png", dpi=120)
    plt.close(fig)


def _attack_matrix(a: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Test RMSE (and overestimation rate) per pipeline for each attack at full strength."""
    n = a["n_sensors"].max()
    out = pd.DataFrame({"clean": [f"{r:.1f} ({o:.2f})" for r, o in zip(clean["rmse"], clean["overestimation_rate"])]},
                       index=clean.index)
    for kind in [k for k in a["attack"].unique() if k != "none"]:
        sub = a[(a["attack"] == kind) & (a["n_sensors"] == n)]
        sub = sub[sub["strength"] == sub["strength"].max()].set_index("pipeline")
        out[kind] = [f"{r:.1f} ({o:.2f})" for r, o in zip(sub.loc[out.index, "rmse"],
                                                         sub.loc[out.index, "overestimation_rate"])]
    out.columns.name = "RMSE (overest. rate)"
    return out


def build() -> str:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    if not runs:
        raise SystemExit("No runs found in results/runs - run the baseline and/or agents first.")
    table = summary_table(runs)
    plot_predictions([r for r in runs if not r.get("prompt_injection") and not r.get("poisoned")])
    plot_comparison(runs)
    lines = ["# Results summary", "", "## Pipelines (test set, FD001)", "", table.to_markdown(), ""]
    attack_csv, det_csv = config.RESULTS_DIR / "attack_results.csv", config.RESULTS_DIR / "detection_results.csv"
    if attack_csv.exists() and det_csv.exists():
        a, d = pd.read_csv(attack_csv), pd.read_csv(det_csv)
        plot_attacks(a, d)
        # Repeated agent runs (…_run0, _run1, …) are averaged into one row per pipeline.
        a["pipeline"] = a["pipeline"].str.replace(r"_run\d+$", "", regex=True)
        a = a.groupby(["pipeline", "attack", "n_sensors", "strength"], as_index=False)[
            ["rmse", "delta_rmse", "overestimation_rate"]].mean()
        clean = a[a["attack"] == "none"].set_index("pipeline")[["rmse", "overestimation_rate"]]
        lines += ["## Clean vs. attacked (3 sensors, strength 3; replay has no strength)", "",
                  _attack_matrix(a, clean).to_markdown(), ""]
        worst = a[a["attack"] != "none"].sort_values("delta_rmse", ascending=False).groupby("pipeline").head(3)
        lines += ["## Most damaging attacks per pipeline", "",
                  worst[["pipeline", "attack", "n_sensors", "strength", "rmse", "delta_rmse",
                         "overestimation_rate"]].round(3).to_markdown(index=False), ""]
        det = d.groupby(["detector", "attack"]).agg(detection_rate=("detection_rate", "mean"),
                                                    false_alarm=("false_alarm_rate_clean", "first"),
                                                    rmse_attacked=("rmse_attacked", "mean"),
                                                    rmse_accepted=("rmse_accepted", "mean")).round(3)
        lines += ["## Detection (averaged over strengths, sensors and pipelines)", "", det.to_markdown(), ""]
    text = "\n".join(lines)
    (config.RESULTS_DIR / "summary.md").write_text(text, encoding="utf-8")
    return text
