"""Conventional pipeline: EDA-selected sensors + Optuna TPE search per model."""
from __future__ import annotations

import time

import optuna

from . import config, models, pipeline


def _suggest(trial: optuna.Trial, space: dict) -> dict:
    params = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "int":
            params[name] = trial.suggest_int(name, spec[1], spec[2])
        elif kind == "float":
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=len(spec) > 3 and spec[3])
        else:
            params[name] = trial.suggest_categorical(name, spec[1])
    return params


def search(model_type: str, n_trials: int, sensors=None, seed: int = config.SEED) -> list[dict]:
    """Run ``n_trials`` training runs with Optuna's TPE sampler; return every trial record."""
    records = []

    def objective(trial):
        rec = pipeline.train_eval(model_type, sensors, _suggest(trial, models.SEARCH_SPACES[model_type]), seed)
        records.append(rec)
        return rec["val"]["rmse"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    # Trial 0 is the default configuration so the search can only improve on it.
    study.enqueue_trial(models.DEFAULT_PARAMS[model_type])
    study.optimize(objective, n_trials=n_trials)
    return records


def run(n_trials: int = 20, model_types=config.MODEL_TYPES, sensors=None, seed: int = config.SEED) -> dict:
    """Search every model type with the same budget, pick the best on validation, test it."""
    start = time.perf_counter()
    per_model, all_records = {}, []
    for mt in model_types:
        recs = search(mt, n_trials, sensors, seed)
        all_records += recs
        best = min(recs, key=lambda r: r["val"]["rmse"])
        _, _, test = pipeline.final_evaluation(mt, best["sensors"], best["params"], seed)
        per_model[mt] = {"best": best, "test": test}
        print(f"[baseline] {mt:13s} val RMSE {best['val']['rmse']:.2f}  test RMSE {test['rmse']:.2f}")
    best = min(all_records, key=lambda r: r["val"]["rmse"])
    model, pred, test = pipeline.final_evaluation(best["model_type"], best["sensors"], best["params"], seed)
    return {
        "pipeline": "baseline",
        "model_type": best["model_type"],
        "sensors": best["sensors"],
        "params": best["params"],
        "val": best["val"],
        "test": test,
        "test_predictions": pred,
        "training_runs": len(all_records),
        "wall_clock_seconds": round(time.perf_counter() - start, 1),
        "per_model": per_model,
        "trials": all_records,
        "_model": model,
    }
