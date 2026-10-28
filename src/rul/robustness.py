"""Evaluate trained pipelines under FDI attacks and measure detector performance."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import attacks, config, data, eda, metrics, pipeline
from .detection import AutoencoderDetector, IsolationForestDetector


def evaluate(targets: dict, strengths=(0.5, 1.0, 2.0, 3.0), n_sensors=(1, 2, 3)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attack every target model and run both detectors on every attacked test set.

    ``targets`` maps a pipeline name to the dict stored in its ``.pkl`` file
    (``model``, ``model_type``, ``sensors``). Returns (attack_results, detection_results).
    """
    train, test, _ = data.raw()
    profile = attacks.sensor_profile(train)
    key = eda.key_sensors(train, max(n_sensors))
    print(f"[attacks] key sensors targeted: {key}")

    det_ds = pipeline.dataset(config.DEFAULT_SENSORS)
    detectors = [IsolationForestDetector().fit(det_ds.X_full), AutoencoderDetector().fit(det_ds.X_full)]
    X_clean_det = det_ds.X_test
    false_alarm = {d.name: float(d.flag(X_clean_det).mean()) for d in detectors}

    prepared, surrogates = {}, {}
    for name, obj in targets.items():
        ds = pipeline.dataset(obj["sensors"])
        if obj["model_type"] == "lstm":
            lstm = obj["model"]
        else:
            skey = tuple(ds.sensors)
            if skey not in surrogates:
                surrogates[skey] = attacks.surrogate_lstm(ds.sensors, ds.X_full, ds.y_full)
            lstm = surrogates[skey]
        clean_pred = obj["model"].predict(ds.X_test)
        prepared[name] = (obj, ds, lstm, metrics.evaluate(ds.y_test, clean_pred))

    rows, det_rows = [], []
    for name, (_, ds, _, clean) in prepared.items():
        rows.append({"pipeline": name, "attack": "none", "n_sensors": 0, "strength": 0.0, **clean})

    for kind in attacks.ATTACKS:
        for n in n_sensors:
            targeted = key[:n]
            for strength in ([1.0] if kind == "replay" else strengths):
                shared = None if kind == "fgsm" else attacks.apply(test, kind, targeted, strength, profile)
                for name, (obj, ds, lstm, clean) in prepared.items():
                    frame = shared if shared is not None else attacks.fgsm(
                        test, targeted, strength, profile, lstm, list(ds.sensors), ds.scaler)
                    pred = obj["model"].predict(data.test_windows(frame, ds.sensors, ds.scaler))
                    m = metrics.evaluate(ds.y_test, pred)
                    rows.append({"pipeline": name, "attack": kind, "n_sensors": n, "strength": strength, **m,
                                 "delta_rmse": m["rmse"] - clean["rmse"],
                                 "delta_overestimation": m["overestimation_rate"] - clean["overestimation_rate"]})

                    X_det = data.test_windows(frame, config.DEFAULT_SENSORS, det_ds.scaler)
                    for d in detectors:
                        flags = d.flag(X_det)
                        acc = ~flags
                        det_rows.append({
                            "pipeline": name, "detector": d.name, "attack": kind, "n_sensors": n,
                            "strength": strength, "detection_rate": float(flags.mean()),
                            "false_alarm_rate_clean": false_alarm[d.name],
                            "rmse_attacked": m["rmse"],
                            "rmse_accepted": metrics.rmse(ds.y_test[acc], pred[acc]) if acc.any() else np.nan,
                            "overestimation_accepted": metrics.overestimation_rate(ds.y_test[acc], pred[acc]) if acc.any() else np.nan,
                            "rmse_clean": clean["rmse"], "coverage": float(acc.mean()),
                        })
                print(f"[attacks] {kind:6s} n={n} strength={strength}")
    return pd.DataFrame(rows), pd.DataFrame(det_rows)
