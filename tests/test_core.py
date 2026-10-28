import numpy as np
import pandas as pd
import pytest

from rul import attacks, config, data, metrics, models


def synthetic_frame(n_units=4, length=50, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        for c in range(1, length + 1):
            row = {"unit": u, "cycle": c, "setting_1": 0.0, "setting_2": 0.0, "setting_3": 100.0}
            for i, s in enumerate(config.SENSOR_COLS):
                row[s] = 10 + i + 0.05 * c * (1 if i % 2 else -1) + rng.normal(0, 0.1)
            rows.append(row)
    return data.add_rul(pd.DataFrame(rows))


def test_metrics():
    y = np.array([10.0, 20.0, 30.0])
    assert metrics.rmse(y, y) == 0
    assert metrics.mae(y, y + 2) == pytest.approx(2)
    # Late predictions are penalised more than early ones of the same size.
    assert metrics.nasa_score([50], [60]) > metrics.nasa_score([50], [40])
    assert metrics.overestimation_rate(y, [11, 19, 31]) == pytest.approx(2 / 3)


def test_rul_label_is_capped_and_decreasing():
    df = data.add_rul(pd.DataFrame({"unit": [1] * 200, "cycle": range(1, 201)}))
    assert df["RUL"].max() == config.RUL_CAP
    assert df["RUL"].iloc[-1] == 0
    assert (np.diff(df["RUL"]) <= 0).all()


def test_windows_shapes_and_padding():
    df = synthetic_frame(n_units=2, length=20)
    X, y, units = data.make_windows(df, ["s2", "s3"], window=30, last_only=True)
    assert X.shape == (2, 30, 2)
    assert y.tolist() == [0.0, 0.0]


@pytest.mark.parametrize("model_type", ["random_forest", "xgboost", "lstm"])
def test_models_fit_predict(model_type):
    rng = np.random.default_rng(0)
    X = rng.random((80, 30, 4)).astype(np.float32)
    y = (X[:, -1, 0] * 100).astype(np.float32)
    params = {"n_estimators": 50, "epochs": 2} if model_type != "lstm" else {"epochs": 2, "hidden_size": 16}
    m = models.build(model_type, params).fit(X, y, X, y)
    pred = m.predict(X)
    assert pred.shape == (80,) and (pred >= 0).all()


def test_clip_params_clamps_to_search_space():
    p = models.clip_params("xgboost", {"max_depth": 99, "learning_rate": -1, "unknown": 3})
    assert p["max_depth"] == 10 and p["learning_rate"] == 0.01 and "unknown" not in p


def test_attacks_only_touch_target_sensors_in_tail():
    train = synthetic_frame()
    test = train.drop(columns="RUL")
    profile = attacks.sensor_profile(train)
    for kind in ["bias", "drift", "noise", "replay"]:
        out = attacks.apply(test, kind, ["s2"], 2.0, profile, window=10)
        changed = (out[config.SENSOR_COLS] != test[config.SENSOR_COLS]).any()
        assert changed.index[changed].tolist() == ["s2"], kind
        tail = test.groupby("unit").cumcount(ascending=False) < 10
        assert (out.loc[~tail, "s2"] == test.loc[~tail, "s2"]).all(), kind


def test_bias_pushes_towards_healthier():
    train = synthetic_frame()
    test = train.drop(columns="RUL")
    profile = attacks.sensor_profile(train)
    out = attacks.apply(test, "bias", ["s2"], 1.0, profile, window=10)
    shift = (out["s2"] - test["s2"]).iloc[-1]
    assert np.sign(shift) == profile.loc["s2", "direction"]


def test_poisoning_preserves_values_per_engine():
    train = synthetic_frame()
    poisoned = attacks.poison_training(train, ["s2"], fraction=0.5)
    for u, g in train.groupby("unit"):
        assert sorted(g["s2"]) == sorted(poisoned.loc[g.index, "s2"])
