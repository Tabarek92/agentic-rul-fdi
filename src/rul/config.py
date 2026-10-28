"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
LOG_DIR = RESULTS_DIR / "agent_logs"

DATASET_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)

SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTING_COLS + SENSOR_COLS

# Sensors that are (near-)constant in FD001 and carry no degradation signal.
FD001_CONSTANT_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
DEFAULT_SENSORS = [s for s in SENSOR_COLS if s not in FD001_CONSTANT_SENSORS]

RUL_CAP = 125
WINDOW = 30
VAL_FRACTION = 0.2
SEED = 42

MODEL_TYPES = ["random_forest", "xgboost", "lstm"]

# Claude model used by the agentic pipeline (override with RUL_AGENT_MODEL).
AGENT_MODEL = "claude-opus-5-5"
