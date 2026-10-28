# Agentic AI vs. Conventional ML for Turbofan RUL Prediction under False Data Injection

CS 5821 Machine Learning project: Samiha, Eman, Tabarek.

The project asks two questions about Remaining Useful Life (RUL) prediction on the NASA C-MAPSS FD001 turbofan dataset:

1. **H1.** Can an agentic AI pipeline (LLM agents doing feature selection, model selection and hyperparameter tuning through tools) match or beat a conventionally tuned pipeline when both get the same number of training runs?
2. **H2.** How much do small false data injection (FDI) attacks on a few key sensors increase RUL overestimation, do the two pipelines differ in robustness, and can an unsupervised detector catch the tampering?

## Repository layout

```
src/rul/
  config.py      paths and constants (RUL cap 125, window 30, constant sensors, Claude model)
  data.py        download, piecewise-linear RUL labels, engine-level train/val split, min-max scaling, windows
  eda.py         sensor statistics (spread, RUL correlation, monotonicity) and EDA figures
  models.py      Random Forest, XGBoost (on window summary features) and an LSTM (PyTorch); shared search spaces
  metrics.py     RMSE, MAE, NASA asymmetric score, overestimation rate
  pipeline.py    one "training run" = fit on train split, score on validation; final refit + test evaluation
  baseline.py    conventional pipeline: EDA sensors + Optuna TPE search, same budget per model
  agents.py      agentic pipeline: Claude tool-use agents, strategies A-D, decision logs
  attacks.py     bias, drift, replay, noise and FGSM attacks; training-data poisoning
  detection.py   Isolation Forest and autoencoder detectors trained on clean windows
  robustness.py  attack sweep + detection/recovery evaluation
  report.py      summary tables (mean ± std) and figures
  cli.py         python -m rul <eda|baseline|agents|attacks|report>
tests/           unit tests; the agent loop is tested with a scripted fake client (no API calls)
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

The FD001 files are downloaded automatically from NASA's PCoE data mirror into `data/` on first use.

The agentic pipeline calls the Claude API. Set `ANTHROPIC_API_KEY` before running `python -m rul agents`. The default model is `claude-opus-5-5`; override it with `--model` or the `RUL_AGENT_MODEL` environment variable.

## Running the study

```bash
python -m rul eda                                   # figures + sensor statistics -> results/
python -m rul baseline --trials 20                  # Optuna, 20 runs per model type
python -m rul agents --strategy A B C --runs 3 --budget 20
python -m rul agents --strategy D --runs 3 --budget 30   # optional collaborative strategy
python -m rul attacks                               # FDI sweep + detectors on every saved pipeline
python -m rul report                                # results/summary.md and figures
```

Optional extension (attacks on the agentic pipeline itself):

```bash
python -m rul agents --strategy B --runs 3 --inject       # indirect prompt injection in the dataset notes
python -m rul agents --strategy B --runs 3 --poison 0.3   # 30% of training engines poisoned
python -m rul baseline --poison 0.3                       # same poisoning against the conventional pipeline
```

## Method

**Data.** FD001 (100 training and 100 test engines, one operating condition, one fault mode). Labels use the piecewise-linear RUL capped at 125 cycles. Sensors s1, s5, s6, s10, s16, s18 and s19 are near-constant and dropped by default, leaving 14 sensors. Training engines (not rows) are split 80/20 into train and validation, so no engine appears in both. Inputs are 30-cycle windows. The test set uses the last window of each engine and is touched only once, by the final evaluation.

**Models.** The LSTM reads the raw window. Random Forest and XGBoost read per-sensor summaries of the window (last value, mean, std, min, max, slope). The final configuration of every pipeline is refit on all training engines before it is tested; the LSTM keeps the best validation epoch found during the search.

**Conventional pipeline.** Optuna TPE with the same search spaces the agents use, `--trials` runs per model type (trial 0 is the default configuration). The model with the best validation RMSE is selected.

**Agentic pipeline.** An agent is Claude plus tools (`get_dataset_summary`, `get_sensor_statistics`, `get_search_space`, `train_and_evaluate`, `get_run_history`, `submit_final_choice`) in a manual tool-use loop on the Anthropic Messages API with adaptive thinking. The proposal suggested LangGraph as one option; a direct loop on the official SDK keeps the dependency surface small and makes every decision easy to log. Every `train_and_evaluate` call spends one run from a fixed budget, and the agent can only see training and validation data.

| Strategy | Agent decides | Fixed |
|---|---|---|
| A, model selection | RF / XGBoost / LSTM | EDA sensors, default hyperparameters |
| B, feature selection | which of the 21 sensors to use | `--fixed-model` (XGBoost), default hyperparameters |
| C, hyperparameter tuning | hyperparameters inside the shared search space | `--fixed-model`, EDA sensors |
| D, collaborative | how to split a shared budget between sub-agents A, B and C, and which run to deploy | |

Each strategy is repeated `--runs` times because LLM output is non-deterministic, and the report gives mean ± std. Every reasoning step, tool call and tool result is written to `results/agent_logs/*.jsonl`. LLM calls and token counts are recorded with each run.

**Fair comparison.** Compare strategy C with the Optuna search of the same model family at the same budget (`per_model` in `results/runs/baseline.json`), and compare A, B and D with the overall baseline. The training-runs column of the summary shows the budget each pipeline used.

**FDI attacks.** The attacker rewrites the last 30 cycles of the 1 to 3 sensors most correlated with RUL, pushing them in the "healthier" direction. Strength is in multiples of each sensor's training standard deviation.

- **bias:** constant offset
- **drift:** offset ramping from 0 to full strength across the window, flattening the degradation trend
- **replay:** the window is replaced by the same engine's first (healthy) readings
- **noise:** Gaussian noise
- **fgsm:** sign-gradient perturbation that maximises predicted RUL. It is crafted against the target LSTM, or against a surrogate LSTM for tree models (a transfer attack).

Impact is reported as the change in RMSE, NASA score and overestimation rate.

**Detection.** Isolation Forest (on cross-sensor regression residuals and first-difference spread) and a dense autoencoder (on flattened windows) are trained on clean training windows. Each is thresholded at the 99th percentile of its clean training scores. The report gives the detection rate on attacked test engines, the false-alarm rate on clean test engines, and the RMSE over the engines the detector accepts.

## Results

`results/summary.md` and `results/figures/` hold the current results. Re-run `python -m rul report` after adding agent runs.

**Conventional baseline** (Optuna, 20 runs per model, 60 runs total, about 75 min on an 8-core CPU):

| Model | Val RMSE | Test RMSE |
|---|---|---|
| Random Forest | 13.22 | 11.96 |
| XGBoost | 13.14 | 12.22 |
| LSTM (selected on validation) | 12.87 | 12.89 |

The selected LSTM has test MAE 9.38, NASA score 236 and an overestimation rate of 0.51.

**FDI attacks on the baseline.** The three most RUL-correlated sensors are s11, s4 and s12. A drift attack on all three at 3 standard deviations raises test RMSE from 12.9 to 47.2 and makes every engine look healthier than it is (overestimation rate 1.0). FGSM on two sensors at the same strength reaches RMSE 42.7.

**Detection.** At about a 1–2% false-alarm rate on clean test engines:

- Isolation Forest flags 90% of bias-attacked engines, 75% of drift and 63% of FGSM.
- The autoencoder flags 81% of bias, 63% of drift and 85% of FGSM.
- Replay is the hardest attack for both detectors (49–57% flagged).

**Agentic pipeline.** Not run yet because it needs `ANTHROPIC_API_KEY`. Run `python -m rul agents ...` as shown above.
