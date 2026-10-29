# Results summary

## Pipelines (test set, FD001)

| pipeline   | n_sensors    | val_rmse     | test_rmse    | test_mae    | test_nasa_score   | test_overestimation_rate   | training_runs   | wall_clock_s   | llm_calls   | llm_tokens         |   runs | models_chosen   |
|:-----------|:-------------|:-------------|:-------------|:------------|:------------------|:---------------------------|:----------------|:---------------|:------------|:-------------------|-------:|:----------------|
| agentic_A  | 14.00        | 13.39        | 12.25 ± 0.00 | 8.71 ± 0.00 | 243.86 ± 0.00     | 0.65                       | 3.00            | 262.97 ± 27.67 | 3.00        | 5604.00 ± 27.07    |      3 | random_forest   |
| agentic_B  | 13.33 ± 1.15 | 13.49 ± 0.07 | 12.14 ± 0.16 | 8.89 ± 0.11 | 228.43 ± 3.64     | 0.60                       | 8.00 ± 3.46     | 86.70 ± 27.55  | 4.67 ± 1.15 | 20437.33 ± 8735.53 |      3 | xgboost         |
| agentic_C  | 14.00        | 12.85 ± 0.05 | 11.66 ± 0.11 | 8.48 ± 0.02 | 210.31 ± 2.04     | 0.58 ± 0.04                | 10.33 ± 1.53    | 79.83 ± 11.14  | 7.67 ± 1.15 | 29841.33 ± 7509.59 |      3 | xgboost         |
| baseline   | 14.00        | 12.87        | 12.89        | 9.38        | 236.14            | 0.51                       | 60.00           | 4468.90        | 0.00        | 0.00               |      1 | lstm            |

## Clean vs. attacked (3 sensors, strength 3; replay has no strength)

| pipeline   | clean       | bias        | drift       | fgsm        | noise       | replay      |
|:-----------|:------------|:------------|:------------|:------------|:------------|:------------|
| agentic_A  | 12.3 (0.65) | 14.3 (0.76) | 23.6 (0.77) | 19.3 (0.53) | 23.5 (0.36) | 23.3 (0.78) |
| agentic_B  | 12.1 (0.60) | 14.3 (0.72) | 24.9 (0.82) | 21.0 (0.53) | 23.8 (0.32) | 22.4 (0.75) |
| agentic_C  | 11.7 (0.58) | 14.8 (0.79) | 25.5 (0.83) | 19.1 (0.51) | 22.2 (0.34) | 23.8 (0.77) |
| baseline   | 12.9 (0.51) | 22.2 (0.93) | 47.2 (1.00) | 41.2 (0.96) | 26.3 (0.51) | 18.5 (0.69) |

## Most damaging attacks per pipeline

| pipeline   | attack   |   n_sensors |   strength |   rmse |   delta_rmse |   overestimation_rate |
|:-----------|:---------|------------:|-----------:|-------:|-------------:|----------------------:|
| baseline   | drift    |           3 |          3 | 47.247 |       34.357 |                 1     |
| baseline   | fgsm     |           2 |          3 | 42.652 |       29.761 |                 0.98  |
| baseline   | fgsm     |           3 |          2 | 41.683 |       28.793 |                 0.98  |
| agentic_C  | drift    |           3 |          3 | 25.548 |       13.885 |                 0.833 |
| agentic_C  | drift    |           3 |          2 | 24.632 |       12.97  |                 0.83  |
| agentic_B  | drift    |           3 |          3 | 24.872 |       12.736 |                 0.817 |
| agentic_C  | replay   |           3 |          1 | 23.843 |       12.181 |                 0.77  |
| agentic_B  | drift    |           3 |          2 | 24.118 |       11.982 |                 0.81  |
| agentic_B  | noise    |           3 |          3 | 23.764 |       11.628 |                 0.323 |
| agentic_A  | drift    |           3 |          3 | 23.635 |       11.382 |                 0.77  |
| agentic_A  | noise    |           3 |          3 | 23.499 |       11.246 |                 0.36  |
| agentic_A  | replay   |           3 |          1 | 23.259 |       11.006 |                 0.78  |

## Detection (averaged over strengths, sensors and pipelines)

|                                |   detection_rate |   false_alarm |   rmse_attacked |   rmse_accepted |
|:-------------------------------|-----------------:|--------------:|----------------:|----------------:|
| ('autoencoder', 'bias')        |            0.81  |          0.02 |          13.212 |          12.434 |
| ('autoencoder', 'drift')       |            0.625 |          0.02 |          19.593 |          18.963 |
| ('autoencoder', 'fgsm')        |            0.844 |          0.02 |          18.777 |          25.861 |
| ('autoencoder', 'noise')       |            0.867 |          0.02 |          17.803 |          15.211 |
| ('autoencoder', 'replay')      |            0.49  |          0.02 |          18.913 |          15.764 |
| ('isolation_forest', 'bias')   |            0.898 |          0.01 |          13.212 |          11.358 |
| ('isolation_forest', 'drift')  |            0.747 |          0.01 |          19.593 |          15.287 |
| ('isolation_forest', 'fgsm')   |            0.61  |          0.01 |          18.777 |          19.685 |
| ('isolation_forest', 'noise')  |            0.475 |          0.01 |          17.803 |          17.387 |
| ('isolation_forest', 'replay') |            0.573 |          0.01 |          18.913 |          15.034 |
