# Results summary

## Pipelines (test set, FD001)

| pipeline   |   n_sensors |   val_rmse |   test_rmse |   test_mae |   test_nasa_score |   test_overestimation_rate |   training_runs |   wall_clock_s |   llm_calls |   llm_tokens |   runs | models_chosen   |
|:-----------|------------:|-----------:|------------:|-----------:|------------------:|---------------------------:|----------------:|---------------:|------------:|-------------:|-------:|:----------------|
| baseline   |          14 |      12.87 |       12.89 |       9.38 |            236.14 |                       0.51 |              60 |         4468.9 |           0 |            0 |      1 | lstm            |

## Most damaging attacks per pipeline

| pipeline   | attack   |   n_sensors |   strength |   rmse |   delta_rmse |   overestimation_rate |
|:-----------|:---------|------------:|-----------:|-------:|-------------:|----------------------:|
| baseline   | drift    |           3 |          3 | 47.247 |       34.357 |                  1    |
| baseline   | fgsm     |           2 |          3 | 42.652 |       29.761 |                  0.98 |
| baseline   | fgsm     |           3 |          2 | 41.683 |       28.793 |                  0.98 |

## Detection (averaged over strengths, sensors and pipelines)

|                                |   detection_rate |   false_alarm |   rmse_attacked |   rmse_accepted |
|:-------------------------------|-----------------:|--------------:|----------------:|----------------:|
| ('autoencoder', 'bias')        |            0.81  |          0.02 |          15.079 |          11.639 |
| ('autoencoder', 'drift')       |            0.625 |          0.02 |          25.7   |          18.579 |
| ('autoencoder', 'fgsm')        |            0.847 |          0.02 |          32.812 |          25.097 |
| ('autoencoder', 'noise')       |            0.867 |          0.02 |          18.49  |          13.753 |
| ('autoencoder', 'replay')      |            0.49  |          0.02 |          16.588 |          16.395 |
| ('isolation_forest', 'bias')   |            0.898 |          0.01 |          15.079 |          10.245 |
| ('isolation_forest', 'drift')  |            0.747 |          0.01 |          25.7   |          15.081 |
| ('isolation_forest', 'fgsm')   |            0.634 |          0.01 |          32.812 |          34.448 |
| ('isolation_forest', 'noise')  |            0.475 |          0.01 |          18.49  |          16.929 |
| ('isolation_forest', 'replay') |            0.573 |          0.01 |          16.588 |          15.792 |
