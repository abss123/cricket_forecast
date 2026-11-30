# Calibration panel and state-only baselines

Reproduce with `python -m src.experiments.calibration`. Test innings 2024+; models fit on train <= 2022 (BLR tau2 chosen on 2023).

## RPS by forecaster, with CORP decomposition

RPS = MCB - DSC + UNC. MCB: miscalibration (lower is better); DSC: discrimination (higher is better); UNC: uncertainty of the test totals (same for every forecaster). Decomposition is in-sample on the test set. DLS-form: Z(u, w) = Z0 F(w)(1 - exp(-b u / F(w))) fit to T20I training innings, Z0 = 220.3, b = 0.0098, F(1..9) = 0.84, 0.71, 0.58, 0.44, 0.33, 0.23, 0.16, 0.08, 0.04. Bias and MAE are for the point projection (BLR: predictive mean).

| checkpoint    | forecaster   |    RPS |   MCB |    DSC |    UNC |    bias |     MAE |   BLR skill vs this |
|:--------------|:-------------|-------:|------:|-------:|-------:|--------:|--------:|--------------------:|
| Before ball 1 | ECDF         | 26.568 | 0.270 |  0.000 | 26.298 | nan     | nan     |               0.201 |
| Before ball 1 | Run rate     | 26.568 | 0.270 |  0.000 | 26.298 |  -2.008 |  37.033 |               0.201 |
| Before ball 1 | DLS-form     | 26.568 | 0.270 |  0.000 | 26.298 |  -1.928 |  37.031 |               0.201 |
| Before ball 1 | BLR          | 21.240 | 1.102 |  6.160 | 26.298 |   4.605 |  29.607 |               0.000 |
| After over 6  | ECDF         | 26.568 | 0.270 |  0.000 | 26.298 | nan     | nan     |               0.430 |
| After over 6  | Run rate     | 19.223 | 2.967 | 10.042 | 26.298 |   3.769 |  26.868 |               0.213 |
| After over 6  | DLS-form     | 19.059 | 1.645 |  8.884 | 26.298 |  -1.865 |  26.587 |               0.206 |
| After over 6  | BLR          | 15.132 | 0.890 | 12.055 | 26.298 |   0.658 |  21.143 |               0.000 |
| After over 10 | ECDF         | 26.463 | 0.262 | -0.000 | 26.201 | nan     | nan     |               0.554 |
| After over 10 | Run rate     | 13.658 | 1.269 | 13.813 | 26.201 |   7.812 |  19.833 |               0.136 |
| After over 10 | DLS-form     | 14.170 | 1.405 | 13.436 | 26.201 |  -0.634 |  19.804 |               0.167 |
| After over 10 | BLR          | 11.802 | 0.795 | 15.195 | 26.201 |  -1.115 |  16.593 |               0.000 |
| After over 15 | ECDF         | 25.217 | 0.209 | -0.000 | 25.009 | nan     | nan     |               0.698 |
| After over 15 | Run rate     |  8.145 | 0.625 | 17.488 | 25.009 |   6.911 |  12.429 |               0.065 |
| After over 15 | DLS-form     |  8.654 | 0.985 | 17.340 | 25.009 |  -0.113 |  12.344 |               0.119 |
| After over 15 | BLR          |  7.620 | 0.649 | 18.038 | 25.009 |  -0.957 |  10.840 |               0.000 |

## BLR central-interval coverage (binomial z vs nominal) and Mincer-Zarnowitz regression

Coverage convention matches `cov90` in results/blr_summary.md. MZ: y = a + b yhat; b > 1 means forecasts too compressed.

| checkpoint    |    n | cov50        | cov80        | cov90        | cov95        | cov99        |    MZ a |   MZ b |   MZ b z vs 1 |
|:--------------|-----:|:-------------|:-------------|:-------------|:-------------|:-------------|--------:|-------:|--------------:|
| Before ball 1 | 1473 | 0.500 (-0.0) | 0.780 (-1.9) | 0.883 (-2.1) | 0.928 (-3.9) | 0.983 (-2.7) | -34.738 |  1.270 |         6.268 |
| After over 6  | 1473 | 0.530 (+2.3) | 0.813 (+1.2) | 0.899 (-0.1) | 0.948 (-0.4) | 0.984 (-2.4) | -18.431 |  1.128 |         6.252 |
| After over 10 | 1471 | 0.546 (+3.5) | 0.829 (+2.8) | 0.914 (+1.7) | 0.961 (+1.9) | 0.989 (-0.3) | -10.518 |  1.062 |         4.485 |
| After over 15 | 1433 | 0.523 (+1.8) | 0.839 (+3.7) | 0.925 (+3.1) | 0.966 (+2.7) | 0.993 (+1.1) |  -4.702 |  1.024 |         2.852 |

## BLR 90% coverage and bias by subgroup (groups with n >= 30)

| checkpoint    | group        | level     |    n |   cov90 |      z |   bias (y - yhat) |
|:--------------|:-------------|:----------|-----:|--------:|-------:|------------------:|
| Before ball 1 | batting tier | full      |  291 |   0.900 |  0.020 |             5.816 |
| Before ball 1 | batting tier | associate | 1182 |   0.879 | -2.404 |             4.307 |
| Before ball 1 | year         | 2024      |  580 |   0.897 | -0.277 |             0.815 |
| Before ball 1 | year         | 2025      |  485 |   0.885 | -1.135 |             6.456 |
| Before ball 1 | year         | 2026      |  408 |   0.863 | -2.508 |             7.791 |
| After over 6  | batting tier | full      |  291 |   0.887 | -0.762 |             1.346 |
| After over 6  | batting tier | associate | 1182 |   0.902 |  0.213 |             0.488 |
| After over 6  | wickets lost | 0-2       | 1107 |   0.901 |  0.070 |             1.353 |
| After over 6  | wickets lost | 3-4       |  345 |   0.893 | -0.449 |            -0.685 |
| After over 6  | year         | 2024      |  580 |   0.886 | -1.107 |            -0.836 |
| After over 6  | year         | 2025      |  485 |   0.930 |  2.195 |             0.861 |
| After over 6  | year         | 2026      |  408 |   0.880 | -1.353 |             2.539 |
| After over 10 | batting tier | full      |  291 |   0.880 | -1.153 |            -0.610 |
| After over 10 | batting tier | associate | 1180 |   0.922 |  2.523 |            -1.239 |
| After over 10 | wickets lost | 0-2       |  666 |   0.905 |  0.465 |            -1.185 |
| After over 10 | wickets lost | 3-4       |  594 |   0.933 |  2.653 |             0.614 |
| After over 10 | wickets lost | 5+        |  211 |   0.886 | -0.665 |            -5.761 |
| After over 10 | year         | 2024      |  579 |   0.896 | -0.291 |            -1.004 |
| After over 10 | year         | 2025      |  485 |   0.936 |  2.649 |            -1.861 |
| After over 10 | year         | 2026      |  407 |   0.912 |  0.777 |            -0.384 |
| After over 15 | batting tier | full      |  287 |   0.899 | -0.059 |            -0.691 |
| After over 15 | batting tier | associate | 1146 |   0.931 |  3.505 |            -1.023 |
| After over 15 | wickets lost | 3-4       |  593 |   0.917 |  1.410 |            -0.377 |
| After over 15 | wickets lost | 5+        |  639 |   0.933 |  2.756 |            -0.837 |
| After over 15 | wickets lost | 0-2       |  201 |   0.920 |  0.964 |            -3.047 |
| After over 15 | year         | 2024      |  563 |   0.933 |  2.571 |            -0.584 |
| After over 15 | year         | 2025      |  474 |   0.924 |  1.745 |            -1.716 |
| After over 15 | year         | 2026      |  396 |   0.914 |  0.938 |            -0.578 |

Randomized PIT histograms: report/figs/pit_blr.png.
