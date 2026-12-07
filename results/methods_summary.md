# Comparison of solution methods

## methods_imopse

|             |   mean_rpd |   sd_rpd |   worst_rpd |   best_found |   runs |
|:------------|-----------:|---------:|------------:|-------------:|-------:|
| CP-SAT      |     56.69  |   48.487 |     168.545 |        0     |     36 |
| GA          |      8.357 |    8.731 |      38.78  |        0.028 |    108 |
| LNS         |      6.861 |   12.162 |      67.728 |        0.046 |    108 |
| SA          |      0.231 |    0.307 |       1.688 |        0.176 |    108 |
| SA + CP-SAT |      0.677 |    0.825 |       4.496 |        0.056 |    108 |
| SA + LNS    |      0.313 |    0.468 |       2.789 |        0.176 |    108 |

Friedman chi2 = 146.82, p = 6.4e-30 (36 instances)
best mean rank: sa_lns; Holm-adjusted one-sided Wilcoxon p against it: cpsat 7.3e-11, ga 2.9e-10, lns 3.7e-07, sa_cpsat 6.7e-06, sa 0.56

CP-SAT proves optimality in 2 of 36 instances and finds no plan in 0 (its starting plan is then kept).

## methods_quality

|             |   mean_rpd |   sd_rpd |   worst_rpd |   best_found |   runs |
|:------------|-----------:|---------:|------------:|-------------:|-------:|
| CP-SAT      |      2.219 |    4.364 |      14.362 |        0.611 |     36 |
| GA          |     10.604 |   13.605 |      70.834 |        0.065 |    108 |
| LNS         |      0.189 |    0.722 |       4.509 |        0.648 |    108 |
| SA          |      0.884 |    2.08  |      14.706 |        0.25  |    108 |
| SA + CP-SAT |      0.397 |    1.087 |       5.413 |        0.685 |    108 |
| SA + LNS    |      0.082 |    0.316 |       2.073 |        0.722 |    108 |

Friedman chi2 = 105.90, p = 3e-21 (36 instances)
best mean rank: sa_lns; Holm-adjusted one-sided Wilcoxon p against it: ga 7.3e-11, sa 1.4e-05, cpsat 0.00081, lns 0.034, sa_cpsat 0.034

CP-SAT proves optimality in 27 of 36 instances and finds no plan in 0 (its starting plan is then kept).

## methods_scale, n = 100

|             |   mean_rpd |   sd_rpd |   worst_rpd |   best_found |   runs |
|:------------|-----------:|---------:|------------:|-------------:|-------:|
| CP-SAT      |    140.237 |   97.089 |     246.53  |        0     |      5 |
| GA          |     14.987 |   11.359 |      38.661 |        0     |     15 |
| SA          |      3.227 |    4.811 |      14.791 |        0.2   |     15 |
| SA + CP-SAT |      3.706 |    4.527 |      12.566 |        0.067 |     15 |
| SA + LNS    |      3.704 |    3.718 |      12.668 |        0.067 |     15 |

Friedman chi2 = 17.44, p = 0.0016 (5 instances)
best mean rank: sa; Holm-adjusted one-sided Wilcoxon p against it: cpsat 0.12, ga 0.12, sa_cpsat 0.44, sa_lns 0.44

CP-SAT proves optimality in 0 of 5 instances and finds no plan in 0 (its starting plan is then kept).

## methods_scale, n = 200

|             |   mean_rpd |   sd_rpd |   worst_rpd |   best_found |   runs |
|:------------|-----------:|---------:|------------:|-------------:|-------:|
| CP-SAT      |    264.537 |  128.086 |     453.939 |        0     |      5 |
| GA          |     42.098 |   32.993 |     142.536 |        0     |     15 |
| SA          |      5.067 |    5.107 |      15.73  |        0.067 |     15 |
| SA + CP-SAT |      9.263 |    4.996 |      19.5   |        0     |     15 |
| SA + LNS    |      2.571 |    3.479 |      12.987 |        0.267 |     15 |

Friedman chi2 = 18.56, p = 0.00096 (5 instances)
best mean rank: sa_lns; Holm-adjusted one-sided Wilcoxon p against it: cpsat 0.12, ga 0.12, sa_cpsat 0.12, sa 0.12

CP-SAT proves optimality in 0 of 5 instances and finds no plan in 0 (its starting plan is then kept).

## methods_scale, n = 500

|             |   mean_rpd |   sd_rpd |   worst_rpd |   best_found |   runs |
|:------------|-----------:|---------:|------------:|-------------:|-------:|
| CP-SAT      |    170.964 |   37.433 |     233.007 |        0     |      5 |
| GA          |     64.565 |   44.298 |     170.935 |        0     |     15 |
| SA          |      9.529 |    7.352 |      22.41  |        0.067 |     15 |
| SA + CP-SAT |     19.394 |   14.417 |      64.143 |        0     |     15 |
| SA + LNS    |      4.756 |    4.577 |      12.711 |        0.267 |     15 |

Friedman chi2 = 19.36, p = 0.00067 (5 instances)
best mean rank: sa_lns; Holm-adjusted one-sided Wilcoxon p against it: cpsat 0.12, ga 0.12, sa_cpsat 0.12, sa 0.12

CP-SAT proves optimality in 0 of 5 instances and finds no plan in 0 (its starting plan is then kept).

## methods_scale, n = 1000

|             |   mean_rpd |   sd_rpd |   worst_rpd |   best_found |   runs |
|:------------|-----------:|---------:|------------:|-------------:|-------:|
| CP-SAT      |     95.38  |   23.268 |     115.026 |        0     |      5 |
| GA          |     58.262 |   22.37  |      99.234 |        0     |     15 |
| SA          |     12.57  |   10.587 |      42.639 |        0.067 |     15 |
| SA + CP-SAT |     21.768 |    9.806 |      40.199 |        0     |     15 |
| SA + LNS    |      6.998 |    6.551 |      17.832 |        0.267 |     15 |

Friedman chi2 = 19.36, p = 0.00067 (5 instances)
best mean rank: sa_lns; Holm-adjusted one-sided Wilcoxon p against it: cpsat 0.12, ga 0.12, sa_cpsat 0.12, sa 0.12

CP-SAT proves optimality in 0 of 5 instances and finds no plan in 0 (its starting plan is then kept).

## Large inventories: exposure avoided (%) with the deadline of the criticality plan, against the rules without it

|                    |   ('vs_criticality', 'mean') |   ('vs_criticality', 'min') |   ('vs_criticality', 'max') |   ('vs_best_rule', 'mean') |   ('vs_best_rule', 'min') |   ('vs_best_rule', 'max') |
|:-------------------|-----------------------------:|----------------------------:|----------------------------:|---------------------------:|--------------------------:|--------------------------:|
| (100, 'cpsat')     |                         32.6 |                        -0   |                        52.3 |                       23.2 |                      -0   |                      50.3 |
| (100, 'ga')        |                         64.6 |                        43.7 |                        83.3 |                       59.4 |                      38.8 |                      83.2 |
| (100, 'sa')        |                         68.6 |                        52.5 |                        83.5 |                       63.8 |                      48.4 |                      83.4 |
| (100, 'sa_cpsat')  |                         68.5 |                        53.8 |                        83.4 |                       63.6 |                      48.4 |                      83.3 |
| (100, 'sa_lns')    |                         68.4 |                        53.2 |                        83.6 |                       63.5 |                      49.1 |                      83.4 |
| (200, 'cpsat')     |                          5   |                        -0   |                        20.3 |                      -28.8 |                    -129.3 |                      -0   |
| (200, 'ga')        |                         60.3 |                        44   |                        79.2 |                       50.4 |                      34   |                      70.2 |
| (200, 'sa')        |                         70.6 |                        63.1 |                        81.8 |                       62.7 |                      52.1 |                      71.7 |
| (200, 'sa_cpsat')  |                         69.3 |                        59.7 |                        81.9 |                       61.3 |                      49.5 |                      69.9 |
| (200, 'sa_lns')    |                         71.1 |                        61.9 |                        81.9 |                       63.5 |                      52.2 |                      72.8 |
| (500, 'cpsat')     |                          2.5 |                        -0   |                        12.5 |                      -15.9 |                     -33.7 |                      -0   |
| (500, 'ga')        |                         41   |                        18.6 |                        63.8 |                       29.4 |                      -8.8 |                      51.6 |
| (500, 'sa')        |                         60.2 |                        53.8 |                        68.9 |                       53.1 |                      42   |                      60.8 |
| (500, 'sa_cpsat')  |                         56.5 |                        35.6 |                        68.4 |                       49   |                      35.6 |                      57.8 |
| (500, 'sa_lns')    |                         61.9 |                        55.8 |                        70   |                       55.1 |                      47.3 |                      59.9 |
| (1000, 'cpsat')    |                          6.9 |                        -0   |                        29.8 |                       -0.3 |                      -1.4 |                      -0   |
| (1000, 'ga')       |                         23.8 |                         7.9 |                        57.8 |                       18.4 |                       4.1 |                      39.8 |
| (1000, 'sa')       |                         45.5 |                        28.8 |                        64.9 |                       41.7 |                      27.3 |                      50   |
| (1000, 'sa_cpsat') |                         41.2 |                        22.1 |                        63.8 |                       36.9 |                      20.4 |                      48.5 |
| (1000, 'sa_lns')   |                         48.1 |                        29.1 |                        65.9 |                       44.4 |                      27.5 |                      53.5 |

## Convergence profiles (mean RPD at each fraction of the budget)

|                                 |    0.05 |     0.1 |    0.25 |     0.5 |    0.75 |     1.0 |
|:--------------------------------|--------:|--------:|--------:|--------:|--------:|--------:|
| ('methods_imopse', 'cpsat')     |  84.944 |  80.784 |  76.626 |  66.127 |  61.508 |  56.683 |
| ('methods_imopse', 'ga')        |  26.29  |  17.066 |  11.416 |   9.253 |   8.67  |   8.357 |
| ('methods_imopse', 'lns')       |  67.925 |  55.865 |  31.343 |  15.993 |   9.966 |   6.887 |
| ('methods_imopse', 'sa')        |  29.922 |  22.842 |  12.988 |   3.709 |   0.933 |   0.231 |
| ('methods_imopse', 'sa_cpsat')  |  27.375 |  17.712 |   4.734 |   0.682 |   0.674 |   0.673 |
| ('methods_imopse', 'sa_lns')    |  27.509 |  18.431 |   4.739 |   0.67  |   0.402 |   0.313 |
| ('methods_quality', 'cpsat')    |  19.294 |  15.496 |  10.435 |   5.002 |   3.259 |   2.218 |
| ('methods_quality', 'ga')       |  11.204 |  10.846 |  10.628 |  10.604 |  10.604 |  10.604 |
| ('methods_quality', 'lns')      |  41.976 |  15.682 |   5.978 |   0.979 |   0.354 |   0.189 |
| ('methods_quality', 'sa')       |  15.424 |  12.517 |   8.712 |   4.109 |   1.664 |   0.884 |
| ('methods_quality', 'sa_cpsat') |  14.485 |  11.191 |   5.216 |   0.97  |   0.498 |   0.397 |
| ('methods_quality', 'sa_lns')   |  15.253 |  10.463 |   5.132 |   1.212 |   0.178 |   0.082 |
| ('methods_scale', 'cpsat')      | 190.769 | 188.744 | 179.633 | 171.827 | 168.799 | 167.765 |
| ('methods_scale', 'ga')         | 110.039 |  92.996 |  69.696 |  56.603 |  50.188 |  44.979 |
| ('methods_scale', 'sa')         |  91.683 |  76.658 |  48.534 |  24.264 |  12.91  |   7.598 |
| ('methods_scale', 'sa_cpsat')   |  89.543 |  66.888 |  31.491 |  13.533 |  13.527 |  13.527 |
| ('methods_scale', 'sa_lns')     |  88.034 |  65.749 |  31.187 |  13.181 |   7.113 |   4.516 |

# Tuning: tune_sa

| config                                                       |   mean RPD |
|:-------------------------------------------------------------|-----------:|
| {"final_temp_ratio": 0.001, "p_mode": 0.45, "p_rank": 0.05}  |      1.331 |
| {"final_temp_ratio": 0.0001, "p_mode": 0.45, "p_rank": 0.05} |      1.626 |
| {"final_temp_ratio": 0.001, "p_mode": 0.45, "p_rank": 0.1}   |      1.905 |
| {"final_temp_ratio": 0.001, "p_mode": 0.3, "p_rank": 0.1}    |      2.159 |
| {"final_temp_ratio": 0.001, "p_mode": 0.45, "p_rank": 0.2}   |      2.174 |
| {"final_temp_ratio": 0.0001, "p_mode": 0.3, "p_rank": 0.05}  |      2.387 |
| {"final_temp_ratio": 0.0001, "p_mode": 0.45, "p_rank": 0.1}  |      2.741 |
| {"final_temp_ratio": 0.001, "p_mode": 0.3, "p_rank": 0.05}   |      2.816 |
| {"final_temp_ratio": 0.0001, "p_mode": 0.15, "p_rank": 0.1}  |      2.865 |
| {"final_temp_ratio": 0.0001, "p_mode": 0.45, "p_rank": 0.2}  |      2.893 |
| {"final_temp_ratio": 0.0001, "p_mode": 0.15, "p_rank": 0.05} |      2.959 |
| {"final_temp_ratio": 0.001, "p_mode": 0.15, "p_rank": 0.05}  |      2.97  |
| {"final_temp_ratio": 0.0001, "p_mode": 0.3, "p_rank": 0.1}   |      3.274 |
| {"final_temp_ratio": 0.001, "p_mode": 0.3, "p_rank": 0.2}    |      3.379 |
| {"final_temp_ratio": 0.0001, "p_mode": 0.3, "p_rank": 0.2}   |      3.4   |
| {"final_temp_ratio": 0.001, "p_mode": 0.15, "p_rank": 0.2}   |      3.73  |
| {"final_temp_ratio": 0.0001, "p_mode": 0.15, "p_rank": 0.2}  |      3.915 |
| {"final_temp_ratio": 0.001, "p_mode": 0.15, "p_rank": 0.1}   |      3.962 |
| {"final_temp_ratio": 0.01, "p_mode": 0.3, "p_rank": 0.05}    |      4.126 |
| {"final_temp_ratio": 0.01, "p_mode": 0.45, "p_rank": 0.1}    |      4.245 |
| {"final_temp_ratio": 0.01, "p_mode": 0.3, "p_rank": 0.1}     |      4.839 |
| {"final_temp_ratio": 0.01, "p_mode": 0.45, "p_rank": 0.05}   |      4.979 |
| {"final_temp_ratio": 0.01, "p_mode": 0.15, "p_rank": 0.05}   |      5.777 |
| {"final_temp_ratio": 0.01, "p_mode": 0.45, "p_rank": 0.2}    |      5.801 |
| {"final_temp_ratio": 0.01, "p_mode": 0.15, "p_rank": 0.2}    |      5.907 |
| {"final_temp_ratio": 0.01, "p_mode": 0.15, "p_rank": 0.1}    |      6.035 |
| {"final_temp_ratio": 0.01, "p_mode": 0.3, "p_rank": 0.2}     |      7.119 |

Friedman chi2 = 75.13, p = 1.2e-06 (10 instances)
best mean rank: {"final_temp_ratio": 0.0001, "p_mode": 0.45, "p_rank": 0.05}; Holm-adjusted one-sided Wilcoxon p against it: {"final_temp_ratio": 0.0001, "p_mode": 0.15, "p_rank": 0.2} 0.025, {"final_temp_ratio": 0.001, "p_mode": 0.15, "p_rank": 0.1} 0.025, {"final_temp_ratio": 0.01, "p_mode": 0.15, "p_rank": 0.05} 0.025, {"final_temp_ratio": 0.01, "p_mode": 0.15, "p_rank": 0.1} 0.025, {"final_temp_ratio": 0.01, "p_mode": 0.3, "p_rank": 0.2} 0.043, {"final_temp_ratio": 0.01, "p_mode": 0.45, "p_rank": 0.05} 0.043, {"final_temp_ratio": 0.01, "p_mode": 0.45, "p_rank": 0.2} 0.043, {"final_temp_ratio": 0.01, "p_mode": 0.15, "p_rank": 0.2} 0.093, {"final_temp_ratio": 0.01, "p_mode": 0.45, "p_rank": 0.1} 0.12, {"final_temp_ratio": 0.0001, "p_mode": 0.3, "p_rank": 0.2} 0.17, {"final_temp_ratio": 0.01, "p_mode": 0.3, "p_rank": 0.1} 0.17, {"final_temp_ratio": 0.0001, "p_mode": 0.15, "p_rank": 0.1} 0.21, {"final_temp_ratio": 0.01, "p_mode": 0.3, "p_rank": 0.05} 0.21, {"final_temp_ratio": 0.001, "p_mode": 0.3, "p_rank": 0.2} 0.32, {"final_temp_ratio": 0.001, "p_mode": 0.15, "p_rank": 0.2} 0.39, {"final_temp_ratio": 0.001, "p_mode": 0.15, "p_rank": 0.05} 0.46, {"final_temp_ratio": 0.0001, "p_mode": 0.15, "p_rank": 0.05} 0.53, {"final_temp_ratio": 0.0001, "p_mode": 0.3, "p_rank": 0.05} 1, {"final_temp_ratio": 0.001, "p_mode": 0.3, "p_rank": 0.05} 1, {"final_temp_ratio": 0.001, "p_mode": 0.3, "p_rank": 0.1} 1, {"final_temp_ratio": 0.0001, "p_mode": 0.45, "p_rank": 0.2} 1, {"final_temp_ratio": 0.001, "p_mode": 0.45, "p_rank": 0.1} 1, {"final_temp_ratio": 0.001, "p_mode": 0.45, "p_rank": 0.2} 1, {"final_temp_ratio": 0.0001, "p_mode": 0.45, "p_rank": 0.1} 1, {"final_temp_ratio": 0.001, "p_mode": 0.45, "p_rank": 0.05} 1, {"final_temp_ratio": 0.0001, "p_mode": 0.3, "p_rank": 0.1} 1

Selection rule (keep the default unless it is significantly worse than the configuration with the best mean rank, Holm 5%): default {"final_temp_ratio": 0.001, "p_mode": 0.3, "p_rank": 0.1}, best mean rank {"final_temp_ratio": 0.0001, "p_mode": 0.45, "p_rank": 0.05}, Holm p = 1 -> keep the default

Default {"final_temp_ratio": 0.001, "p_mode": 0.3, "p_rank": 0.1}: mean RPD 2.159; best {"final_temp_ratio": 0.001, "p_mode": 0.45, "p_rank": 0.05}: 1.331; one-sided Wilcoxon p = 0.31

# Tuning: tune_lns

| config                                         |   mean RPD |
|:-----------------------------------------------|-----------:|
| {"size0": 20, "split": 0.75, "sub_time": 5.0}  |      1.108 |
| {"size0": 40, "split": 0.5, "sub_time": 2.0}   |      1.163 |
| {"size0": 20, "split": 0.75, "sub_time": 10.0} |      1.208 |
| {"size0": 40, "split": 0.75, "sub_time": 2.0}  |      1.883 |
| {"size0": 20, "split": 0.5, "sub_time": 2.0}   |      2.167 |
| {"size0": 80, "split": 0.75, "sub_time": 5.0}  |      2.198 |
| {"size0": 40, "split": 0.75, "sub_time": 10.0} |      2.202 |
| {"size0": 80, "split": 0.5, "sub_time": 2.0}   |      2.216 |
| {"size0": 80, "split": 0.75, "sub_time": 2.0}  |      2.276 |
| {"size0": 20, "split": 0.5, "sub_time": 5.0}   |      2.581 |
| {"size0": 20, "split": 0.75, "sub_time": 2.0}  |      2.805 |
| {"size0": 80, "split": 0.5, "sub_time": 5.0}   |      2.827 |
| {"size0": 40, "split": 0.5, "sub_time": 5.0}   |      2.886 |
| {"size0": 80, "split": 0.5, "sub_time": 10.0}  |      3.491 |
| {"size0": 40, "split": 0.75, "sub_time": 5.0}  |      3.757 |
| {"size0": 40, "split": 0.5, "sub_time": 10.0}  |      3.929 |
| {"size0": 20, "split": 0.5, "sub_time": 10.0}  |      3.974 |
| {"size0": 80, "split": 0.75, "sub_time": 10.0} |      4.272 |

Friedman chi2 = 32.51, p = 0.013 (10 instances)
best mean rank: {"size0": 40, "split": 0.5, "sub_time": 2.0}; Holm-adjusted one-sided Wilcoxon p against it: {"size0": 40, "split": 0.75, "sub_time": 10.0} 0.017, {"size0": 80, "split": 0.5, "sub_time": 10.0} 0.047, {"size0": 80, "split": 0.75, "sub_time": 10.0} 0.047, {"size0": 40, "split": 0.5, "sub_time": 10.0} 0.068, {"size0": 40, "split": 0.5, "sub_time": 5.0} 0.068, {"size0": 80, "split": 0.5, "sub_time": 5.0} 0.068, {"size0": 80, "split": 0.5, "sub_time": 2.0} 0.075, {"size0": 20, "split": 0.5, "sub_time": 10.0} 0.098, {"size0": 20, "split": 0.75, "sub_time": 2.0} 0.098, {"size0": 40, "split": 0.75, "sub_time": 2.0} 0.42, {"size0": 80, "split": 0.75, "sub_time": 2.0} 0.42, {"size0": 20, "split": 0.5, "sub_time": 5.0} 0.42, {"size0": 40, "split": 0.75, "sub_time": 5.0} 0.42, {"size0": 20, "split": 0.75, "sub_time": 10.0} 0.55, {"size0": 80, "split": 0.75, "sub_time": 5.0} 0.55, {"size0": 20, "split": 0.5, "sub_time": 2.0} 0.55, {"size0": 20, "split": 0.75, "sub_time": 5.0} 0.55

Selection rule (keep the default unless it is significantly worse than the configuration with the best mean rank, Holm 5%): default {"size0": 40, "split": 0.5, "sub_time": 5.0}, best mean rank {"size0": 40, "split": 0.5, "sub_time": 2.0}, Holm p = 0.068 -> keep the default

Default {"size0": 40, "split": 0.5, "sub_time": 5.0}: mean RPD 2.886; best {"size0": 20, "split": 0.75, "sub_time": 5.0}: 1.108; one-sided Wilcoxon p = 0.014

# Tuning: tune_ga

| config                              |   mean RPD |
|:------------------------------------|-----------:|
| {"p_mutation": 0.5, "pop_size": 20} |      7.039 |
| {"p_mutation": 0.5, "pop_size": 40} |     13.231 |
| {"p_mutation": 0.5, "pop_size": 80} |     14.715 |
| {"p_mutation": 0.3, "pop_size": 20} |     15.709 |
| {"p_mutation": 0.3, "pop_size": 40} |     21.375 |
| {"p_mutation": 0.1, "pop_size": 20} |     21.873 |
| {"p_mutation": 0.3, "pop_size": 80} |     23.764 |
| {"p_mutation": 0.1, "pop_size": 80} |     31.73  |
| {"p_mutation": 0.1, "pop_size": 40} |     32.615 |

Friedman chi2 = 34.21, p = 3.7e-05 (10 instances)
best mean rank: {"p_mutation": 0.5, "pop_size": 20}; Holm-adjusted one-sided Wilcoxon p against it: {"p_mutation": 0.1, "pop_size": 20} 0.0078, {"p_mutation": 0.1, "pop_size": 40} 0.0078, {"p_mutation": 0.1, "pop_size": 80} 0.029, {"p_mutation": 0.3, "pop_size": 40} 0.034, {"p_mutation": 0.3, "pop_size": 80} 0.034, {"p_mutation": 0.3, "pop_size": 20} 0.35, {"p_mutation": 0.5, "pop_size": 40} 0.35, {"p_mutation": 0.5, "pop_size": 80} 0.35

Selection rule (keep the default unless it is significantly worse than the configuration with the best mean rank, Holm 5%): default {"p_mutation": 0.3, "pop_size": 40}, best mean rank {"p_mutation": 0.5, "pop_size": 20}, Holm p = 0.034 -> use {"p_mutation": 0.5, "pop_size": 20}

Default {"p_mutation": 0.3, "pop_size": 40}: mean RPD 21.375; best {"p_mutation": 0.5, "pop_size": 20}: 7.039; one-sided Wilcoxon p = 0.0068

# Tuning: tune_ga2

| config                              |   mean RPD |
|:------------------------------------|-----------:|
| {"p_mutation": 0.9, "pop_size": 10} |      4.783 |
| {"p_mutation": 0.5, "pop_size": 20} |      6.738 |
| {"p_mutation": 0.9, "pop_size": 20} |      6.906 |
| {"p_mutation": 0.7, "pop_size": 10} |      6.929 |
| {"p_mutation": 0.5, "pop_size": 10} |      6.961 |
| {"p_mutation": 0.7, "pop_size": 20} |      7.58  |

Friedman chi2 = 3.71, p = 0.59 (10 instances)
best mean rank: {"p_mutation": 0.9, "pop_size": 20}; Holm-adjusted one-sided Wilcoxon p against it: {"p_mutation": 0.7, "pop_size": 10} 0.26, {"p_mutation": 0.5, "pop_size": 20} 0.55, {"p_mutation": 0.5, "pop_size": 10} 0.65, {"p_mutation": 0.7, "pop_size": 20} 0.65, {"p_mutation": 0.9, "pop_size": 10} 0.65

Selection rule (keep the default unless it is significantly worse than the configuration with the best mean rank, Holm 5%): default {"p_mutation": 0.5, "pop_size": 20}, best mean rank {"p_mutation": 0.9, "pop_size": 20}, Holm p = 0.55 -> keep the default

Default {"p_mutation": 0.5, "pop_size": 20}: mean RPD 6.738; best {"p_mutation": 0.9, "pop_size": 10}: 4.783; one-sided Wilcoxon p = 0.097
