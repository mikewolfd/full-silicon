# Filtered grouped9 audit

Median call time in milliseconds. Ratios compare the prior policy with masked R128. Each paired timing row covers six rounds alternating ABBA and BAAB. Ratios over 1 favor the candidate. The latency column shows candidate p95 divided by full-refinement p95. Rows with a pass in this table still require adversarial parity.

## Apple M4 Pro

Worker peak relative to stock was 1.0053×. First call took 30.32 ms for full refinement and 37.10 ms for the masked candidate. The masked index retained 12,800,000 bytes of packed blocks.

| Filter | Input | B | Same R128 | Full | Masked R128 | Same / masked | Full / masked | p95 ratio | IDs changed vs same / full | Recall | Slice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| random | mask | 1 | 10.961 | 1.398 | 0.497 | 21.39 | 2.81 | 0.77 | 0 / 1 | 99.38% | reject |
| random | ids | 1 | 10.934 | 1.517 | 0.451 | 22.27 | 3.37 | 0.27 | 0 / 1 | 99.38% | reject |
| random | mask | 2 | 18.888 | 3.952 | 0.686 | 24.07 | 5.77 | 0.19 | 0 / 1 | 99.38% | reject |
| random | ids | 2 | 19.365 | 3.951 | 0.730 | 25.70 | 5.41 | 0.21 | 0 / 1 | 99.38% | reject |
| random | mask | 4 | 19.253 | 4.891 | 0.897 | 20.30 | 5.45 | 0.18 | 0 / 1 | 99.38% | reject |
| random | ids | 4 | 18.671 | 5.115 | 0.952 | 19.61 | 5.37 | 0.22 | 0 / 1 | 99.38% | reject |
| random | mask | 8 | 18.881 | 9.087 | 1.510 | 12.72 | 6.02 | 0.16 | 0 / 1 | 99.38% | reject |
| random | ids | 8 | 18.851 | 8.892 | 1.537 | 12.49 | 5.78 | 0.17 | 0 / 1 | 99.38% | reject |
| random | mask | 16 | 19.760 | 17.446 | 2.160 | 9.58 | 8.08 | 0.12 | 0 / 1 | 99.38% | reject |
| random | ids | 16 | 19.991 | 17.381 | 2.143 | 9.49 | 8.11 | 0.12 | 0 / 1 | 99.38% | reject |
| clustered | mask | 1 | 10.791 | 1.095 | 0.331 | 30.77 | 3.31 | 0.30 | 0 / 1 | 99.38% | reject |
| clustered | ids | 1 | 10.651 | 1.108 | 0.349 | 30.85 | 3.17 | 0.29 | 0 / 1 | 99.38% | reject |
| clustered | mask | 2 | 18.761 | 2.862 | 0.494 | 36.33 | 5.79 | 0.16 | 0 / 1 | 99.38% | reject |
| clustered | ids | 2 | 19.038 | 3.070 | 0.565 | 30.45 | 5.43 | 0.18 | 0 / 1 | 99.38% | reject |
| clustered | mask | 4 | 19.110 | 4.890 | 1.117 | 19.89 | 4.38 | 0.32 | 0 / 1 | 99.38% | reject |
| clustered | ids | 4 | 18.869 | 4.445 | 0.862 | 20.04 | 5.16 | 0.22 | 0 / 1 | 99.38% | reject |
| clustered | mask | 8 | 19.136 | 8.520 | 1.475 | 13.57 | 5.77 | 0.18 | 0 / 1 | 99.38% | reject |
| clustered | ids | 8 | 19.241 | 8.148 | 1.393 | 13.16 | 5.85 | 0.17 | 0 / 1 | 99.38% | reject |
| clustered | mask | 16 | 19.533 | 15.662 | 1.826 | 11.06 | 8.58 | 0.12 | 0 / 1 | 99.38% | reject |
| clustered | ids | 16 | 19.556 | 15.564 | 1.857 | 10.94 | 8.38 | 0.12 | 0 / 1 | 99.38% | reject |

Each line below counts shapes across both filter forms, five widths and applicable predicates. A failed shape has any query with different result IDs, exact scores, threshold decisions or recall loss. The last column compares native R256 against full refinement.

| Eligible | Shapes | Native R128 minimum recall | Changed vs same | Changed vs full | R256 changed vs full |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | — | 0 | — | — |
| 3 | 10 | 100.00% | 0 | — | — |
| 128 | 20 | 100.00% | 0 | — | — |
| 2048 | 20 | 100.00% | 0 | 0 | 0 |
| 4096 | 20 | 100.00% | 0 | 0 | 0 |
| 10000 | 20 | 99.38% | 0 | 20 | 0 |
| 24999 | 20 | 100.00% | 0 | 0 | 0 |
| 25000 | 20 | 100.00% | 0 | 0 | 0 |
| 25001 | 20 | 100.00% | 0 | — | — |
| 50000 | 20 | 99.38% | 0 | — | — |
| ties | 10 | 100.00% | 10 | 0 | 0 |

## Apple M5

Worker peak relative to stock was 1.0003×. First call took 20.65 ms for full refinement and 19.03 ms for the masked candidate. The masked index retained 12,800,000 bytes of packed blocks.

| Filter | Input | B | Same R128 | Full | Masked R128 | Same / masked | Full / masked | p95 ratio | IDs changed vs same / full | Recall | Slice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| random | mask | 1 | 12.278 | 0.965 | 0.337 | 38.18 | 2.86 | 0.29 | 0 / 1 | 99.38% | reject |
| random | ids | 1 | 12.522 | 0.982 | 0.364 | 37.46 | 2.70 | 0.31 | 0 / 1 | 99.38% | reject |
| random | mask | 2 | 21.808 | 2.424 | 0.455 | 48.81 | 5.32 | 0.17 | 0 / 1 | 99.38% | reject |
| random | ids | 2 | 19.461 | 2.473 | 0.495 | 41.35 | 5.00 | 0.18 | 0 / 1 | 99.38% | reject |
| random | mask | 4 | 21.327 | 3.487 | 0.679 | 30.57 | 5.14 | 0.17 | 0 / 1 | 99.38% | reject |
| random | ids | 4 | 21.035 | 3.464 | 0.692 | 28.63 | 5.01 | 0.17 | 0 / 1 | 99.38% | reject |
| random | mask | 8 | 22.264 | 6.822 | 1.202 | 18.26 | 5.68 | 0.17 | 0 / 1 | 99.38% | reject |
| random | ids | 8 | 22.020 | 6.853 | 1.223 | 17.92 | 5.60 | 0.17 | 0 / 1 | 99.38% | reject |
| random | mask | 16 | 22.501 | 13.258 | 1.716 | 13.01 | 7.72 | 0.13 | 0 / 1 | 99.38% | reject |
| random | ids | 16 | 22.123 | 13.386 | 1.744 | 12.79 | 7.67 | 0.13 | 0 / 1 | 99.38% | reject |
| clustered | mask | 1 | 10.993 | 0.939 | 0.312 | 38.91 | 3.01 | 0.30 | 0 / 1 | 99.38% | reject |
| clustered | ids | 1 | 12.608 | 0.958 | 0.332 | 41.16 | 2.89 | 0.33 | 0 / 1 | 99.38% | reject |
| clustered | mask | 2 | 22.290 | 2.390 | 0.415 | 52.15 | 5.75 | 0.16 | 0 / 1 | 99.38% | reject |
| clustered | ids | 2 | 22.279 | 2.381 | 0.434 | 51.88 | 5.49 | 0.17 | 0 / 1 | 99.38% | reject |
| clustered | mask | 4 | 22.740 | 3.364 | 0.588 | 34.68 | 5.73 | 0.17 | 0 / 1 | 99.38% | reject |
| clustered | ids | 4 | 22.595 | 3.411 | 0.639 | 33.69 | 5.34 | 0.19 | 0 / 1 | 99.38% | reject |
| clustered | mask | 8 | 21.985 | 6.658 | 1.078 | 19.77 | 6.18 | 0.16 | 0 / 1 | 99.38% | reject |
| clustered | ids | 8 | 22.397 | 6.658 | 1.090 | 19.81 | 6.11 | 0.17 | 0 / 1 | 99.38% | reject |
| clustered | mask | 16 | 22.364 | 13.153 | 1.486 | 14.89 | 8.85 | 0.11 | 0 / 1 | 99.38% | reject |
| clustered | ids | 16 | 23.156 | 13.181 | 1.523 | 14.90 | 8.65 | 0.12 | 0 / 1 | 99.38% | reject |

Each line below counts shapes across both filter forms, five widths and applicable predicates. A failed shape has any query with different result IDs, exact scores, threshold decisions or recall loss. The last column compares native R256 against full refinement.

| Eligible | Shapes | Native R128 minimum recall | Changed vs same | Changed vs full | R256 changed vs full |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | — | 0 | — | — |
| 3 | 10 | 100.00% | 0 | — | — |
| 128 | 20 | 100.00% | 0 | — | — |
| 2048 | 20 | 100.00% | 0 | 0 | 0 |
| 4096 | 20 | 100.00% | 0 | 0 | 0 |
| 10000 | 20 | 99.38% | 0 | 20 | 0 |
| 24999 | 20 | 100.00% | 0 | 0 | 0 |
| 25000 | 20 | 100.00% | 0 | 0 | 0 |
| 25001 | 20 | 100.00% | 0 | — | — |
| 50000 | 20 | 99.38% | 0 | — | — |
| ties | 10 | 100.00% | 10 | 0 | 0 |

0 of 20 ordinary 10K slices passed on both chips before the cutoff-tie test.
