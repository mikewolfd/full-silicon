# Filtered grouped9 audit

Median call time in milliseconds. Ratios compare the prior policy with masked R256. Each paired timing row covers six rounds alternating ABBA and BAAB. Ratios over 1 favor the candidate. The latency column shows candidate p95 divided by full-refinement p95. Rows with a pass in this table still require adversarial parity.

## Apple M4 Pro

Worker peak relative to stock was 1.0046×. First call took 30.32 ms for full refinement and 39.15 ms for the masked candidate. The masked index retained 12,800,000 bytes of packed blocks.

| Filter | Input | B | Same R256 | Full | Masked R256 | Same / masked | Full / masked | p95 ratio | IDs changed vs same / full | Recall | Slice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| random | mask | 1 | 11.195 | 1.349 | 0.493 | 21.04 | 2.74 | 0.34 | 0 / 0 | 99.69% | pass |
| random | ids | 1 | 11.295 | 1.305 | 0.503 | 18.72 | 2.59 | 0.36 | 0 / 0 | 99.69% | pass |
| random | mask | 2 | 20.131 | 3.992 | 0.810 | 22.30 | 4.93 | 0.20 | 0 / 0 | 99.69% | pass |
| random | ids | 2 | 19.391 | 4.050 | 0.874 | 22.17 | 4.64 | 0.23 | 0 / 0 | 99.69% | pass |
| random | mask | 4 | 20.811 | 5.384 | 1.288 | 16.24 | 4.18 | 0.25 | 0 / 0 | 99.69% | pass |
| random | ids | 4 | 19.987 | 5.256 | 1.321 | 16.58 | 3.98 | 0.26 | 0 / 0 | 99.69% | pass |
| random | mask | 8 | 20.857 | 9.477 | 1.977 | 10.12 | 4.79 | 0.26 | 0 / 0 | 99.69% | pass |
| random | ids | 8 | 21.130 | 9.896 | 2.170 | 10.03 | 4.56 | 0.21 | 0 / 0 | 99.69% | pass |
| random | mask | 16 | 22.140 | 19.852 | 2.864 | 8.12 | 6.93 | 0.14 | 0 / 0 | 99.69% | pass |
| random | ids | 16 | 23.251 | 20.291 | 2.990 | 8.24 | 6.79 | 0.15 | 0 / 0 | 99.69% | pass |
| clustered | mask | 1 | 11.987 | 1.210 | 0.445 | 23.42 | 2.72 | 0.38 | 0 / 0 | 99.92% | pass |
| clustered | ids | 1 | 12.179 | 1.309 | 0.505 | 19.58 | 2.59 | 0.41 | 0 / 0 | 99.92% | pass |
| clustered | mask | 2 | 22.199 | 3.842 | 0.844 | 23.91 | 4.55 | 0.24 | 0 / 0 | 99.92% | pass |
| clustered | ids | 2 | 19.095 | 3.130 | 0.744 | 25.51 | 4.21 | 0.25 | 0 / 0 | 99.92% | pass |
| clustered | mask | 4 | 19.296 | 4.605 | 1.191 | 17.15 | 3.87 | 0.27 | 0 / 0 | 99.92% | pass |
| clustered | ids | 4 | 20.966 | 5.480 | 1.362 | 15.36 | 4.02 | 0.25 | 0 / 0 | 99.92% | pass |
| clustered | mask | 8 | 30.751 | 16.338 | 3.366 | 10.76 | 4.85 | 0.21 | 0 / 0 | 99.92% | pass |
| clustered | ids | 8 | 42.850 | 18.967 | 3.909 | 11.01 | 4.85 | 0.25 | 0 / 0 | 99.92% | pass |
| clustered | mask | 16 | 43.891 | 30.993 | 3.889 | 9.07 | 7.97 | 0.13 | 0 / 0 | 99.92% | pass |
| clustered | ids | 16 | 27.975 | 22.437 | 2.956 | 9.60 | 7.59 | 0.13 | 0 / 0 | 99.92% | pass |

Each line below counts shapes across both filter forms, five widths and applicable predicates. A failed shape has any query with different result IDs, exact scores, threshold decisions or recall loss. The last column compares native R512 against full refinement.

| Eligible | Shapes | Native R256 minimum recall | Changed vs same | Changed vs full | R512 changed vs full |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | — | 0 | — | — |
| 3 | 10 | 100.00% | 0 | — | — |
| 10000 | 20 | 99.69% | 0 | 0 | 0 |
| ties | 10 | 100.00% | 10 | 0 | 0 |

## Apple M5

Worker peak relative to stock was 1.0026×. First call took 20.65 ms for full refinement and 19.79 ms for the masked candidate. The masked index retained 12,800,000 bytes of packed blocks.

| Filter | Input | B | Same R256 | Full | Masked R256 | Same / masked | Full / masked | p95 ratio | IDs changed vs same / full | Recall | Slice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| random | mask | 1 | 13.187 | 0.970 | 0.372 | 39.33 | 2.61 | 0.32 | 0 / 0 | 99.69% | pass |
| random | ids | 1 | 13.216 | 0.983 | 0.390 | 37.02 | 2.52 | 0.32 | 0 / 0 | 99.69% | pass |
| random | mask | 2 | 25.756 | 2.497 | 0.550 | 47.28 | 4.54 | 0.19 | 0 / 0 | 99.69% | pass |
| random | ids | 2 | 25.261 | 2.486 | 0.557 | 45.00 | 4.46 | 0.20 | 0 / 0 | 99.69% | pass |
| random | mask | 4 | 19.650 | 3.503 | 0.823 | 22.76 | 4.26 | 0.21 | 0 / 0 | 99.69% | pass |
| random | ids | 4 | 18.953 | 3.570 | 0.850 | 20.05 | 4.20 | 0.20 | 0 / 0 | 99.69% | pass |
| random | mask | 8 | 18.583 | 6.867 | 1.490 | 12.01 | 4.61 | 0.20 | 0 / 0 | 99.69% | pass |
| random | ids | 8 | 17.045 | 6.863 | 1.515 | 10.97 | 4.53 | 0.21 | 0 / 0 | 99.69% | pass |
| random | mask | 16 | 17.888 | 13.482 | 2.046 | 8.71 | 6.59 | 0.15 | 0 / 0 | 99.69% | pass |
| random | ids | 16 | 17.912 | 13.495 | 2.061 | 8.68 | 6.55 | 0.15 | 0 / 0 | 99.69% | pass |
| clustered | mask | 1 | 12.912 | 0.948 | 0.341 | 42.52 | 2.78 | 0.33 | 0 / 0 | 99.92% | pass |
| clustered | ids | 1 | 13.075 | 0.972 | 0.352 | 40.31 | 2.76 | 0.34 | 0 / 0 | 99.92% | pass |
| clustered | mask | 2 | 25.945 | 2.394 | 0.489 | 54.10 | 4.90 | 0.20 | 0 / 0 | 99.92% | pass |
| clustered | ids | 2 | 26.049 | 2.420 | 0.521 | 50.61 | 4.64 | 0.20 | 0 / 0 | 99.92% | pass |
| clustered | mask | 4 | 17.686 | 3.410 | 0.724 | 21.57 | 4.71 | 0.22 | 0 / 0 | 99.92% | pass |
| clustered | ids | 4 | 17.102 | 3.423 | 0.750 | 20.16 | 4.57 | 0.22 | 0 / 0 | 99.92% | pass |
| clustered | mask | 8 | 19.251 | 6.826 | 1.392 | 13.78 | 4.90 | 0.21 | 0 / 0 | 99.92% | pass |
| clustered | ids | 8 | 18.277 | 6.702 | 1.383 | 12.98 | 4.85 | 0.21 | 0 / 0 | 99.92% | pass |
| clustered | mask | 16 | 19.859 | 13.256 | 1.766 | 11.17 | 7.50 | 0.14 | 0 / 0 | 99.92% | pass |
| clustered | ids | 16 | 21.066 | 13.321 | 1.822 | 11.69 | 7.31 | 0.16 | 0 / 0 | 99.92% | pass |

Each line below counts shapes across both filter forms, five widths and applicable predicates. A failed shape has any query with different result IDs, exact scores, threshold decisions or recall loss. The last column compares native R512 against full refinement.

| Eligible | Shapes | Native R256 minimum recall | Changed vs same | Changed vs full | R512 changed vs full |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | — | 0 | — | — |
| 3 | 10 | 100.00% | 0 | — | — |
| 10000 | 20 | 99.69% | 0 | 0 | 0 |
| ties | 10 | 100.00% | 10 | 0 | 0 |

20 of 20 ordinary 10K slices passed on both chips before the cutoff-tie test.
