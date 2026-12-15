# Device-chained L5 index build

**Reject the fs-1x4f candidate.** On M5, chaining GPU rotation directly into L5 encoding improved median end-to-end build speed by 4–6% at the three target shapes. Promotion required 50% for the accurate encoder. The chained fast encoder delivered 1.84–1.88 times stock accurate throughput against a 2.50-times target. Select the existing fast encoder with `l5_encoder="B2_1x1"`.

## M5 build throughput

Each number is the median of three paired ABBA/BAAB rounds with four threads and headroom. Both columns use the current public accurate build as the denominator. The benchmark included normalization, centering, two-pass FWHT, compression, FP16 rerank storage and host result materialization. Inputs were seeded Gaussian vectors. The default dual-grid compander and single-alpha search were identical in both arms.

| Vectors | Dimensions | Chained accurate | Chained fast |
| ---: | ---: | ---: | ---: |
| 20,000 | 384 | 1.056× | 1.837× |
| 50,000 | 512 | 1.044× | 1.873× |
| 50,000 | 1024 | 1.064× | 1.883× |

The candidate preserved every packed word, FP16 scale and bias, rerank vector and FP32 mean for the accurate builds. All 2,641,608 decoded 32D blocks passed `is_in_l5_int`. The smallest cases (0, 1 and 133 rows) retain the existing build path. The three larger cases exercised the chained path.

A second M5 sweep crossed 20K and 50K rows with 384, 512 and 1,024 dimensions. For each encoder it tested chunks sized for one, two or six FP32 rows of workspace per input row, with a 128 MiB nominal budget. The six-buffer calculation is conservative. The one-buffer calculation charges only the input. Each variant used the same encoder for its stock and chained arms and checked identical output codes and scales. Across the 18 accurate comparisons the paired build speed ratio ranged from 1.024 to 1.087. The fast encoder ranged from 1.048 to 1.151. Across both M5 jobs, peak MLX allocation reached 640.1 MiB and swap growth was zero.

## Real FiQA passage quality and build throughput

Each model used 512 held-out queries against its own normalized passage vectors and FP32 exact neighbors. Recall@10 measures overlap with the exact ten. The reranked pass refined 50 candidates using the original FP16 vectors. The fast-build speed column compares the chained fast and stock accurate public builds over three paired rounds on the M4 Pro. The receipt contains the source revision and hashes of the passage and query arrays.

| Model | Passages × dimensions | Raw accurate / fast | Reranked accurate / fast | Fast build speed ratio |
| --- | ---: | ---: | ---: | ---: |
| BGE-small | 20,000 × 384 | 87.36% / 87.27% | 99.90% / 99.90% | 1.766× |
| EmbeddingGemma-2 | 50,000 × 512 | 90.04% / 89.90% | 99.86% / 99.86% | 1.898× |
| PPLX-0.6B | 50,000 × 1024 | 92.48% / 92.36% | 99.98% / 99.98% | 1.927× |

The fast encoder passed both quality gates. Mean raw recall fell 0.117 percentage points against the 0.25-point allowance. Both encoders recovered the same number of exact neighbors after reranking on every corpus.

The repository IR guard passed with zero errors and zero warnings on the production modules and scratch probes. [Inputs, worker settings, memory and individual timed rounds](receipt.json)

The recorded production source is identified by its SHA-256 in the receipt. Run `device_chain.py` and `chunk_sweep.py` in separate M5 headroom benchmark directories. For the real fixtures, run `quality.py MODEL` for each of `bge`, `eg2` and `pplx`, then run `real_build.py` on the same cache. Each script writes `result.json` in its working directory.
