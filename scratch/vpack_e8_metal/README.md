# M5 E8 Metal Stage-0 decision · fs-08j3

The original Stage-0 decision kept the shipped encoder and single-query scorer. A subsequent end-to-end study promoted the corrected encoder as an opt-in. [Public build measurements](../../docs/benchmarks/vpack_e8_fused_public_build_headroom.json)

The fastest initial prototype changed packed codes on tied inputs and occasionally changed FP16 scale or bias by one representable step. Its 24–37× encoding gain on ordinary embeddings does not satisfy the index compatibility requirement. The scorer met the accuracy requirement and missed both speed thresholds.

## Encoder

Each real-embedding sample uses the first 1,024 rows, centered and rotated with the production FWHT. The input is BGE-small FiQA (384D), the first 512 coordinates of EmbeddingGemma-2 LegalBench subchunks, or full 1,024D FastPplx LegalBench subchunks. The primary benchmark times encoding and materializing both outputs. It excludes centering, rotation, and I/O.

| Fused SIMD encoder | BGE | EmbeddingGemma-2 | FastPplx |
| --- | ---: | ---: | ---: |
| Median speed relative to shipped Metal | 24.47× | 29.82× | 36.85× |
| Changed code words or FP16 fields vs shipped Metal | 0 | 0 | 0 |
| Signal-to-quantization-noise change vs CPU (dB) | 0 | 0 | 0 |

All sampled packed codes had even D8 parity. One EmbeddingGemma FP16 field differed from the CPU encoder. The shipped Metal encoder had the same field value as the prototype.

The separate seed-640 fixture uses 8,193 rows at each of five dimensions, covering signed zeros, tiny magnitudes, tied quantization choices, ordinary random inputs and a partial final input chunk. Counts below are rows with a differing field against shipped Metal.

| Candidate | Code differences | Scale differences | Bias differences |
| --- | ---: | ---: | ---: |
| Fused SIMD reductions | 13 | 1 | 2 |
| Fused, ordered reductions | 9 | 2 | 3 |
| Single GPU lattice search with reference MLX reductions | 9 | 0 | 0 |

The last attempt preserves metadata yet changes nine codes. It reached 8.25×, 8.87× and 9.96× on the three real samples, below the 15× floor. The raw receipt identifies the differing row indices and dimensions.

## Encoder rounding investigation

The fastest byte-compatible candidate achieved 10.41× on BGE, 13.03× on EmbeddingGemma and 19.41× on FastPplx. The candidate missed the original 15× gate on two of the three fixtures. These measurements cover 1,024 rows per model and include host materialization.

The original nine differences came from choosing between two nearly equidistant E8 cosets. Both implementations chose identical corrected D8 coordinates on every traced block. MLX computes each squared residual using precise power, then adds its eight terms in coordinate order. Ordinary Metal multiplication changed the last bits of 49,408 of 131,072 sampled terms. Metal's precise power with a runtime exponent matched every term. On one seed-640 tie the shipped distances were 0.8341607451 and 0.8341606855. The original fused calculation rounded both to the lower value and chose the first coset.

Scale and bias differed for a separate reason. The fused kernel reduced the row norm and dot product in a different order. On one 512D row, both encoders selected the same packed codes. The shipped scale (0.05021667853) and the fused scale (0.05021666735) fell on opposite sides of the FP16 midpoint (0.05021667480). The two bias discrepancies also landed on opposite rounding outcomes. Computing these fields with MLX on the selected code recovered the original binary16 values.

| Corrected candidate | BGE | EmbeddingGemma | FastPplx | Changed stress rows | Spill bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Batched alpha reductions in MLX | 6.93× | 7.64× | 8.35× | 0 | 16 |
| Fused selection with guarded alpha comparison | 10.31× | 11.76× | 18.29× | 0 | 16 |
| Threadgroup row reduction and precise power | 13.60× | 15.18× | 18.65× | 1 | 32 |
| Fused selection with coset and alpha fallback | 10.41× | 13.03× | 19.41× | 0 | 0 |

All four candidates reproduced the codes and both FP16 fields on the real samples. The stress sweep had 122,895 rows across five dimensions and three independent seeds. The fourth candidate also matched all 65,285 row comparisons around FP16 midpoints, adjacent FP32 values, GPU dispatch boundaries and chunk tails. Its main and fallback kernels reported zero field-14 spill bytes at all five dimensions. Only 3 BGE rows and 9 rows from each of the other samples took the slower fallback. The corrected encoder's additional launches and host flag read still cost enough on small batches to miss the gate. [Per-round measurements and exact parity cases](m5_corrected.json)

Reproduce the corrected runs from this directory on M5 using four threads and headroom. The real fixture has the same inputs described below.

```sh
python trace_ties.py
python trace_power.py
python trace_metadata.py
python assess.py fast_exact_fma real.npz
python boundaries.py
python audit_exact.py
```

## Scorer

The register-only scorer agreed with the CPU reference within 5.97e-8 for every tested shape. The matrix spans 0, 1, 133 and 262,144 rows at 128, 384, 512, 768 and 1,024 dimensions. The large input allocates all rows and repeats 256 seeded code/metadata pairs. At 262,144 rows the median paired speed ratio was 1.068× at 512D and 1.015× at 1,024D. Effective traffic, counting code and metadata bytes, reached 32.9 and 60.5 GB/s. The gates were 1.12× and 112 GB/s at both dimensions.

## Reproduction

Run each probe using fast-worker on M5 with the bench profile, four CPU threads and headroom. Set PYTHONPATH to include the repository's fast-shared package sources. Prepare real.npz with NumPy arrays named bge_fiqa, embeddinggemma_legal_512 and pplx_legal. Use corpus.npy from the FiQA BGE fixture and emb2_lb1_sub_vecs / lb1_sub_vecs from the cached EmbeddingGemma / FastPplx LegalBench fixture. Select rows and coordinates as described above.

```sh
python probe.py real.npz result.json
python edges.py
python variants.py ordered real.npz ordered.json
python variants.py resolved real.npz resolved.json
```

Source-level field-14 audits compiled every distinct kernel/dimension on M5. Each reported zero spill bytes and passed constant-pointer validation. The four worker receipts recorded nominal thermals and zero swap growth. Throughput uses the median of three paired ABBA/BAAB rounds. The canonical worker measurements are in [m5_receipts.json](m5_receipts.json).
