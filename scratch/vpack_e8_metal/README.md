# M5 E8 Metal Stage-0 decision · fs-08j3

Keep the shipped encoder and single-query scorer. The fastest prototype changed packed codes on tied inputs and occasionally changed FP16 scale or bias by one representable step. Its 24–37× encoding gain on ordinary embeddings does not satisfy the index compatibility requirement. The scorer met the accuracy requirement and missed both speed thresholds.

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
