# PQ4D build memory on MS MARCO

The bounded builder preserved every measured output byte at one million 1,024-dimensional MS MARCO passages on both Macs. On the M4 Pro, direct original and bounded builds reduced peak physical footprint from 9,985 to 1,853 MiB with packed10 and from 10,692 to 2,606 MiB with FP16. On the M5, the bounded builder used 1,864 MiB with packed10 and 2,588 MiB with FP16. Every job reported zero swap growth.

| Machine | Build | Refinement | Rows | Seconds | Peak physical MiB | High-water RSS MiB | MLX peak MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| M4 Pro | Original | packed10 | 250,000 | 2.03 | 2,922 | 3,941 | 384 |
| M4 Pro | Original | fp16 | 250,000 | 1.34 | 3,327 | 4,110 | 384 |
| M4 Pro | Bounded | fp16 | 250,000 | 1.47 | 980 | 1,817 | 169 |
| M4 Pro | Original | packed10 | 1,000,000 | 13.17 | 9,985 | 13,729 | 384 |
| M4 Pro | Bounded | packed10 | 1,000,000 | 8.02 | 1,853 | 5,640 | 169 |
| M4 Pro | Original | fp16 | 1,000,000 | 4.92 | 10,692 | 14,435 | 384 |
| M4 Pro | Bounded | fp16 | 1,000,000 | 5.23 | 2,606 | 6,364 | 169 |
| M5 | Original | packed10 | 100,000 | 1.29 | 1,699 | 2,015 | 384 |
| M5 | Bounded | packed10 | 100,000 | 1.47 | 529 | 955 | 169 |
| M5 | Original | packed10 | 250,000 | 3.40 | 3,092 | 4,001 | 384 |
| M5 | Bounded | packed10 | 250,000 | 3.13 | 749 | 1,640 | 169 |
| M5 | Bounded | packed10 | 1,000,000 | 13.20 | 1,864 | 5,641 | 169 |
| M5 | Bounded | fp16 | 1,000,000 | 8.46 | 2,588 | 6,367 | 169 |


The table reports one ordinary Metal-backed build per configuration at four threads under fast-worker headroom. The worker samples physical footprint, the OS reports high-water resident set size (RSS) including mapped input pages, and MLX reports its own allocator peak. Build times exclude writing and hashing the final arrays. The M4 Pro ran in fair thermal state and the M5 ran in nominal thermal state.

## Output identity

The old and bounded builds produced identical SHA-256 digests on the same chip for the mean, centroids, codes, scale and bias, and document refinement. FP16 adds one output array. Packed10 adds high bits, low bits and row scales. Compare the per-array digests in each receipt. M4 Pro and M5 centroids can differ after Metal training. The relevant baseline is the original builder on each chip.

M4 Pro measurements include direct original-versus-bounded comparisons at 250K FP16 and 1M FP16 and packed10. The M5 measurements include direct original-versus-bounded comparisons at 100K and 250K packed10. At 250K, the bounded builder used 75.8% less peak physical memory and reproduced all seven output-array hashes. For the million-row M5 equivalence check, the original rotation and centroid fitter used a temporary disk-backed array to fit alongside other jobs. That legacy reference produced all eight unique final array hashes for the two refinement formats. Its receipt is `staged-original-M5-1000000.json`. This check establishes the original output bytes. The table gives peak footprint and elapsed time only for ordinary builds.

## Reproduction

Run `measure.py` with `BUILD_ROWS` and `BUILD_PRECISION` under a four-thread fast-worker benchmark on a machine with the pinned fixture. It opens the source NPY file read-only, calls `CompressedVPackIndex.build` with Metal encoding, PQ4D and eight fitting iterations, and hashes the output. Each JSON receipt contains the corpus hash, worker bundle and command digests, swap, physical footprint and per-array SHA-256 digests. The million-row in-memory outputs contain 1,414,004,352 bytes with packed10 or 2,180,004,352 with FP16. The separate v3 writer adds file headers and record IDs.

The original source is `f7212241bc91682f25224c3b677cda48f5df9842`. The bounded version is `62681dab49467dc7a3ab4c0214326e4bf9d68fe0`. It retains the same random sample of 65,536 four-coordinate blocks and seeded centroid fitting. Bounded preprocessing and encoding write directly into the final output buffers. The small-input and bounded-input paths have byte-for-byte tests for CPU, Metal, both refinement choices, ragged input and zero rows. `staged_legacy.py` reproduces the legacy reference using the original 16,384-row Metal rotation, fitter, and a single temporary 3.82 GiB array.

## Native Linux x86-64 CPU build

On 100K Cohere passages, the original bounded CPU builder changed the FP32 centroids because gathering sparse training rows changed the shape of the OpenBLAS matrix multiplication. The corrected builder rotates the original row groups before gathering the sample. It reproduced all five ordinary FP16 index array hashes on native x86-64.

| CPU build | Seconds | Peak RSS (MiB) | Arrays matching the ordinary build |
| --- | ---: | ---: | ---: |
| Ordinary | 14.32 | 1,771 | 5/5 |
| Previous bounded | 13.27 | 1,028 | 4/5 |
| Corrected bounded | 17.77 | 1,073 | 5/5 |

Each build ran once in a fresh child process with four threads and headroom. The corrected build reduced peak RSS by 39% and took 24% longer than the ordinary build. [Build times and array hashes](../../docs/benchmarks/vpack_linux_x86_avx2_headroom.json)
