# PQ4D build memory on MS MARCO

The ordinary M5 build of one million 1,024-dimensional MS MARCO vectors used 1,864 MiB of sampled physical footprint with packed10 refinement and 2,588 MiB with FP16. Neither job increased swap. At 100,000 vectors, the original and bounded packed10 builders produced byte-identical output arrays while the sampled physical footprint fell from 1,699 to 529 MiB.

| M5 build | Rows | Seconds | Peak physical MiB | High-water RSS MiB | MLX peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, packed10 | 100,000 | 1.29 | 1,699 | 2,015 | 384 |
| Bounded, packed10 | 100,000 | 1.47 | 529 | 955 | 169 |
| Bounded, packed10 | 250,000 | 3.13 | 749 | 1,640 | 169 |
| Bounded, packed10 | 1,000,000 | 13.20 | 1,864 | 5,641 | 169 |
| Bounded, FP16 | 1,000,000 | 8.46 | 2,588 | 6,367 | 169 |

The table reports one build per configuration at four threads under fast-worker headroom. The worker samples physical footprint, the OS reports peak resident set size (RSS) including mapped input pages, and MLX reports its own allocator peak. Those three measurements describe different aspects of memory use. All measured jobs ended at nominal thermal state with zero swap growth. Build time excludes disk writes and hashing.

## Reproduction and identity

Run `measure.py` with `BUILD_ROWS` and `BUILD_PRECISION` under a four-thread fast-worker benchmark on a machine with the pinned fixture. The script opens the real source NPY file read-only, calls `CompressedVPackIndex.build` with Metal encoding, PQ4D, and eight fitting iterations, and hashes the resulting arrays. It writes results to `result.json`. Each receipt records the source corpus hash, worker payload and bundle hashes, physical footprint, swap, and exact digests of the mean, centroids, compressed codes, scale/bias and requested refinement. The million-row in-memory outputs contain 1,414,004,352 bytes with packed10 or 2,180,004,352 with FP16. File headers and record IDs are added by the separate v3 writer.

The original builder is commit `f7212241bc91682f25224c3b677cda48f5df9842`. The bounded version is `62681dab49467dc7a3ab4c0214326e4bf9d68fe0`. The change retains the same random sample of 65,536 four-coordinate blocks and the same seeded centroid fitting. Bounded preprocessing and encoding write directly to final arrays. The small-input and bounded-input paths also have byte-for-byte parity tests for CPU, Metal, both refinement choices, ragged input, and zero rows.
