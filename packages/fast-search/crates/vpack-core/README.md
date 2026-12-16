# `vpack-core`

Pure-Rust `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]` by default, with scoped intrinsics under the optional SIMD features) retrieval container and structured rotation core for `fast-search`:

- Zero-copy `.vpack v3` (`RFVP0001`) parser and writer supporting legacy codecs (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `e8q_c4`) plus `osq_2b`/`osq_4b`, `rotMode`, `quantMode`, and `pcaProjection` with a compact zero-`serde_json` header parser.
- Zero-copy `ivf_mmap_v1` (`FSIVFPQ1` / `FSIVFMS1`) shard reader and writer.
- Bit-exact `NumPy` `SeedSequence` + `PCG64` Rademacher signs, legacy `fwht128x2`, and `SGHAQuant` `S`-signed `Q_3` (`rotMode = 1`) and 5-op QR-circulant Paley `H_12` (`rotMode = 2`) rotations.
- Deterministic `MinTopK` (`(-score, id)` tie-breaking) and little-endian `u64` `AllowBitset` filtering.
