# `vpack-wasm`

Safari-safe (`+simd128,-relaxed-simd`) WebAssembly bindings over `vpack-core` for browser dense (`.vpack v3`, Split `1b + 3b` `OSQ-4b`, `IVF-RSLM` + `delta_rad`), sparse (`FSBM0002` BM25, `FSSP0002` `abc`-TAAT), tokenizers (`FSBPE001`, `FSWP0001`), SAFE-QE `FSLUT001`, and `TMM+CC` hybrid rank fusion.

## Cargo Features

- `default = ["sharded", "offline"]` — combined `vpack-core.wasm`
- `sharded` — enables `IvfRslmShardEngine` (`vpack-sharded.wasm`)
- `offline` — enables `VpackIndexHandle` + `StreamingSplitOsqBuilder` (`vpack-offline.wasm`)
- `starse` — opt-in Tier-0 1-bit `StaRSE` support (excluded from default build)
