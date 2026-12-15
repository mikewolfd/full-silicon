# `vpack-enc-wasm`

Lazy-loaded Safari-safe (`+simd128,-relaxed-simd`) Zero-ORT WebAssembly Tier-1 `.fsq1` query encoder targeting `<= 80 KB` gzipped and `<= 15 ms` single-threaded `S=32` inference.

Supports the Wave-1C H3 Champion (`4L H=384` INT8 body + factorized `INT4-g64` + `H_64` embeddings + `cls_mean_gated` `residual_mlp -> 256D` + `FSWP0001` WordPiece) as well as `swiglu_2_67h`, `rmsnorm`/`pre`, `rope`, `FSBPE001`, and `vocab_remap_u32`.
