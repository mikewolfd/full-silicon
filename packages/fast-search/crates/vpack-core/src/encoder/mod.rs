//! Query encoder runtimes for `.fsq1` (`Tier1Encoder` and opt-in `StarseEncoder`).
//!
//! - `transformer` (feature `query-enc`): Safari-safe `wasm32-simd128` + scalar
//!   Tier-1 Transformer (`INT8` & `INT4-g64` + `H_64`).
//! - `starse` (opt-in feature `starse`): Tier-0 1-bit `StaRSE` static dense encoder
//!   (excluded from default `vpack-core.wasm` after Wave-1C H4 kill).

// Rust guideline compliant 2026-02-21

#[cfg(feature = "starse")]
pub mod starse;
#[cfg(feature = "query-enc")]
pub mod transformer;
