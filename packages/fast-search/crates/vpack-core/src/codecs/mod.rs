//! Compressed dense vector codecs, Stage-2 rerankers, and `IVF-RSLM` shard engines.
//!
//! Covers `osq_2b` (`fastscan_32`), `osq_4b` (`nibble_packed`, `quantMode = 0/1/2`),
//! `fs-mkbo` streaming Split `1b MSB + 3b LSB`, `pq4d_c16` with `fs-nund` `band_quic`
//! boundary-band polish, `gw1b_fwht` (`1bQ`/`4bQ`), `FP16`/`Packed10`/`Grouped9`
//! Stage-2 rerankers, and `FSRSLM01` `IVF-RSLM` with `fs-uwa1` `delta_rad`.

// Rust guideline compliant 2026-02-21

pub mod cone;
pub mod gw1b;
pub mod index;
pub mod ivf_rslm;
pub mod osq;
pub mod pq4d;
pub mod rerank;
pub mod split_osq;
