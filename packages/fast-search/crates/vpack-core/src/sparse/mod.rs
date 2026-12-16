//! 2-plane sparse retrieval (`FSBM0002`, `FSSP0002`), zero-regex tokenizers, SAFE-QE, and fusion.
//!
//! Shares one bit-exact posting codec (`postings.rs`) across `FSBM0002` BM25 and
//! `FSSP0002` learned-sparse engines, plus `#![no_std]` `FSBPE001` BPE,
//! `FSWP0001` `WordPiece`, `SPARSEUP-Doc` + `FSLUT001` SAFE-QE (`max`-only), and
//! `TMM+CC` hybrid rank fusion.

// Rust guideline compliant 2026-02-21

pub mod bm25;
pub mod fssp2;
pub mod fusion;
pub mod lut_max;
pub mod postings;
pub mod tokenizer_bpe;
pub mod tokenizer_wp;
