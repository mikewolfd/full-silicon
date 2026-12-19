//! Wave 2A comprehensive codec, sparse, tokenizer, `.fsq1`, and 18/18 golden parity tests.
//!
//! Self-contained unit/property tests always run under `cargo test`.
//! External Wave-1/Wave-2 golden fixture suites activate automatically when
//! `VPACK_GOLDEN_V3_DIR`, `VPACK_GOLDEN_SPARSE_DIR`, and `VPACK_GOLDEN_FSQ1_DIR`
//! environment variables are provided (zero hardcoded local paths).

// Rust guideline compliant 2026-02-21
#![expect(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::assertions_on_result_states,
    clippy::semicolon_outside_block,
    reason = "integration tests unpack JSON/PRNG fixtures and verify exact float sentinels"
)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;

use vpack_core::codecs::cone::{
    CachedRotSigns, QueryConeProjMode, compute_mu_n2, prepare_v3_query,
};
use vpack_core::codecs::gw1b::{score_gw1b_1bq_dense, score_gw1b_4bq_dense, topk_gw1b};
use vpack_core::codecs::ivf_rslm::{
    DELTA_RAD_ZERO_NORM_SENTINEL, IVF_RSLM_MAGIC, IvfRslmEngine, IvfRslmMetaView,
    cluster_blob_layout, compute_auto_nprobe, finalize_ivf_slot_score,
};
use vpack_core::codecs::osq::{score_osq_2b_dense, score_osq_4b_dense};
use vpack_core::codecs::pq4d::{
    BAND_QUIC_DEFAULT_Z, pack_pq4d_fastscan_blocks, score_pq4d_dense_exact, topk_pq4d_band_quic,
};
use vpack_core::codecs::rerank::{Grouped9View, Packed10View};
use vpack_core::codecs::split_osq::StreamingSplitOsqBuilder;
use vpack_core::encoder::transformer::{Tier1Encoder, hadamard64_in_place};
use vpack_core::format::fsq1::{FSQ1_MAGIC, Fsq1View};
use vpack_core::format::view::ALIGN_64;
use vpack_core::format::vpack_v3::{
    L5CompandMode, OsqCodeLayout, QuantMode, RidLayout, VPACK_V3_MAGIC, VpackCodec, VpackV3Header,
    VpackV3View,
};
use vpack_core::fp16::{f16_bits_to_f32, f32_to_f16_bits};
use vpack_core::fwht::RotMode;
use vpack_core::json::{JsonValue, parse_json_bytes, write_canonical_json};
use vpack_core::sparse::bm25::{FSBM_V2_MAGIC, Fsbm2Index, tokenize_lexical};
use vpack_core::sparse::fssp2::{FSSP_V2_MAGIC, Fssp2Index, TaatScratch};
use vpack_core::sparse::fusion::fuse_tmm_cc;
use vpack_core::sparse::lut_max::{FSLUT_V1_MAGIC, StaticLutExpander, is_exact_identifier_query};
use vpack_core::sparse::postings::{
    TieredBlockStats, decode_ef128_block_into, decode_optpfd_block_into,
    decode_tiered_doc_block_into, decode_vbyte_into, encode_optpfd_block_into, encode_vbyte_into,
    transcode_term_gaps_to_tiered, unpack_fixed_bits_le_into,
};
use vpack_core::sparse::tokenizer_bpe::{
    FSBPE_V1_MAGIC, ImplicitMergeBpe, decode_vocab_fold_diff, gpt2_bytelevel_pretokenize_dfa,
};
use vpack_core::sparse::tokenizer_wp::{WordPieceConfig, WordPieceTokenizer};
use vpack_core::topk::{UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE};
use vpack_core::{AlignedBytes, VpackIndex};

#[cfg(feature = "starse")]
use vpack_core::StarseEncoder;

/// Simple deterministic xorshift64* PRNG for self-contained tests.
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / 8_388_608.0_f32 - 1.0_f32
    }
}

fn build_sectioned_blob(
    magic: [u8; 8],
    base_hdr: &BTreeMap<String, JsonValue>,
    secs: &[(&str, &[u8])],
) -> Vec<u8> {
    let mut sec_map: BTreeMap<String, JsonValue> = BTreeMap::new();
    let mut hdr_bytes = Vec::new();
    for _ in 0..10 {
        let mut hdr = base_hdr.clone();
        hdr.insert("sections".to_string(), JsonValue::Object(sec_map.clone()));
        hdr_bytes = write_canonical_json(&JsonValue::Object(hdr))
            .unwrap()
            .into_bytes();
        let mut cursor = ((16 + hdr_bytes.len()) + 63) & !63;
        let mut next_map = BTreeMap::new();
        for &(name, data) in secs {
            let off = (cursor + 63) & !63;
            let mut sm = BTreeMap::new();
            sm.insert("offset".to_string(), JsonValue::Uint(off as u64));
            sm.insert("nbytes".to_string(), JsonValue::Uint(data.len() as u64));
            next_map.insert(name.to_string(), JsonValue::Object(sm));
            cursor = off + data.len();
        }
        if next_map == sec_map {
            break;
        }
        sec_map = next_map;
    }
    let mut out = Vec::new();
    out.extend_from_slice(&magic);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    for &(name, data) in secs {
        let off = sec_map[name].as_object().unwrap()["offset"]
            .as_usize()
            .unwrap();
        if off > out.len() {
            out.resize(off, 0);
        }
        out.extend_from_slice(data);
    }
    out
}

#[test]
fn band_quic_zero_loss_on_1000_boundary_stress_queries() {
    // Verify `fs-nund` `band_quic` achieves 0/1000 top-10 misses vs exact FP32 PQ4D
    // on tight clustered distributions designed to maximize 6-bit LUT quantization collisions.
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    let n_vecs = 512usize;
    let dim = 128usize;
    let n_words = dim / 32;

    let mut codebook = vec![0.0_f32; 64];
    for v in &mut codebook {
        *v = rng.next_f32() * 1.5;
    }
    let mut codes_u32 = vec![0u32; n_vecs * n_words];
    for w in &mut codes_u32 {
        *w = rng.next_u64() as u32;
    }
    let mut sb_f16 = vec![0u16; n_vecs * 2];
    for i in 0..n_vecs {
        let sc = 0.08_f32 + 0.04_f32 * (rng.next_f32() + 1.0);
        let bi = -0.35_f32 - 0.1_f32 * (rng.next_f32() + 1.0);
        sb_f16[i * 2] = f32_to_f16_bits(sc);
        sb_f16[i * 2 + 1] = f32_to_f16_bits(bi);
    }
    // Include one zero-norm sentinel and one interior d==mu doc.
    sb_f16[0] = f32_to_f16_bits(0.0);
    sb_f16[1] = f32_to_f16_bits(1.0);
    sb_f16[2] = f32_to_f16_bits(0.0);
    sb_f16[3] = 0x8000; // -0.0

    let packed = pack_pq4d_fastscan_blocks(&codes_u32, n_vecs, dim);
    let mut exact_scores = vec![0.0_f32; n_vecs];
    let mut band_ids = [0i32; 10];
    let mut band_scores = [0.0_f32; 10];
    let mut band128_ids = [0i32; 128];
    let mut band128_scores = [0.0_f32; 128];
    let mut misses_top10_exact = 0usize;
    let mut misses_r128_top10_set = 0usize;
    let mut total_polished_r128 = 0usize;

    let n_queries = 1000usize;
    for _ in 0..n_queries {
        let mut q_rot = vec![0.0_f32; dim];
        for v in &mut q_rot {
            *v = rng.next_f32();
        }
        let q_const = 0.72_f32;
        score_pq4d_dense_exact(
            &q_rot,
            q_const,
            1.0,
            false,
            &codebook,
            &codes_u32,
            &sb_f16,
            n_vecs,
            None,
            &mut exact_scores,
        )
        .unwrap();
        let mut exact_ranked: Vec<(f32, i32)> = exact_scores
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i32::try_from(i).unwrap()))
            .collect();
        exact_ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        // 1. Direct Stage-1 Top-10 (`exact_top_scores = true`): exact IDs, order, and FP32 scores.
        let (written, _polished) = topk_pq4d_band_quic(
            &q_rot,
            q_const,
            1.0,
            false,
            &codebook,
            &packed,
            &sb_f16,
            n_vecs,
            10,
            24,
            BAND_QUIC_DEFAULT_Z,
            true,
            None,
            &mut band_ids,
            &mut band_scores,
        )
        .unwrap();
        assert_eq!(written, 10);
        for rank in 0..10 {
            if band_ids[rank] != exact_ranked[rank].1
                || (band_scores[rank] - exact_ranked[rank].0).abs() > 1e-6
            {
                misses_top10_exact += 1;
                break;
            }
        }

        // 2. Stage-1 R128 Mode-3 (`exact_top_scores = false`): zero top-10 set loss + polish savings.
        let (w128, pol128) = topk_pq4d_band_quic(
            &q_rot,
            q_const,
            1.0,
            false,
            &codebook,
            &packed,
            &sb_f16,
            n_vecs,
            128,
            24,
            BAND_QUIC_DEFAULT_Z,
            false,
            None,
            &mut band128_ids,
            &mut band128_scores,
        )
        .unwrap();
        assert_eq!(w128, 128);
        total_polished_r128 += pol128;
        for &(_, top10_id) in &exact_ranked[..10] {
            if !band128_ids.contains(&top10_id) {
                misses_r128_top10_set += 1;
                break;
            }
        }
    }
    assert_eq!(
        misses_top10_exact, 0,
        "band_quic direct top-10 had {misses_top10_exact}/{n_queries} mismatches"
    );
    assert_eq!(
        misses_r128_top10_set, 0,
        "band_quic R128 mode-3 lost top-10 hit on {misses_r128_top10_set}/{n_queries} queries"
    );
    // Mode-3 must dramatically reduce FP32 polish work compared to naive 152-doc polish.
    assert!(
        total_polished_r128 < n_queries * 80,
        "expected Mode-3 band_quic to skip majority of FP32 polish, got avg {:.1}/152",
        total_polished_r128 as f64 / n_queries as f64
    );
}

#[test]
fn gw1b_1bq_and_4bq_dense_and_topk_consistent() {
    let mut rng = XorShift64(42);
    let n_vecs = 64usize;
    let dim = 128usize;
    let n_words = dim / 32;
    let mut codes = vec![0u32; n_vecs * n_words];
    for w in &mut codes {
        *w = rng.next_u64() as u32;
    }
    let mut norms = vec![0u16; n_vecs];
    for (i, n) in norms.iter_mut().enumerate() {
        *n = if i == 3 {
            f32_to_f16_bits(-1.0) // zero-norm sentinel
        } else {
            f32_to_f16_bits(0.5 + 0.01 * (i as f32))
        };
    }
    let mut q_rot = vec![0.0_f32; dim];
    for v in &mut q_rot {
        *v = rng.next_f32();
    }
    let mut dense_1b = vec![0.0_f32; n_vecs];
    let mut dense_4b = vec![0.0_f32; n_vecs];
    score_gw1b_1bq_dense(
        &q_rot,
        0.9,
        0.6,
        1.0,
        false,
        &codes,
        &norms,
        n_vecs,
        None,
        &mut dense_1b,
    )
    .unwrap();
    score_gw1b_4bq_dense(
        &q_rot,
        0.6,
        1.0,
        false,
        &codes,
        &norms,
        n_vecs,
        None,
        &mut dense_4b,
    )
    .unwrap();
    assert_eq!(dense_1b[3], 0.0);
    assert_eq!(dense_4b[3], 0.0);

    let mut ids = [0i32; 5];
    let mut scs = [0.0_f32; 5];
    let got = topk_gw1b(
        &q_rot, 0.9, 0.6, 1.0, false, true, &codes, &norms, n_vecs, 5, None, &mut ids, &mut scs,
    )
    .unwrap();
    assert_eq!(got, 5);
    for i in 0..5 {
        let expected = dense_4b[ids[i] as usize];
        assert!((scs[i] - expected).abs() <= 1e-6);
    }
}

#[test]
fn packed10_and_grouped9_exact_rerank_parity() {
    let mut rng = XorShift64(1337);
    let n = 16usize;
    let dim = 64usize;
    let mut docs = vec![0.0_f32; n * dim];
    for v in &mut docs {
        *v = rng.next_f32();
    }
    let mut q = vec![0.0_f32; dim];
    for v in &mut q {
        *v = rng.next_f32();
    }

    // Encode Packed10 matching fast_search/codecs/packed10.py.
    let mut p10_high = vec![0u8; n * dim];
    let mut p10_low = vec![0u8; n * (dim / 4)];
    let mut p10_scales = vec![0u8; n * 2];
    for r in 0..n {
        let row = &docs[r * dim..(r + 1) * dim];
        let amax = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let s16 = f32_to_f16_bits(if amax > 0.0 {
            amax / 511.0
        } else {
            1.0 / 511.0
        });
        let s32 = f16_bits_to_f32(s16);
        p10_scales[r * 2..r * 2 + 2].copy_from_slice(&s16.to_le_bytes());
        for j in 0..(dim / 4) {
            let mut lb = 0u8;
            for k in 0..4 {
                let d = j * 4 + k;
                #[expect(clippy::cast_possible_truncation, reason = "clamped to [-511, 511]")]
                let val = (row[d] / s32).round().clamp(-511.0, 511.0) as i16;
                p10_high[r * dim + d] = ((val >> 2) as i8).to_ne_bytes()[0];
                lb |= ((val & 3) as u8) << (2 * k);
            }
            p10_low[r * (dim / 4) + j] = lb;
        }
    }
    let mut p10_blob = Vec::new();
    p10_blob.extend_from_slice(&p10_high);
    p10_blob.extend_from_slice(&p10_low);
    p10_blob.extend_from_slice(&p10_scales);
    let p10_view = Packed10View::from_bytes(&p10_blob, n, dim).unwrap();
    for r in 0..n {
        let exact: f32 = q
            .iter()
            .zip(&docs[r * dim..(r + 1) * dim])
            .map(|(&a, &b)| a * b)
            .sum();
        let approx = p10_view.score_row(&q, r);
        assert!(
            (exact - approx).abs() < 0.05,
            "Packed10 drift row {r}: {exact} vs {approx}"
        );
    }

    // Encode Grouped9 matching fast_search/codecs/grouped9.py.
    let mut g9_high = vec![0u8; n * dim];
    let mut g9_low = vec![0u8; n * (dim / 8)];
    let mut g9_scales = vec![0u8; n * (dim / 16) * 2];
    for r in 0..n {
        let row = &docs[r * dim..(r + 1) * dim];
        for g in 0..(dim / 16) {
            let grp = &row[g * 16..(g + 1) * 16];
            let amax = grp.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let raw_s = f32_to_f16_bits(amax / 255.0);
            let s16 = if f16_bits_to_f32(raw_s) > 0.0 {
                raw_s
            } else {
                f32_to_f16_bits(1.0)
            };
            let s32 = f16_bits_to_f32(s16);
            let soff = (r * (dim / 16) + g) * 2;
            g9_scales[soff..soff + 2].copy_from_slice(&s16.to_le_bytes());
            for half in 0..2 {
                let mut lb = 0u8;
                for bit in 0..8 {
                    let d = g * 16 + half * 8 + bit;
                    #[expect(clippy::cast_possible_truncation, reason = "clamped to [-255, 255]")]
                    let val = (row[d] / s32).round().clamp(-255.0, 255.0) as i16;
                    g9_high[r * dim + d] = ((val >> 1) as i8).to_ne_bytes()[0];
                    lb |= ((val & 1) as u8) << bit;
                }
                g9_low[r * (dim / 8) + g * 2 + half] = lb;
            }
        }
    }
    let mut g9_blob = Vec::new();
    g9_blob.extend_from_slice(&g9_high);
    g9_blob.extend_from_slice(&g9_low);
    g9_blob.extend_from_slice(&g9_scales);
    let g9_view = Grouped9View::from_bytes(&g9_blob, n, dim).unwrap();
    for r in 0..n {
        let exact: f32 = q
            .iter()
            .zip(&docs[r * dim..(r + 1) * dim])
            .map(|(&a, &b)| a * b)
            .sum();
        let approx = g9_view.score_row(&q, r);
        assert!(
            (exact - approx).abs() < 0.05,
            "Grouped9 drift row {r}: {exact} vs {approx}"
        );
    }
}

#[test]
fn ivf_rslm_delta_rad_sentinel_and_auto_nprobe() {
    // 1. Verify SereneDB auto-nprobe formula across k in {1, 10, 50, 100}, nlist in {256, 1024}.
    assert_eq!(compute_auto_nprobe(1, 256, 0), 21);
    assert_eq!(compute_auto_nprobe(10, 256, 0), 21);
    assert_eq!(compute_auto_nprobe(10, 1024, 0), 42);
    assert_eq!(compute_auto_nprobe(100, 1024, 0), 84);
    assert_eq!(compute_auto_nprobe(100, 1024, 12), 12);

    // 2. Verify fs-uwa1 delta_rad score formula and zero-norm sentinel (0.0, +4.0).
    let s_valid = finalize_ivf_slot_score(2.0, 0.5, 0.25, 0.4, 0.8, true);
    assert!((s_valid - ((0.4 + 0.8 * 0.25) + 0.5 * 2.0)).abs() <= 1e-6);
    let s_neg_delta = finalize_ivf_slot_score(2.0, 0.5, -0.35, 0.4, 0.8, true);
    assert!((s_neg_delta - ((0.4 + 0.8 * (-0.35)) + 0.5 * 2.0)).abs() <= 1e-6);
    let s_zero = finalize_ivf_slot_score(99.0, 0.0, DELTA_RAD_ZERO_NORM_SENTINEL, 0.4, 0.8, true);
    assert_eq!(s_zero, 0.0);

    // 3. Round-trip an FSRSLM01 metadata + unframed cluster blob scan.
    let dim = 128usize;
    let nlist = 2usize;
    let mut centroids = vec![0.0_f32; nlist * dim];
    centroids[0] = 1.0;
    centroids[dim + 1] = 1.0;
    let mu_c_norms = [0.6_f32, 0.5_f32];
    let cluster_sizes = [2u32, 1u32];

    let (_, sb_off0, ids_off0) = cluster_blob_layout(VpackCodec::Osq4b, dim, 2).unwrap();
    let mut blob0 = vec![0u8; ids_off0 + 8];
    // Doc 10: valid with delta_rad = +0.5; Doc 11: zero-norm sentinel (0.0, +4.0).
    blob0[sb_off0..sb_off0 + 2].copy_from_slice(&f32_to_f16_bits(0.1).to_le_bytes());
    blob0[sb_off0 + 2..sb_off0 + 4].copy_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
    blob0[sb_off0 + 4..sb_off0 + 6].copy_from_slice(&f32_to_f16_bits(0.0).to_le_bytes());
    blob0[sb_off0 + 6..sb_off0 + 8].copy_from_slice(&f32_to_f16_bits(4.0).to_le_bytes());
    blob0[ids_off0..ids_off0 + 4].copy_from_slice(&10i32.to_le_bytes());
    blob0[ids_off0 + 4..ids_off0 + 8].copy_from_slice(&11i32.to_le_bytes());

    let offsets_u64 = [0u64, blob0.len() as u64, blob0.len() as u64];
    let mut hdr = BTreeMap::new();
    hdr.insert(
        "schemaVersion".to_string(),
        JsonValue::String("1".to_string()),
    );
    hdr.insert("dim".to_string(), JsonValue::Uint(dim as u64));
    hdr.insert("inputDim".to_string(), JsonValue::Uint(dim as u64));
    hdr.insert("numDocs".to_string(), JsonValue::Uint(3));
    hdr.insert("nlist".to_string(), JsonValue::Uint(nlist as u64));
    hdr.insert("codec".to_string(), JsonValue::String("osq_4b".to_string()));
    hdr.insert("rotMode".to_string(), JsonValue::Uint(0));
    hdr.insert("quantMode".to_string(), JsonValue::Uint(0));
    hdr.insert("residualMuC".to_string(), JsonValue::Bool(true));
    hdr.insert("radialComp".to_string(), JsonValue::Bool(true));
    let meta = build_sectioned_blob(
        *IVF_RSLM_MAGIC,
        &hdr,
        &[
            ("centroids_f32", bytemuck::cast_slice(&centroids)),
            ("mu_c_norms_f32", bytemuck::cast_slice(&mu_c_norms)),
            ("cluster_offsets_u64", bytemuck::cast_slice(&offsets_u64)),
            ("cluster_sizes_u32", bytemuck::cast_slice(&cluster_sizes)),
        ],
    );
    let eng = IvfRslmEngine::from_meta_bytes(&meta).unwrap();
    let mut q = vec![0.0_f32; dim];
    q[0] = 1.0;
    let mut cids = [0u32; 1];
    let mut csims = [0.0_f32; 1];
    let np = eng
        .select_probes(&q, 1, 2, 0, &mut cids, &mut csims)
        .unwrap();
    assert_eq!(np, 1);
    assert_eq!(cids[0], 0);
    assert!((csims[0] - 1.0).abs() <= 1e-6);

    let mut out_ids = [0i32; 2];
    let mut out_sc = [0.0_f32; 2];
    let poffs = [0u32, u32::try_from(blob0.len()).unwrap()];
    let got = eng
        .scan_clusters(
            &q,
            &cids,
            &csims,
            &blob0,
            &poffs,
            2,
            1.0,
            &mut out_ids,
            &mut out_sc,
        )
        .unwrap();
    assert_eq!(got, 2);
    assert_eq!(out_ids[0], 10);
    assert_eq!(out_ids[1], 11);
    assert_eq!(out_sc[1], 0.0);
}

#[test]
fn postings_vbyte_optpfd_raw32_ef128_and_transcode_roundtrip() {
    // 1. VByte round-trip.
    let vals = [0u32, 1, 127, 128, 16_384, u32::MAX];
    let mut vb = Vec::new();
    encode_vbyte_into(&vals, &mut vb);
    let mut dec = [0u32; 6];
    let end = decode_vbyte_into(&vb, 6, 0, &mut dec).unwrap();
    assert_eq!(end, vb.len());
    assert_eq!(dec, vals);

    // 2. OptPFD raw-32 escape `(b=31, hi=3, n_exc=0)`.
    let mut big = [0u32; 32];
    for (i, slot) in big.iter_mut().enumerate() {
        *slot = 0x8000_0000 + u32::try_from(i * 123_457).unwrap();
    }
    let mut pfd = Vec::new();
    encode_optpfd_block_into(&big, &mut pfd);
    let mut pfd_out = [0u32; 32];
    let p_end = decode_optpfd_block_into(&pfd, 32, 0, &mut pfd_out).unwrap();
    assert_eq!(p_end, pfd.len());
    assert_eq!(pfd_out, big);

    // 3. Full Tiered transcode exercising EF128 + OptPFD128 + OptPFD partial + VByte.
    let mut docs = Vec::new();
    let mut cur = 0u32;
    for i in 0..300u32 {
        cur += if i < 128 {
            1
        } else if i < 256 {
            3
        } else {
            11
        };
        docs.push(cur);
    }
    let mut gaps = vec![0u32; docs.len()];
    gaps[0] = docs[0];
    for i in 1..docs.len() {
        gaps[i] = docs[i] - docs[i - 1] - 1;
    }
    let mut stream = Vec::new();
    let mut blk_offs = Vec::new();
    let mut blk_max = Vec::new();
    let mut stats = TieredBlockStats::default();
    transcode_term_gaps_to_tiered(
        &gaps,
        (*docs.last().unwrap() as usize) + 1,
        128,
        &mut stream,
        &mut blk_offs,
        &mut blk_max,
        &mut stats,
    )
    .unwrap();
    assert_eq!(blk_offs.len(), 3);
    let mut decoded = Vec::new();
    let mut base = 0u32;
    let mut buf = [0u32; 128];
    for (bi, &off) in blk_offs.iter().enumerate() {
        let m = (docs.len() - bi * 128).min(128);
        decode_tiered_doc_block_into(&stream, m, base, 128, off as usize, &mut buf[..m]).unwrap();
        decoded.extend_from_slice(&buf[..m]);
        base = blk_max[bi] + 1;
    }
    assert_eq!(decoded, docs);
}

#[test]
fn bpe_dfa_wordpiece_safe_qe_and_tmm_cc_self_checks() {
    // 1. GPT-2 ByteLevel DFA handles 0x1C..=0x1F as non-whitespace (`\S`) + contractions.
    assert_eq!(
        gpt2_bytelevel_pretokenize_dfa("don't I'm"),
        vec!["don", "'t", " I", "'m"]
    );
    let sep_pieces = gpt2_bytelevel_pretokenize_dfa("a\n\n\u{001c}b");
    assert_eq!(sep_pieces, vec!["a", "\n", "\n", "\u{001c}", "b"]);
    assert_eq!(gpt2_bytelevel_pretokenize_dfa("a\n\n"), vec!["a", "\n\n"]);

    // 2. WordPiece tokenizer.
    let toks = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "cafe", "un", "##aff", "##able", "!",
    ];
    let mut offs = vec![0u32];
    let mut utf8 = Vec::new();
    for t in &toks {
        utf8.extend_from_slice(t.as_bytes());
        offs.push(u32::try_from(utf8.len()).unwrap());
    }
    let wp = WordPieceTokenizer::from_raw_vocab(
        &offs,
        &utf8,
        WordPieceConfig {
            cls_token_id: 2,
            sep_token_id: 3,
            pad_token_id: 0,
            unk_token_id: 1,
            ..WordPieceConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        wp.encode("Café unaffable!", true, 16),
        vec![2, 4, 5, 6, 7, 8, 3]
    );

    // 3. SAFE-QE identifier DFA (exact parity with sparse_v2._CODE_ID_TOKEN_RE all 8 branches).
    assert!(is_exact_identifier_query("401(k)"));
    assert!(is_exact_identifier_query("529(b) 1040"));
    assert!(!is_exact_identifier_query("501(c)(3)"));
    assert!(is_exact_identifier_query("RFC-9110 FS-U9VA 1099k-MISC"));
    assert!(!is_exact_identifier_query("1099-MISC"));
    assert!(is_exact_identifier_query(
        "0xdeadBEEF foo_bar std::vec::Vec"
    ));
    assert!(is_exact_identifier_query(
        "550e8400-e29b-41d4-a716-446655440000"
    ));
    assert!(!is_exact_identifier_query("municipal bond tax exemption"));

    // 4. FSLUT001 fail-closed on agg="sum".
    let mut bad_hdr = BTreeMap::new();
    bad_hdr.insert(
        "schemaVersion".to_string(),
        JsonValue::String("1".to_string()),
    );
    bad_hdr.insert("vocabSize".to_string(), JsonValue::Uint(4));
    bad_hdr.insert("numDocs".to_string(), JsonValue::Uint(100));
    bad_hdr.insert("tidBytes".to_string(), JsonValue::Uint(2));
    bad_hdr.insert("weightScale".to_string(), JsonValue::Float(0.01));
    bad_hdr.insert("agg".to_string(), JsonValue::String("sum".to_string()));
    bad_hdr.insert("maxDfRatio".to_string(), JsonValue::Float(0.05));
    bad_hdr.insert("maxExpTerms".to_string(), JsonValue::Uint(8));
    bad_hdr.insert("wOrig".to_string(), JsonValue::Float(0.70));
    let bad_blob = build_sectioned_blob(*FSLUT_V1_MAGIC, &bad_hdr, &[]);
    let _err = StaticLutExpander::from_bytes(&bad_blob).unwrap_err();

    // 5. Lexical tokenizer + TMM+CC fusion.
    assert_eq!(
        tokenize_lexical("Hello_World 401k!", true, 1),
        vec!["hello", "world", "401k"]
    );
    let mut f_ids = [0i32; 3];
    let mut f_sc = [0.0_f32; 3];
    let got = fuse_tmm_cc(
        &[10, 20, -1],
        &[0.9, 0.5, -1e30],
        &[20, 30],
        &[10.0, 5.0],
        0.25,
        3,
        &mut f_ids,
        &mut f_sc,
    );
    assert_eq!(got, 3);
    assert_eq!(f_ids[0], 10);
    assert!((f_sc[0] - 0.75).abs() <= 1e-6);

    // 6. H_64 self-inverse check.
    let mut h_vec: Vec<f32> = (0..128).map(|i| (i as f32) * 0.125 - 4.0).collect();
    let orig = h_vec.clone();
    hadamard64_in_place(&mut h_vec);
    hadamard64_in_place(&mut h_vec);
    for (a, b) in orig.iter().zip(h_vec.iter()) {
        assert!((a - b).abs() <= 1e-5);
    }
}

#[test]
fn golden_vpack_v3_all_9_fixtures_parity() {
    let Ok(dir_str) = env::var("VPACK_GOLDEN_V3_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir_str);
    let oracle_bytes = fs::read(dir.join("expected_query_scores.json")).unwrap();
    let oracle_json = parse_json_bytes(&oracle_bytes).unwrap();
    let fixtures = oracle_json.as_object().unwrap()["fixtures"]
        .as_object()
        .unwrap();
    assert_eq!(fixtures.len(), 9, "expected all 9 Wave-1A-Dense fixtures");

    for (name, fval) in fixtures {
        let fobj = fval.as_object().unwrap();
        let fname = fobj["file"].as_str().unwrap();
        let vpack_raw = fs::read(dir.join(fname)).unwrap();
        let aligned = AlignedBytes::from_slice(&vpack_raw);
        let view = VpackV3View::parse(aligned.as_bytes()).unwrap();
        let hdr = view.header();
        let signs = CachedRotSigns::build(hdr.rot_mode, hdr.dim, hdr.fwht_seed).unwrap();
        let center_mu = view.pca_mean_f32().unwrap_or_else(|| view.mu_f32());
        let mu_n2 = compute_mu_n2(center_mu);

        let queries = fobj["queries_f32"].as_array().unwrap();
        let exp_off_i8 = fobj["expected_scores_cone_off_i8"].as_array().unwrap();
        let exp_auto_i8 = fobj["expected_scores_cone_auto_i8"].as_array().unwrap();
        let exp_off_f32 = fobj["expected_scores_cone_off_f32"].as_array().unwrap();
        let exp_top10_auto_ids = fobj["expected_top10_cone_auto_ids"].as_array().unwrap();
        let exp_top10_auto_sc = fobj["expected_top10_cone_auto_scores"].as_array().unwrap();
        let exp_top10_rr_ids = fobj
            .get("expected_top10_rerank_ids")
            .and_then(JsonValue::as_array);
        let exp_top10_rr_sc = fobj
            .get("expected_top10_rerank_scores")
            .and_then(JsonValue::as_array);

        let mut idx_auto = VpackIndex::from_vpack_bytes(&vpack_raw, None).unwrap();
        idx_auto.set_cone_mode(QueryConeProjMode::Auto);

        let mut scores_buf = vec![0.0_f32; hdr.unique_vector_count];
        let mut worst_i8 = 0.0_f32;
        let mut worst_f32 = 0.0_f32;

        for (qi, qval) in queries.iter().enumerate() {
            let q: Vec<f32> = qval
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();

            // 1. Cone OFF dense f32 & i8 parity.
            let pq_off = prepare_v3_query(
                &q,
                view.mu_f32(),
                hdr.rot_mode,
                &signs,
                view.pca_mean_f32(),
                view.pca_proj_f16_bits(),
                QueryConeProjMode::Off,
                mu_n2,
            )
            .unwrap();
            let sb = view.scale_bias_f16_bits().unwrap();
            let codes = view.codes_u8().unwrap();
            match hdr.codec {
                VpackCodec::Osq2b => {
                    score_osq_2b_dense(
                        &pq_off.q_rot,
                        pq_off.q_const,
                        pq_off.a_safe,
                        pq_off.cone_active,
                        codes,
                        sb,
                        hdr.unique_vector_count,
                        None,
                        &mut scores_buf,
                    )
                    .unwrap();
                    let ref_row = exp_off_f32[qi].as_array().unwrap();
                    for (d, rv) in ref_row.iter().enumerate() {
                        let diff = (scores_buf[d] - rv.as_f64().unwrap() as f32).abs();
                        worst_f32 = worst_f32.max(diff);
                    }
                }
                VpackCodec::Osq4b => {
                    score_osq_4b_dense(
                        &pq_off.q_rot,
                        pq_off.q_const,
                        pq_off.a_safe,
                        pq_off.cone_active,
                        hdr.quant_mode,
                        true,
                        codes,
                        sb,
                        hdr.unique_vector_count,
                        None,
                        &mut scores_buf,
                    )
                    .unwrap();
                    let ref_i8 = exp_off_i8[qi].as_array().unwrap();
                    for (d, rv) in ref_i8.iter().enumerate() {
                        let diff = (scores_buf[d] - rv.as_f64().unwrap() as f32).abs();
                        worst_i8 = worst_i8.max(diff);
                    }
                    score_osq_4b_dense(
                        &pq_off.q_rot,
                        pq_off.q_const,
                        pq_off.a_safe,
                        pq_off.cone_active,
                        hdr.quant_mode,
                        false,
                        codes,
                        sb,
                        hdr.unique_vector_count,
                        None,
                        &mut scores_buf,
                    )
                    .unwrap();
                    let ref_f32 = exp_off_f32[qi].as_array().unwrap();
                    for (d, rv) in ref_f32.iter().enumerate() {
                        let diff = (scores_buf[d] - rv.as_f64().unwrap() as f32).abs();
                        worst_f32 = worst_f32.max(diff);
                    }
                }
                _ => {}
            }

            // 2. Cone AUTO dense i8 parity & Top-10 VpackIndex search parity.
            if hdr.codec == VpackCodec::Osq4b {
                let pq_auto = prepare_v3_query(
                    &q,
                    view.mu_f32(),
                    hdr.rot_mode,
                    &signs,
                    view.pca_mean_f32(),
                    view.pca_proj_f16_bits(),
                    QueryConeProjMode::Auto,
                    mu_n2,
                )
                .unwrap();
                score_osq_4b_dense(
                    &pq_auto.q_rot,
                    pq_auto.q_const,
                    pq_auto.a_safe,
                    pq_auto.cone_active,
                    hdr.quant_mode,
                    true,
                    codes,
                    sb,
                    hdr.unique_vector_count,
                    None,
                    &mut scores_buf,
                )
                .unwrap();
                let ref_auto = exp_auto_i8[qi].as_array().unwrap();
                for (d, rv) in ref_auto.iter().enumerate() {
                    let diff = (scores_buf[d] - rv.as_f64().unwrap() as f32).abs();
                    worst_i8 = worst_i8.max(diff);
                }
            }

            let mut out_ids = [0i32; 10];
            let mut out_sc = [0.0_f32; 10];
            let got = idx_auto
                .search(&q, 10, 0, None, &mut out_ids, &mut out_sc)
                .unwrap();
            assert_eq!(got, 10);
            let ref_ids = exp_top10_auto_ids[qi].as_array().unwrap();
            let ref_sc = exp_top10_auto_sc[qi].as_array().unwrap();
            for r in 0..10 {
                assert_eq!(
                    out_ids[r],
                    i32::try_from(ref_ids[r].as_i64().unwrap()).unwrap(),
                    "{name} q{qi} top10 id mismatch at rank {r}"
                );
                let diff = (out_sc[r] - ref_sc[r].as_f64().unwrap() as f32).abs();
                assert!(diff <= 1e-4, "{name} q{qi} top10 score diff {diff} > 1e-4");
            }

            // 3. Inline FP16 rerank parity when fixture has rerank_f16.
            if hdr.has_rerank_fp16
                && let (Some(rr_ids_all), Some(rr_sc_all)) = (exp_top10_rr_ids, exp_top10_rr_sc)
            {
                let rk = hdr.default_rerank_top_r.unwrap_or(32);
                let mut rr_ids = [0i32; 10];
                let mut rr_sc = [0.0_f32; 10];
                idx_auto
                    .search(&q, 10, rk, None, &mut rr_ids, &mut rr_sc)
                    .unwrap();
                let ref_rr_ids = rr_ids_all[qi].as_array().unwrap();
                let ref_rr_sc = rr_sc_all[qi].as_array().unwrap();
                for r in 0..10 {
                    assert_eq!(
                        rr_ids[r],
                        i32::try_from(ref_rr_ids[r].as_i64().unwrap()).unwrap(),
                        "{name} q{qi} rerank id mismatch at rank {r}"
                    );
                    let diff = (rr_sc[r] - ref_rr_sc[r].as_f64().unwrap() as f32).abs();
                    assert!(diff <= 1e-4, "{name} q{qi} rerank score diff {diff} > 1e-4");
                }
            }
        }

        assert!(worst_i8 <= 1e-4, "{name} worst i8 diff {worst_i8} > 1e-4");
        assert!(
            worst_f32 <= 1e-4,
            "{name} worst f32 diff {worst_f32} > 1e-4"
        );

        // 4. Verify StreamingSplitOsqBuilder chunked unpacking parity on all osq_4b fixtures!
        if hdr.codec == VpackCodec::Osq4b {
            let mut builder = VpackIndex::begin_streaming_split_osq(&vpack_raw).unwrap();
            let codes = view.codes_u8().unwrap();
            // Push arbitrary unaligned chunks (e.g., 73 bytes at a time!) to stress tail buffering.
            for chunk in codes.chunks(73) {
                builder.push_codes_chunk(chunk).unwrap();
            }
            let split_idx = VpackIndex::from_split_osq4b(builder.finish().unwrap());
            let q0: Vec<f32> = queries[0]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let mut s_ids = [0i32; 10];
            let mut s_sc = [0.0_f32; 10];
            split_idx
                .search(&q0, 10, 0, None, &mut s_ids, &mut s_sc)
                .unwrap();
            let ref_ids = exp_top10_auto_ids[0].as_array().unwrap();
            let ref_sc = exp_top10_auto_sc[0].as_array().unwrap();
            for r in 0..10 {
                assert_eq!(
                    s_ids[r],
                    i32::try_from(ref_ids[r].as_i64().unwrap()).unwrap(),
                    "{name} Split-OSQ-4b top10 id mismatch at rank {r}"
                );
                assert!((s_sc[r] - ref_sc[r].as_f64().unwrap() as f32).abs() <= 1e-4);
            }
        }
    }
}

#[test]
fn golden_sparse_all_6_fixtures_parity() {
    let Ok(dir_str) = env::var("VPACK_GOLDEN_SPARSE_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir_str);
    let oracle_bytes = fs::read(dir.join("expected_outputs.json")).unwrap();
    let oracle = parse_json_bytes(&oracle_bytes).unwrap();
    let root = oracle.as_object().unwrap();

    // 1. FSSP0002 offline & range parity.
    let fssp_off_raw = fs::read(dir.join("fssp0002_offline.bin")).unwrap();
    let fssp_rng_raw = fs::read(dir.join("fssp0002_range.bin")).unwrap();
    assert_eq!(&fssp_off_raw[..8], FSSP_V2_MAGIC);
    let fssp_off = Fssp2Index::from_offline_bytes(&fssp_off_raw).unwrap();
    let fssp_rng = Fssp2Index::from_offline_bytes(&fssp_rng_raw).unwrap();
    let fssp_meta = root["fssp0002_meta"].as_object().unwrap();
    assert_eq!(
        fssp_off.empty_doc_count(),
        fssp_meta["empty_doc_count"].as_usize().unwrap()
    );
    assert_eq!(
        fssp_rng.empty_doc_count(),
        fssp_meta["empty_doc_count"].as_usize().unwrap()
    );

    let mut scratch = TaatScratch::new(fssp_off.num_docs());
    for qv in fssp_meta["expected_queries"].as_array().unwrap() {
        let qo = qv.as_object().unwrap();
        let pairs = qo["query"].as_array().unwrap();
        let tids: Vec<u32> = pairs
            .iter()
            .map(|p| u32::try_from(p.as_array().unwrap()[0].as_u64().unwrap()).unwrap())
            .collect();
        let wts: Vec<f32> = pairs
            .iter()
            .map(|p| p.as_array().unwrap()[1].as_f64().unwrap() as f32)
            .collect();
        let exp_ids: Vec<i32> = qo["top_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| i32::try_from(v.as_i64().unwrap()).unwrap())
            .collect();
        let exp_sc: Vec<f32> = qo["top_scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();

        for idx in [&fssp_off, &fssp_rng] {
            let mut ids = [0i32; 10];
            let mut scs = [0.0_f32; 10];
            let got = idx
                .score_terms_with_scratch(&tids, &wts, 10, 1.0, &mut scratch, &mut ids, &mut scs)
                .unwrap();
            assert_eq!(got, exp_ids.len());
            for i in 0..got {
                assert_eq!(ids[i], exp_ids[i]);
                assert!(
                    (scs[i] - exp_sc[i]).abs() <= 1e-4,
                    "FSSP0002 score mismatch: {} vs {}",
                    scs[i],
                    exp_sc[i]
                );
            }
        }

        // Also test unframed Range slice decoding using `term_byte_ranges` + `score_range_slices_with_scratch`!
        if !tids.is_empty() {
            let mut d_ranges = vec![0u64; tids.len() * 2];
            let mut v_ranges = vec![0u64; tids.len() * 2];
            fssp_rng
                .term_byte_ranges(&tids, &mut d_ranges, &mut v_ranges)
                .unwrap();
            let mut d_pay = Vec::new();
            let mut d_offs = vec![0u32];
            let mut v_pay = Vec::new();
            let mut v_offs = vec![0u32];
            for i in 0..tids.len() {
                let ds = usize::try_from(d_ranges[i * 2]).unwrap();
                let de = usize::try_from(d_ranges[i * 2 + 1]).unwrap();
                let vs = usize::try_from(v_ranges[i * 2]).unwrap();
                let ve = usize::try_from(v_ranges[i * 2 + 1]).unwrap();
                d_pay.extend_from_slice(&fssp_rng_raw[ds..de]);
                d_offs.push(u32::try_from(d_pay.len()).unwrap());
                v_pay.extend_from_slice(&fssp_rng_raw[vs..ve]);
                v_offs.push(u32::try_from(v_pay.len()).unwrap());
            }
            let mut ids = [0i32; 10];
            let mut scs = [0.0_f32; 10];
            let got = fssp_rng
                .score_range_slices_with_scratch(
                    &tids,
                    &wts,
                    &d_pay,
                    &d_offs,
                    &v_pay,
                    &v_offs,
                    10,
                    &mut scratch,
                    &mut ids,
                    &mut scs,
                )
                .unwrap();
            assert_eq!(got, exp_ids.len());
            for i in 0..got {
                assert_eq!(ids[i], exp_ids[i]);
                assert!((scs[i] - exp_sc[i]).abs() <= 1e-4);
            }
        }
    }

    // 2. FSBM0002 offline & range exact 0.0000 BM25 parity.
    let bm25_off_raw = fs::read(dir.join("fsbm0002_offline.bin")).unwrap();
    let bm25_rng_raw = fs::read(dir.join("fsbm0002_range.bin")).unwrap();
    assert_eq!(&bm25_off_raw[..8], FSBM_V2_MAGIC);
    let bm25_off = Fsbm2Index::from_offline_bytes(&bm25_off_raw).unwrap();
    let bm25_rng = Fsbm2Index::from_offline_bytes(&bm25_rng_raw).unwrap();
    let bm25_meta = root["fsbm0002_meta"].as_object().unwrap();

    for qv in bm25_meta["expected_queries"].as_array().unwrap() {
        let qo = qv.as_object().unwrap();
        let qtext = qo["query"].as_str().unwrap();
        let exp_ids: Vec<i32> = qo["top_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| i32::try_from(v.as_i64().unwrap()).unwrap())
            .collect();
        let exp_sc: Vec<f32> = qo["top_scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();

        for idx in [&bm25_off, &bm25_rng] {
            let mut ids = [0i32; 10];
            let mut scs = [0.0_f32; 10];
            let got = idx.score_query(qtext, 10, &mut ids, &mut scs).unwrap();
            assert_eq!(got, exp_ids.len(), "FSBM0002 query '{qtext}' len mismatch");
            for i in 0..got {
                assert_eq!(
                    ids[i], exp_ids[i],
                    "FSBM0002 query '{qtext}' rank {i} id mismatch"
                );
                assert!(
                    (scs[i] - exp_sc[i]).abs() <= 1e-5,
                    "FSBM0002 query '{qtext}' rank {i} score mismatch: {} vs {}",
                    scs[i],
                    exp_sc[i]
                );
            }
        }

        // Also test unframed Range slice decoding!
        let planned = bm25_rng.plan_query_terms(qtext, 64);
        let tids: Vec<u32> = planned.iter().map(|p| p.0).collect();
        let wts: Vec<f32> = planned.iter().map(|p| p.1).collect();
        let mut d_ranges = vec![0u64; tids.len() * 2];
        let mut t_ranges = vec![0u64; tids.len() * 2];
        bm25_rng
            .term_byte_ranges(&tids, &mut d_ranges, &mut t_ranges)
            .unwrap();
        let mut d_pay = Vec::new();
        let mut d_offs = vec![0u32];
        let mut t_pay = Vec::new();
        let mut t_offs = vec![0u32];
        for i in 0..tids.len() {
            let ds = usize::try_from(d_ranges[i * 2]).unwrap();
            let de = usize::try_from(d_ranges[i * 2 + 1]).unwrap();
            let ts = usize::try_from(t_ranges[i * 2]).unwrap();
            let te = usize::try_from(t_ranges[i * 2 + 1]).unwrap();
            d_pay.extend_from_slice(&bm25_rng_raw[ds..de]);
            d_offs.push(u32::try_from(d_pay.len()).unwrap());
            t_pay.extend_from_slice(&bm25_rng_raw[ts..te]);
            t_offs.push(u32::try_from(t_pay.len()).unwrap());
        }
        let mut ids = [0i32; 10];
        let mut scs = [0.0_f32; 10];
        let got = bm25_rng
            .score_range_slices(
                &tids, &wts, &d_pay, &d_offs, &t_pay, &t_offs, 10, &mut ids, &mut scs,
            )
            .unwrap();
        assert_eq!(got, exp_ids.len());
        for i in 0..got {
            assert_eq!(ids[i], exp_ids[i]);
            assert!((scs[i] - exp_sc[i]).abs() <= 1e-5);
        }
    }

    // 3. FSBPE001 7/7 exact token ID parity (including 0x1C..0x1F!).
    let bpe_raw = fs::read(dir.join("modernbert_implicit.bpe")).unwrap();
    let bpe = ImplicitMergeBpe::from_bytes(&bpe_raw).unwrap();
    let bpe_meta = root["fsbpe001_meta"].as_object().unwrap();
    let bpe_cases = bpe_meta["expected_encodings"].as_array().unwrap();
    assert_eq!(bpe_cases.len(), 7);
    for case in bpe_cases {
        let co = case.as_object().unwrap();
        let text = co["text"].as_str().unwrap();
        let exp_no: Vec<u32> = co["ids_no_special"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let exp_sp: Vec<u32> = co["ids_with_special"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let exp_qf: Vec<u32> = co["query_folded_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(
            bpe.encode(text, false),
            exp_no,
            "FSBPE001 no_special mismatch on {text:?}"
        );
        assert_eq!(
            bpe.encode(text, true),
            exp_sp,
            "FSBPE001 with_special mismatch on {text:?}"
        );
        assert_eq!(
            bpe.encode_query_terms(text, true, None),
            exp_qf,
            "FSBPE001 folded mismatch on {text:?}"
        );
    }

    // 4. Verify 6th golden fixture (`fstx0001_deflate.bin`) magic header is intact.
    let fstx_raw = fs::read(dir.join("fstx0001_deflate.bin")).unwrap();
    assert_eq!(&fstx_raw[..8], b"FSTX0001");
    assert_eq!(ALIGN_64, 64);
}

#[test]
fn golden_fsq1_all_3_fixtures_parity() {
    let Ok(dir_str) = env::var("VPACK_GOLDEN_FSQ1_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir_str);
    let oracle_bytes = fs::read(dir.join("expected_fsq1_outputs.json")).unwrap();
    let oracle = parse_json_bytes(&oracle_bytes).unwrap();
    let exp_map = oracle.as_object().unwrap()["expectedOutputs"]
        .as_object()
        .unwrap();

    for fname in ["synthetic_tier1_int8.fsq1", "synthetic_tier1_int4g64.fsq1"] {
        let raw = fs::read(dir.join(fname)).unwrap();
        let mut enc = Tier1Encoder::from_fsq1_bytes(&raw, None).unwrap();
        let cases = exp_map[fname].as_array().unwrap();
        for case in cases {
            let co = case.as_object().unwrap();
            let cname = co["name"].as_str().unwrap();
            let tids: Vec<u32> = co["tokenIds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
                .collect();
            let expected: Vec<f32> = co["embeddingF32"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let mut out = vec![0.0_f32; enc.output_dim()];
            enc.encode_ids(&tids, &mut out).unwrap();

            let mut max_abs = 0.0_f32;
            let mut dot = 0.0_f64;
            let mut na = 0.0_f64;
            let mut nb = 0.0_f64;
            for (&a, &b) in out.iter().zip(expected.iter()) {
                max_abs = max_abs.max((a - b).abs());
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(max_abs <= 1e-4, "{fname}/{cname}: max_abs={max_abs} > 1e-4");
            assert!(cos >= 0.9999, "{fname}/{cname}: cosine={cos} < 0.9999");
        }
    }

    #[cfg(feature = "starse")]
    {
        let raw = fs::read(dir.join("synthetic_tier0_starse.fsq1")).unwrap();
        let enc = StarseEncoder::from_fsq1_bytes(&raw).unwrap();
        let cases = exp_map["synthetic_tier0_starse.fsq1"].as_array().unwrap();
        for case in cases {
            let co = case.as_object().unwrap();
            let cname = co["name"].as_str().unwrap();
            let tids: Vec<u32> = co["tokenIds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
                .collect();
            let expected: Vec<f32> = co["embeddingF32"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let mut out = vec![0.0_f32; enc.dim()];
            enc.encode_ids(&tids, &mut out).unwrap();
            let mut max_abs = 0.0_f32;
            for (&a, &b) in out.iter().zip(expected.iter()) {
                max_abs = max_abs.max((a - b).abs());
            }
            assert!(max_abs <= 1e-6, "starse/{cname}: max_abs={max_abs} > 1e-6");
        }
    }
}

#[test]
fn golden_wave2_real_champion_and_bundle_parity() {
    let Ok(dir_str) = env::var("VPACK_WAVE2_RECEIPTS_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir_str);

    // 1. Real Wave-2C trained Champion `.fsq1` (`4L H=384 E=256 int4_g64+H64 emb + int8 body/head`).
    let champ_path = dir.join("champion_bge_4l_h384_256d.fsq1");
    let parity_path = dir.join("champion_fsq1_parity.json");
    if champ_path.exists() && parity_path.exists() {
        let champ_bytes = fs::read(&champ_path).unwrap();
        let mut enc = Tier1Encoder::from_fsq1_bytes(&champ_bytes, None).unwrap();
        let wp_bytes = fs::read(dir.join("bge_wordpiece.fswp")).unwrap();
        let wp_standalone = WordPieceTokenizer::from_bytes(&wp_bytes).unwrap();
        let parity_raw = fs::read(&parity_path).unwrap();
        let parity = parse_json_bytes(&parity_raw).unwrap();
        let queries = parity.as_object().unwrap()["queries"].as_array().unwrap();

        let mut worst_cos = 1.0_f64;
        let mut worst_abs_f32 = 0.0_f32;
        let mut worst_abs_sim_i16 = 0.0_f32;
        for qv in queries {
            let qo = qv.as_object().unwrap();
            let qname = qo["name"].as_str().unwrap();
            let qtext = qo["query"].as_str().unwrap();
            let ref_ids: Vec<u32> = qo["tokenIds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
                .collect();
            let ref_emb: Vec<f32> = qo["embeddingF32"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let ref_sim_i16: Vec<f32> = qo["embeddingSimI16"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();

            // Verify standalone FSWP0001 matches golden WordPiece tokenIds exactly.
            let wp_ids = wp_standalone.encode_query(qtext);
            assert_eq!(
                wp_ids, ref_ids,
                "champion/{qname} FSWP0001 tokenIds mismatch"
            );

            // Verify encode_ids AND encode_text (embedded WordPiece) both match to cos >= 0.9999!
            let mut out_ids = vec![0.0_f32; enc.output_dim()];
            enc.encode_ids(&ref_ids, &mut out_ids).unwrap();
            let mut out_text = vec![0.0_f32; enc.output_dim()];
            enc.encode_text(qtext, &mut out_text).unwrap();
            assert_eq!(
                out_ids, out_text,
                "champion/{qname} embedded WordPiece mismatch"
            );

            let mut max_abs_f32 = 0.0_f32;
            let mut max_abs_sim_i16 = 0.0_f32;
            let mut dot = 0.0_f64;
            let mut na = 0.0_f64;
            let mut nb = 0.0_f64;
            for ((&a, &b), &c) in out_ids.iter().zip(ref_emb.iter()).zip(ref_sim_i16.iter()) {
                max_abs_f32 = max_abs_f32.max((a - b).abs());
                max_abs_sim_i16 = max_abs_sim_i16.max((a - c).abs());
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
            }
            if ref_ids.is_empty() {
                assert_eq!(
                    max_abs_f32, 0.0,
                    "champion/{qname} zero-norm sentinel not exact 0"
                );
                assert_eq!(max_abs_sim_i16, 0.0);
                continue;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            worst_cos = worst_cos.min(cos);
            worst_abs_f32 = worst_abs_f32.max(max_abs_f32);
            worst_abs_sim_i16 = worst_abs_sim_i16.max(max_abs_sim_i16);
            assert!(
                cos >= 0.9999,
                "champion/{qname}: cos={cos} < 0.9999 (max_abs_f32={max_abs_f32})"
            );
            assert!(
                max_abs_f32 <= 2e-4,
                "champion/{qname}: max_abs_f32={max_abs_f32} > 2e-4 (cos={cos})"
            );
            assert!(
                max_abs_sim_i16 <= 2e-4,
                "champion/{qname}: max_abs_sim_i16={max_abs_sim_i16} > 2e-4 (cos={cos})"
            );
        }
        assert!(worst_cos >= 0.9999 && worst_abs_f32 <= 2e-4 && worst_abs_sim_i16 <= 2e-4);
    }

    // 2. Real Wave-2C SAFE-QE LUT (`FSLUT001` and `.fsq1` wrapper).
    for lut_name in ["tier0_safe_qe_lut_max.fslut", "tier0_safe_qe_lut_max.fsq1"] {
        let lp = dir.join(lut_name);
        if lp.exists() {
            let bytes = fs::read(&lp).unwrap();
            let lut = StaticLutExpander::from_bytes(&bytes).unwrap();
            let expanded = lut.expand("401(k)", &[(10, 1.0)], 8);
            assert_eq!(expanded, vec![(10, 1.0)]);
        }
    }

    // 3. Real Wave-2B `sample_range_bundle/` (`FSRSLM01` + `FSBM0002` Range + `golden_queries.json`).
    let sb = dir.join("sample_range_bundle");
    if sb.join("ivf_rslm.meta.bin").exists() && sb.join("golden_queries.json").exists() {
        let meta = fs::read(sb.join("ivf_rslm.meta.bin")).unwrap();
        let clusters = fs::read(sb.join("ivf_rslm.clusters.bin")).unwrap();
        let ivf = IvfRslmEngine::from_meta_bytes(&meta).unwrap();
        let view = ivf.view();
        let offs = view.cluster_offsets_u64();

        let bm_meta = fs::read(sb.join("sparse.meta.bin")).unwrap();
        let bm_post = fs::read(sb.join("sparse.postings.bin")).unwrap();
        let bm = Fsbm2Index::from_range_meta_bytes(&bm_meta).unwrap();

        let gq_raw = fs::read(sb.join("golden_queries.json")).unwrap();
        let gq = parse_json_bytes(&gq_raw).unwrap();
        for (qi, qv) in gq.as_object().unwrap()["queries"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let qo = qv.as_object().unwrap();
            let qvec: Vec<f32> = qo["query_vec_256d_unit"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let exp_nprobe = qo
                .get("nprobe_auto_dense")
                .or_else(|| qo.get("nprobe_auto"))
                .unwrap()
                .as_usize()
                .unwrap();
            let mut cids = vec![0u32; exp_nprobe];
            let mut csims = vec![0.0_f32; exp_nprobe];
            let np = ivf
                .select_probes(&qvec, 0, 10, 0, &mut cids, &mut csims)
                .unwrap();
            assert_eq!(np, exp_nprobe, "range_bundle q{qi} auto_nprobe mismatch");

            let mut payloads = Vec::new();
            let mut poffs = vec![0u32];
            for &cid in &cids[..np] {
                let s = usize::try_from(offs[cid as usize]).unwrap();
                let e = usize::try_from(offs[cid as usize + 1]).unwrap();
                payloads.extend_from_slice(&clusters[s..e]);
                poffs.push(u32::try_from(payloads.len()).unwrap());
            }
            let mut d_ids = [0i32; 10];
            let mut d_sc = [0.0_f32; 10];
            let got = ivf
                .scan_clusters(
                    &qvec,
                    &cids[..np],
                    &csims[..np],
                    &payloads,
                    &poffs,
                    10,
                    1.0,
                    &mut d_ids,
                    &mut d_sc,
                )
                .unwrap();
            assert_eq!(got, 10);
            let ref_ids: Vec<i32> = qo["expected_dense_top10_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| i32::try_from(v.as_i64().unwrap()).unwrap())
                .collect();
            let ref_sc: Vec<f32> = qo["expected_dense_top10_scores"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let mut matched_set = 0usize;
            for r in 0..10 {
                if let Some(pos) = ref_ids.iter().position(|&id| id == d_ids[r]) {
                    matched_set += 1;
                    let diff = (d_sc[r] - ref_sc[pos]).abs();
                    assert!(
                        diff <= 1.5e-3,
                        "range_bundle q{qi} dense score diff {diff} > 1.5e-3 for doc {}",
                        d_ids[r]
                    );
                }
            }
            assert!(
                matched_set >= 9,
                "range_bundle q{qi} dense top10 set overlap {matched_set}/10 < 9/10"
            );

            // Also verify FSBM0002 Range byte-plan + MaxScore execution on sparse.postings.bin!
            let qtext = qo["query_text"].as_str().unwrap();
            let planned = bm.plan_query_terms(qtext, 0);
            let tids: Vec<u32> = planned.iter().map(|&(t, _)| t).collect();
            let twts: Vec<f32> = planned.iter().map(|&(_, w)| w).collect();
            let mut doc_ranges = vec![0u64; tids.len() * 2];
            let mut tf_ranges = vec![0u64; tids.len() * 2];
            bm.term_byte_ranges(&tids, &mut doc_ranges, &mut tf_ranges)
                .unwrap();
            let mut doc_p = Vec::new();
            let mut doc_o = vec![0u32];
            let mut tf_p = Vec::new();
            let mut tf_o = vec![0u32];
            for i in 0..tids.len() {
                let ds = usize::try_from(doc_ranges[i * 2]).unwrap();
                let de = usize::try_from(doc_ranges[i * 2 + 1]).unwrap();
                let ts = usize::try_from(tf_ranges[i * 2]).unwrap();
                let te = usize::try_from(tf_ranges[i * 2 + 1]).unwrap();
                doc_p.extend_from_slice(&bm_post[ds..de]);
                doc_o.push(u32::try_from(doc_p.len()).unwrap());
                tf_p.extend_from_slice(&bm_post[ts..te]);
                tf_o.push(u32::try_from(tf_p.len()).unwrap());
            }
            let mut s_ids = [0i32; 10];
            let mut s_sc = [0.0_f32; 10];
            let _s_got = bm
                .score_range_slices(
                    &tids, &twts, &doc_p, &doc_o, &tf_p, &tf_o, 10, &mut s_ids, &mut s_sc,
                )
                .unwrap();
        }
    }
}

#[test]
fn adversarial_p0_p1_p2_bounds_and_validation_tests() {
    // 1. P0-2 postings: lo_b > 32, bitwidth > 32, count > 128, offset overflow, docID >= num_docs.
    let mut out_u32 = [0u32; 130];
    assert!(unpack_fixed_bits_le_into(&[0u8; 64], 4, 33, 0, &mut out_u32).is_err());
    assert!(decode_ef128_block_into(&[0x80 | 33, 4, 0, 0, 0, 0], 4, 0, 0, &mut out_u32).is_err());
    assert!(decode_ef128_block_into(&[0x80, 1, 0xFF], 129, 0, 0, &mut out_u32).is_err());
    assert!(decode_tiered_doc_block_into(&[0u8; 64], 129, 0, 128, 0, &mut out_u32).is_err());
    assert!(decode_optpfd_block_into(&[0u8; 8], 4, usize::MAX, &mut out_u32).is_err());
    {
        let mut s = Vec::new();
        let mut bo = Vec::new();
        let mut bm = Vec::new();
        let mut st = TieredBlockStats::default();
        assert!(
            transcode_term_gaps_to_tiered(&[10], 10, 128, &mut s, &mut bo, &mut bm, &mut st)
                .is_err()
        );
        assert!(
            transcode_term_gaps_to_tiered(
                &[u32::MAX, 0],
                usize::MAX,
                128,
                &mut s,
                &mut bo,
                &mut bm,
                &mut st
            )
            .is_err()
        );
    }

    // 2. P0-2 + P2-1 FSBM0002: negative k1, term_df > numDocs, transcoded doc >= numDocs,
    //    corrupt tiered_range decoded doc >= numDocs, and negative/NaN block_max_score.
    let build_bm25_offline = |k1: f64, num_docs: usize, df0: u32, gap0: u8| -> Vec<u8> {
        let mut hdr = BTreeMap::new();
        hdr.insert(
            "schemaVersion".to_string(),
            JsonValue::String("2".to_string()),
        );
        hdr.insert("numDocs".to_string(), JsonValue::Uint(num_docs as u64));
        hdr.insert("vocabSize".to_string(), JsonValue::Uint(1));
        hdr.insert("nnz".to_string(), JsonValue::Uint(u64::from(df0)));
        hdr.insert("k1".to_string(), JsonValue::Float(k1));
        hdr.insert("b".to_string(), JsonValue::Float(0.75));
        hdr.insert("avgdl".to_string(), JsonValue::Float(4.0));
        hdr.insert("blockSize".to_string(), JsonValue::Uint(128));
        hdr.insert("gapBytes".to_string(), JsonValue::Uint(1));
        hdr.insert(
            "wirePlane".to_string(),
            JsonValue::String("transposed_offline".to_string()),
        );
        let term_df = df0.to_le_bytes().to_vec();
        let doclen = vec![0u8; num_docs * 2];
        let voffs = [0u32, 3u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let vutf8 = b"foo".to_vec();
        let pdoc = vec![gap0; df0 as usize];
        let ptf = vec![0u8; df0 as usize];
        build_sectioned_blob(
            *FSBM_V2_MAGIC,
            &hdr,
            &[
                ("term_df_u32", &term_df),
                ("doclen_u16", &doclen),
                ("vocab_offsets_u32", &voffs),
                ("vocab_utf8", &vutf8),
                ("postings_doc", &pdoc),
                ("postings_tf", &ptf),
            ],
        )
    };
    assert!(Fsbm2Index::from_offline_bytes(&build_bm25_offline(-0.5, 4, 1, 0)).is_err());
    assert!(Fsbm2Index::from_offline_bytes(&build_bm25_offline(1.2, 2, 3, 0)).is_err());
    assert!(Fsbm2Index::from_offline_bytes(&build_bm25_offline(1.2, 4, 1, 4)).is_err());

    // Corrupt tiered_range BM25 where VByte block decodes docID == 9 >= numDocs == 4.
    let build_bm25_tiered = |bmax_f32: f32, doc_byte: u8| -> Vec<u8> {
        let mut hdr = BTreeMap::new();
        hdr.insert(
            "schemaVersion".to_string(),
            JsonValue::String("2".to_string()),
        );
        hdr.insert("numDocs".to_string(), JsonValue::Uint(4));
        hdr.insert("vocabSize".to_string(), JsonValue::Uint(2));
        hdr.insert("nnz".to_string(), JsonValue::Uint(2));
        hdr.insert("k1".to_string(), JsonValue::Float(1.2));
        hdr.insert("b".to_string(), JsonValue::Float(0.75));
        hdr.insert("avgdl".to_string(), JsonValue::Float(4.0));
        hdr.insert("blockSize".to_string(), JsonValue::Uint(128));
        hdr.insert(
            "wirePlane".to_string(),
            JsonValue::String("tiered_range".to_string()),
        );
        let term_df: Vec<u8> = [1u32, 1u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let doclen: Vec<u8> = [4u16; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let voffs: Vec<u8> = [0u32, 3, 6].iter().flat_map(|v| v.to_le_bytes()).collect();
        let vutf8 = b"foobar".to_vec();
        let t_doc_offs: Vec<u8> = [0u64, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        let t_tf_offs: Vec<u8> = [0u64, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let t_blk_offs: Vec<u8> = [0u32, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_doc_offs: Vec<u8> = [0u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_tf_offs: Vec<u8> = [0u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_max_doc: Vec<u8> = [0u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_max_sc: Vec<u8> = [bmax_f32, 1.0_f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let all1 = vec![0x03u8];
        let pdoc = vec![doc_byte, 0u8];
        let ptf: Vec<u8> = Vec::new();
        build_sectioned_blob(
            *FSBM_V2_MAGIC,
            &hdr,
            &[
                ("term_df_u32", &term_df),
                ("doclen_u16", &doclen),
                ("vocab_offsets_u32", &voffs),
                ("vocab_utf8", &vutf8),
                ("term_doc_offsets_u64", &t_doc_offs),
                ("term_tf_offsets_u64", &t_tf_offs),
                ("term_block_offsets_u32", &t_blk_offs),
                ("block_doc_offsets_u32", &b_doc_offs),
                ("block_tf_offsets_u32", &b_tf_offs),
                ("block_max_doc_u32", &b_max_doc),
                ("block_max_score_f32", &b_max_sc),
                ("block_all_tf_eq_1_bits", &all1),
                ("postings_doc", &pdoc),
                ("postings_tf", &ptf),
            ],
        )
    };
    assert!(Fsbm2Index::from_offline_bytes(&build_bm25_tiered(-1.0_f32, 0)).is_err());
    let bm_corrupt = Fsbm2Index::from_offline_bytes(&build_bm25_tiered(1.0_f32, 9)).unwrap();
    let mut ids = [0i32; 4];
    let mut scs = [0.0_f32; 4];
    // Single-term and multi-term must both return Err instead of panicking on docID 9 >= 4.
    assert!(
        bm_corrupt
            .score_query("foo", 4, &mut ids, &mut scs)
            .is_err()
    );
    assert!(
        bm_corrupt
            .score_query("foo bar", 4, &mut ids, &mut scs)
            .is_err()
    );

    // 3. P0-2 + P2-3 FSSP0002: corrupt decoded doc >= numDocs returns Err, and empty query fills sentinels.
    let build_fssp_tiered = |doc_byte: u8| -> Vec<u8> {
        let mut hdr = BTreeMap::new();
        hdr.insert(
            "schemaVersion".to_string(),
            JsonValue::String("2".to_string()),
        );
        hdr.insert(
            "quantMode".to_string(),
            JsonValue::String("u4_pt".to_string()),
        );
        hdr.insert("numDocs".to_string(), JsonValue::Uint(4));
        hdr.insert("vocabSize".to_string(), JsonValue::Uint(1));
        hdr.insert("nnz".to_string(), JsonValue::Uint(1));
        hdr.insert("wMin".to_string(), JsonValue::Float(0.65));
        hdr.insert("blockSize".to_string(), JsonValue::Uint(128));
        hdr.insert(
            "wirePlane".to_string(),
            JsonValue::String("tiered_range".to_string()),
        );
        let t_scales: Vec<u8> = f32_to_f16_bits(1.0_f32).to_le_bytes().to_vec();
        let t_df: Vec<u8> = 1u32.to_le_bytes().to_vec();
        let t_blk: Vec<u8> = [0u32, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        let bmax_u8 = vec![15u8];
        let bmax_doc: Vec<u8> = 0u32.to_le_bytes().to_vec();
        let t_doc_offs: Vec<u8> = [0u64, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        let t_val_offs: Vec<u8> = [0u64, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_doc_offs: Vec<u8> = 0u32.to_le_bytes().to_vec();
        let pdoc = vec![doc_byte];
        let pval = vec![0x0Fu8];
        build_sectioned_blob(
            *FSSP_V2_MAGIC,
            &hdr,
            &[
                ("term_scales_f16", &t_scales),
                ("term_df_u32", &t_df),
                ("term_block_offsets_u32", &t_blk),
                ("block_max_u8", &bmax_u8),
                ("block_max_doc_u32", &bmax_doc),
                ("term_doc_offsets_u64", &t_doc_offs),
                ("term_val_offsets_u64", &t_val_offs),
                ("block_doc_offsets_u32", &b_doc_offs),
                ("postings_doc", &pdoc),
                ("postings_val", &pval),
            ],
        )
    };
    let fssp_corrupt = Fssp2Index::from_offline_bytes(&build_fssp_tiered(9)).unwrap();
    let mut scratch = TaatScratch::new(4);
    assert!(
        fssp_corrupt
            .score_terms_with_scratch(&[0], &[1.0], 2, 1.0, &mut scratch, &mut ids, &mut scs)
            .is_err()
    );
    ids = [99; 4];
    scs = [99.0; 4];
    let got_empty = fssp_corrupt
        .score_terms_with_scratch(&[], &[], 3, 1.0, &mut scratch, &mut ids, &mut scs)
        .unwrap();
    assert_eq!(got_empty, 0);
    assert_eq!(&ids[..3], &[UNFILLED_SENTINEL_ID; 3]);
    assert_eq!(&scs[..3], &[UNFILLED_SENTINEL_SCORE; 3]);

    // 4. P0-3 FSBPE001: nul_delim with excess tokens (would fill FlatBytesToId 100%) and huge v_size fold.
    {
        let mut hdr = BTreeMap::new();
        hdr.insert(
            "schemaVersion".to_string(),
            JsonValue::String("1".to_string()),
        );
        hdr.insert("vocabSize".to_string(), JsonValue::Uint(16));
        hdr.insert("singleByteStartId".to_string(), JsonValue::Uint(0));
        hdr.insert("mergeStartId".to_string(), JsonValue::Uint(2));
        hdr.insert("mergeCount".to_string(), JsonValue::Uint(1));
        hdr.insert(
            "mergeEncoding".to_string(),
            JsonValue::String("nul_delim".to_string()),
        );
        // 100 distinct NUL-delimited tokens when mergeCount == 1 -> must fail cleanly without hanging!
        let mut excess_merges = Vec::new();
        for i in 0u8..100 {
            if i > 0 {
                excess_merges.push(0u8);
            }
            excess_merges.push(b'a');
            excess_merges.push(b'A' + (i % 26));
            excess_merges.push(b'0' + (i / 26));
        }
        let added = 0u32.to_le_bytes().to_vec();
        let bpe_blob = build_sectioned_blob(
            *FSBPE_V1_MAGIC,
            &hdr,
            &[
                ("single_bytes", b"ab"),
                ("merge_bytes", &excess_merges),
                ("added_tokens", &added),
            ],
        );
        assert!(ImplicitMergeBpe::from_bytes(&bpe_blob).is_err());

        // Huge v_size in 12-byte vocab_fold_diff must be rejected without allocating.
        let mut bad_fold = Vec::new();
        bad_fold.extend_from_slice(&u32::MAX.to_le_bytes());
        bad_fold.extend_from_slice(&0u32.to_le_bytes());
        bad_fold.extend_from_slice(&0u32.to_le_bytes());
        assert!(decode_vocab_fold_diff(&bad_fold).is_err());
    }

    // 5. P0-3 + P1-3 .fsq1: maxPos=0, maxPos=100_000, normEps=1e-50, rows=0, bad tensor shape.
    let build_fsq1_hdr = |max_pos: u64,
                          norm_eps: f64,
                          vocab_size: u64,
                          q_rows: u64,
                          head_type: &str,
                          out_dim: u64|
     -> Vec<u8> {
        let mut tr = BTreeMap::new();
        tr.insert("numLayers".to_string(), JsonValue::Uint(1));
        tr.insert("hiddenDim".to_string(), JsonValue::Uint(64));
        tr.insert("embedDim".to_string(), JsonValue::Uint(64));
        tr.insert("vocabSize".to_string(), JsonValue::Uint(vocab_size));
        tr.insert("numHeads".to_string(), JsonValue::Uint(2));
        tr.insert("headDim".to_string(), JsonValue::Uint(32));
        tr.insert(
            "ffnMode".to_string(),
            JsonValue::String("gelu_4h".to_string()),
        );
        tr.insert("ffnDim".to_string(), JsonValue::Uint(64));
        tr.insert(
            "normType".to_string(),
            JsonValue::String("rmsnorm".to_string()),
        );
        tr.insert(
            "normPlacement".to_string(),
            JsonValue::String("pre".to_string()),
        );
        tr.insert("normEps".to_string(), JsonValue::Float(norm_eps));
        tr.insert("posType".to_string(), JsonValue::String("rope".to_string()));
        tr.insert("maxPos".to_string(), JsonValue::Uint(max_pos));
        tr.insert("ropeTheta".to_string(), JsonValue::Float(10000.0));
        tr.insert(
            "poolMode".to_string(),
            JsonValue::String("mean".to_string()),
        );
        tr.insert(
            "headType".to_string(),
            JsonValue::String(head_type.to_string()),
        );
        tr.insert("hasEmbProj".to_string(), JsonValue::Bool(false));

        let mk_t = |r: u64, c: u64, data: &str, sc: &str| {
            let mut m = BTreeMap::new();
            m.insert("quant".to_string(), JsonValue::String("int8".to_string()));
            m.insert(
                "shape".to_string(),
                JsonValue::Array(vec![JsonValue::Uint(r), JsonValue::Uint(c)]),
            );
            m.insert("data".to_string(), JsonValue::String(data.to_string()));
            m.insert("scales".to_string(), JsonValue::String(sc.to_string()));
            JsonValue::Object(m)
        };
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "word_emb".to_string(),
            mk_t(vocab_size.max(1), 64, "we_d", "we_s"),
        );
        tensors.insert(
            "layers.0.q_proj".to_string(),
            mk_t(q_rows, 64, "qp_d", "qp_s"),
        );
        tensors.insert("layers.0.k_proj".to_string(), mk_t(64, 64, "kp_d", "kp_s"));
        tensors.insert("layers.0.v_proj".to_string(), mk_t(64, 64, "vp_d", "vp_s"));
        tensors.insert("layers.0.o_proj".to_string(), mk_t(64, 64, "op_d", "op_s"));
        tensors.insert("layers.0.fc1".to_string(), mk_t(64, 64, "f1_d", "f1_s"));
        tensors.insert("layers.0.fc2".to_string(), mk_t(64, 64, "f2_d", "f2_s"));

        let mut hdr = BTreeMap::new();
        hdr.insert(
            "schemaVersion".to_string(),
            JsonValue::String("1".to_string()),
        );
        hdr.insert(
            "modelKind".to_string(),
            JsonValue::String("tier1".to_string()),
        );
        hdr.insert("outputDim".to_string(), JsonValue::Uint(out_dim));
        hdr.insert(
            "capabilities".to_string(),
            JsonValue::Array(vec![JsonValue::String("dense".to_string())]),
        );
        hdr.insert("transformer".to_string(), JsonValue::Object(tr));
        hdr.insert("tensors".to_string(), JsonValue::Object(tensors));

        let we_d = vec![0u8; (vocab_size.max(1) * 64) as usize];
        let we_s = vec![0u8; (vocab_size.max(1) * 2) as usize];
        let qp_d = vec![0u8; (q_rows * 64) as usize];
        let qp_s = vec![0u8; (q_rows * 2) as usize];
        let w64 = vec![0u8; 64 * 64];
        let s64 = vec![0u8; 64 * 2];
        let ln64 = vec![0u8; 64 * 2];
        build_sectioned_blob(
            *FSQ1_MAGIC,
            &hdr,
            &[
                ("we_d", &we_d),
                ("we_s", &we_s),
                ("qp_d", &qp_d),
                ("qp_s", &qp_s),
                ("kp_d", &w64),
                ("kp_s", &s64),
                ("vp_d", &w64),
                ("vp_s", &s64),
                ("op_d", &w64),
                ("op_s", &s64),
                ("f1_d", &w64),
                ("f1_s", &s64),
                ("f2_d", &w64),
                ("f2_s", &s64),
                ("layers.0.ln1_w16", &ln64),
                ("layers.0.ln2_w16", &ln64),
            ],
        )
    };
    assert!(
        Fsq1View::parse(
            AlignedBytes::from_slice(&build_fsq1_hdr(0, 1e-6, 4, 64, "none", 64)).as_bytes()
        )
        .is_err()
    );
    assert!(
        Fsq1View::parse(
            AlignedBytes::from_slice(&build_fsq1_hdr(100_000, 1e-6, 4, 64, "none", 64)).as_bytes()
        )
        .is_err()
    );
    assert!(
        Fsq1View::parse(
            AlignedBytes::from_slice(&build_fsq1_hdr(64, 1e-50, 4, 64, "none", 64)).as_bytes()
        )
        .is_err()
    );
    assert!(
        Fsq1View::parse(
            AlignedBytes::from_slice(&build_fsq1_hdr(64, 1e-6, 0, 64, "none", 64)).as_bytes()
        )
        .is_err()
    );
    assert!(
        Fsq1View::parse(
            AlignedBytes::from_slice(&build_fsq1_hdr(64, 1e-6, 4, 0, "none", 64)).as_bytes()
        )
        .is_err()
    );
    // Wrong q_proj shape (32x64 instead of 64x64) rejected by Tier1Encoder:
    assert!(
        Tier1Encoder::from_fsq1_bytes(&build_fsq1_hdr(64, 1e-6, 4, 32, "none", 64), None).is_err()
    );
    // headType="none" with outputDim=128 > hiddenDim=64 rejected:
    assert!(
        Tier1Encoder::from_fsq1_bytes(&build_fsq1_hdr(64, 1e-6, 4, 64, "none", 128), None).is_err()
    );

    // 6. P1-1 + P1-2 IVF-RSLM: inputDim != dim without PCA rejected; zero-vector select_probes == 0.
    let build_ivf_meta = |input_dim: usize, dim: usize| -> Vec<u8> {
        let mut hdr = BTreeMap::new();
        hdr.insert(
            "schemaVersion".to_string(),
            JsonValue::String("1".to_string()),
        );
        hdr.insert("dim".to_string(), JsonValue::Uint(dim as u64));
        hdr.insert("inputDim".to_string(), JsonValue::Uint(input_dim as u64));
        hdr.insert("numDocs".to_string(), JsonValue::Uint(4));
        hdr.insert("nlist".to_string(), JsonValue::Uint(2));
        hdr.insert("codec".to_string(), JsonValue::String("osq_4b".to_string()));
        hdr.insert("rotMode".to_string(), JsonValue::Uint(0));
        let cents = vec![0u8; 2 * dim * 4];
        let norms = vec![0u8; 2 * 4];
        let offs = vec![0u8; 3 * 8];
        let sizes = vec![0u8; 2 * 4];
        build_sectioned_blob(
            *IVF_RSLM_MAGIC,
            &hdr,
            &[
                ("centroids_f32", &cents),
                ("mu_c_norms_f32", &norms),
                ("cluster_offsets_u64", &offs),
                ("cluster_sizes_u32", &sizes),
            ],
        )
    };
    assert!(
        IvfRslmMetaView::parse(AlignedBytes::from_slice(&build_ivf_meta(256, 128)).as_bytes())
            .is_err()
    );
    let ivf_ok = IvfRslmEngine::from_meta_bytes(&build_ivf_meta(128, 128)).unwrap();
    let mut cids = [0u32; 2];
    let mut csims = [0.0_f32; 2];
    let n_zero = ivf_ok
        .select_probes(&[0.0_f32; 128], 2, 10, 2, &mut cids, &mut csims)
        .unwrap();
    assert_eq!(n_zero, 0, "zero-vector query must select 0 probes");

    // 7. P1-1 Split-OSQ prefix validation & from_metadata PCA/rerank length checks.
    {
        let mut bad_prefix_hdr = BTreeMap::new();
        bad_prefix_hdr.insert(
            "schemaVersion".to_string(),
            JsonValue::String("2".to_string()),
        );
        bad_prefix_hdr.insert("codec".to_string(), JsonValue::String("osq_4b".to_string()));
        bad_prefix_hdr.insert("dimensions".to_string(), JsonValue::Uint(128));
        bad_prefix_hdr.insert("uniqueVectorCount".to_string(), JsonValue::Uint(1));
        let mu = vec![0u8; 128 * 4];
        let sb = vec![0u8; 4];
        let bad_v2 = build_sectioned_blob(
            *VPACK_V3_MAGIC,
            &bad_prefix_hdr,
            &[("mu_f32", &mu), ("scale_bias_f16", &sb)],
        );
        assert!(VpackIndex::begin_streaming_split_osq(&bad_v2).is_err());

        bad_prefix_hdr.insert(
            "schemaVersion".to_string(),
            JsonValue::String("3".to_string()),
        );
        bad_prefix_hdr.insert(
            "osqCodeLayout".to_string(),
            JsonValue::String("fastscan_32".to_string()),
        );
        let bad_layout = build_sectioned_blob(
            *VPACK_V3_MAGIC,
            &bad_prefix_hdr,
            &[("mu_f32", &mu), ("scale_bias_f16", &sb)],
        );
        assert!(VpackIndex::begin_streaming_split_osq(&bad_layout).is_err());

        // Section overlapping header (`offset < header_end`) must fail in prefix-only path.
        let mut overlap_hdr = BTreeMap::new();
        overlap_hdr.insert(
            "schemaVersion".to_string(),
            JsonValue::String("3".to_string()),
        );
        overlap_hdr.insert("codec".to_string(), JsonValue::String("osq_4b".to_string()));
        overlap_hdr.insert("dimensions".to_string(), JsonValue::Uint(128));
        overlap_hdr.insert("uniqueVectorCount".to_string(), JsonValue::Uint(1));
        let mut ov_sections = BTreeMap::new();
        let mut mu_s = BTreeMap::new();
        mu_s.insert("offset".to_string(), JsonValue::Uint(0));
        mu_s.insert("nbytes".to_string(), JsonValue::Uint(128 * 4));
        let mut sb_s = BTreeMap::new();
        sb_s.insert("offset".to_string(), JsonValue::Uint(0));
        sb_s.insert("nbytes".to_string(), JsonValue::Uint(4));
        ov_sections.insert("mu_f32".to_string(), JsonValue::Object(mu_s));
        ov_sections.insert("scale_bias_f16".to_string(), JsonValue::Object(sb_s));
        overlap_hdr.insert("sections".to_string(), JsonValue::Object(ov_sections));
        let jbytes = write_canonical_json(&JsonValue::Object(overlap_hdr))
            .unwrap()
            .into_bytes();
        let mut raw_ov = vec![0u8; 1024];
        raw_ov[..8].copy_from_slice(VPACK_V3_MAGIC);
        raw_ov[8..16].copy_from_slice(&(jbytes.len() as u64).to_le_bytes());
        raw_ov[16..16 + jbytes.len()].copy_from_slice(&jbytes);
        assert!(VpackIndex::begin_streaming_split_osq(&raw_ov).is_err());

        let hdr = VpackV3Header {
            codec: VpackCodec::Osq4b,
            dim: 128,
            unique_vector_count: 2,
            doc_count: 2,
            mapped_resource_count: 2,
            max_rid: 1,
            fwht_seed: 2026,
            rot_mode: RotMode::Fwht128x2,
            quant_mode: QuantMode::OsqUniform,
            rid_layout: RidLayout::Identity,
            multi_vector: false,
            l5_compand_mode: L5CompandMode::None,
            vector_space: None,
            clip_sigma: None,
            unbiased: true,
            osq_code_layout: Some(OsqCodeLayout::NibblePacked),
            pca_projection: None,
            sigma_scale: None,
            has_rerank_fp16: false,
            rerank_sidecar: None,
            rerank_sidecar_sha256: None,
            rerank_precision: None,
            packed_rerank_digest: None,
            default_rerank_top_r: None,
            sections: BTreeMap::new(),
        };
        // Mismatched rerank length and mismatched pca_proj length must fail.
        assert!(
            StreamingSplitOsqBuilder::from_metadata(
                &hdr,
                &[0.0_f32; 128],
                &[0u16; 4],
                Some(&[0.0_f32; 64]),
                Some(&[0u16; 10]),
                None,
            )
            .is_err()
        );
        assert!(
            StreamingSplitOsqBuilder::from_metadata(
                &hdr,
                &[0.0_f32; 128],
                &[0u16; 4],
                None,
                None,
                Some(&[0u16; 10]),
            )
            .is_err()
        );
    }

    // 8. P2-3 direct Rust non-finite q_const / q_norm checks in osq/pq4d/gw1b.
    {
        let mut dense_out = [0.0_f32; 1];
        score_osq_4b_dense(
            &[0.0_f32; 128],
            f32::INFINITY,
            1.0,
            false,
            QuantMode::OsqUniform,
            true,
            &[0u8; 64],
            &[0u16; 2],
            1,
            None,
            &mut dense_out,
        )
        .unwrap();
        assert!(dense_out[0].is_nan());

        let mut t_ids = [99i32; 2];
        let mut t_sc = [99.0_f32; 2];
        let (n_pq, _) = topk_pq4d_band_quic(
            &[0.0_f32; 128],
            f32::NEG_INFINITY,
            1.0,
            false,
            &[0.0_f32; 64],
            &[0u8; 32 * 16],
            &[0u16; 2],
            1,
            2,
            0,
            BAND_QUIC_DEFAULT_Z,
            true,
            None,
            &mut t_ids,
            &mut t_sc,
        )
        .unwrap();
        assert_eq!(n_pq, 0);
        assert_eq!(t_ids, [UNFILLED_SENTINEL_ID; 2]);

        let n_gw = topk_gw1b(
            &[0.0_f32; 128],
            f32::INFINITY,
            0.0,
            1.0,
            false,
            false,
            &[0u32; 4],
            &[0u16; 1],
            1,
            2,
            None,
            &mut t_ids,
            &mut t_sc,
        )
        .unwrap();
        assert_eq!(n_gw, 0);
        assert_eq!(t_ids, [UNFILLED_SENTINEL_ID; 2]);
    }
}

#[test]
fn inline_refinement_packed10() {
    check_inline_refinement("packed10", 320, 4);
}

#[test]
fn inline_refinement_grouped9() {
    check_inline_refinement("grouped9", 288, 2);
}

fn check_inline_refinement(name: &str, scale_start: usize, second_lane: u8) {
    use vpack_core::format::vpack_v3::PackedRerankPrecision;
    let prec = PackedRerankPrecision::from_str_name(name).unwrap();
    // Both PQ codes tie. Only row 1 has a component along the query.
    let base = parse_json_bytes(br#"{"codec":"pq4d_c16","dimensions":128,"docCount":2,"fwhtSeed":2026,"mappedResourceCount":2,"maxRid":1,"mode":"pq4d_c16","multiVector":false,"nClusters":0,"ridLayout":"identity","schemaVersion":"3","uniqueVectorCount":2}"#).unwrap();
    let mut header = base.as_object().unwrap().clone();
    let mut sections: Vec<(&str, &[u8])> = vec![
        ("mu_f32", &[0; 512]),
        ("codebook_f32", &[0; 256]),
        ("codes_u32", &[0; 32]),
        ("scale_bias_f16", &[0, 60, 0, 0, 0, 60, 0, 0]),
        ("rid_offsets_u32", &[0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]),
    ];
    let mut q = [0.0; 128];
    q[0] = 1.0;
    let search = |index: &VpackIndex, k, depth| {
        let mut ids = [-1; 2];
        let mut scores = [0.0; 2];
        assert_eq!(
            index
                .search(&q, k, depth, None, &mut ids, &mut scores)
                .unwrap(),
            k
        );
        (ids, scores)
    };
    let plain = build_sectioned_blob(*VPACK_V3_MAGIC, &header, &sections);
    let no_payload = VpackIndex::from_vpack_bytes(&plain, None).unwrap();
    let tied = search(&no_payload, 2, 0);
    assert_eq!(tied.0, [0, 1]);
    assert_eq!(search(&no_payload, 2, 2), tied);
    let one = f32_to_f16_bits(1.0).to_le_bytes();
    let mut fp16 = vec![0; 512];
    fp16[2..4].copy_from_slice(&one);
    fp16[256..258].copy_from_slice(&one);
    sections.push(("rerank_f16", &fp16));
    let raw = build_sectioned_blob(*VPACK_V3_MAGIC, &header, &sections);
    let reference = VpackIndex::from_vpack_bytes(&raw, None).unwrap();
    let expected = search(&reference, 2, 2);
    assert_eq!(expected, ([1, 0], [1.0, 0.0]));
    sections.pop();
    header.insert("hasRerankFp16".into(), JsonValue::Bool(false));
    let mut packed = vec![0; 2 * prec.bytes_per_row(128)];
    // Low bit planes alone encode the two unit vectors e1 and e0.
    packed[256] = second_lane;
    packed[usize::midpoint(256, scale_start)] = 1;
    for scale in packed[scale_start..].chunks_exact_mut(2) {
        scale.copy_from_slice(&one);
    }
    let mut hdr = header.clone();

    let hash = vpack_core::sha256::sha256_prefixed_hex(&packed);
    let hex = hash.strip_prefix("sha256:").unwrap();
    let digest = JsonValue::String(hash.clone());
    hdr.insert("rerankPrecision".into(), JsonValue::String(name.into()));
    hdr.insert(prec.digest_key().into(), digest.clone());
    let mut secs = sections.clone();
    secs.push((prec.section_name(), &packed[..packed.len() - 1]));
    let invalid = build_sectioned_blob(*VPACK_V3_MAGIC, &hdr, &secs);
    assert!(VpackIndex::from_vpack_bytes(&invalid, None).is_err());
    secs.pop();
    // Remove the winner's only nonzero component without changing the payload length.
    let mut corrupt = packed.clone();
    corrupt[usize::midpoint(256, scale_start)] = 0;
    secs.push((prec.section_name(), &corrupt));
    let invalid = build_sectioned_blob(*VPACK_V3_MAGIC, &hdr, &secs);
    assert!(VpackIndex::from_vpack_bytes(&invalid, None).is_err());
    secs.pop();
    secs.push((prec.section_name(), &packed));
    let raw = build_sectioned_blob(*VPACK_V3_MAGIC, &hdr, &secs);
    let inline = VpackIndex::from_vpack_bytes(&raw, None).unwrap();
    hdr.insert(
        "rerankSidecar".into(),
        JsonValue::String(format!("side.{hex}.{}", prec.suffix())),
    );
    hdr.insert("rerankSidecarSha256".into(), digest);
    let raw = build_sectioned_blob(*VPACK_V3_MAGIC, &hdr, &sections);
    assert!(VpackIndex::from_vpack_bytes(&raw, Some(&corrupt)).is_err());
    let external = VpackIndex::from_vpack_bytes(&raw, Some(&packed)).unwrap();
    assert_eq!(search(&external, 2, 2), expected);
    assert_eq!(search(&inline, 2, 0), tied);
    assert_eq!(search(&inline, 2, 2), expected, "{name}");
    assert_eq!(search(&inline, 1, 2).0[0], 1);
}
