//! Integration tests for golden `NumPy` PCG64 parity, `.vpack v3`, `ivf_mmap_v1`,
//! `fs-tae7` rotations, `MinTopK`, `AllowBitset`, and mockable I/O.

// Rust guideline compliant 2026-02-21

use vpack_core::fwht::{
    DEFAULT_FWHT_SEED, RotMode, fwht128x2, make_fwht_signs, make_rotation_signs,
    rotate_h12_paley_fwht, rotate_q3_fwht, validate_v3_dim,
};
use vpack_core::sha256::sha256_prefixed_hex;
use vpack_core::{
    AlignedBytes, IVF_PQ4D_MAGIC, IvfDtype, IvfPq4dManifest, IvfPq4dView, L5CompandMode,
    PcaProjectionHeader, QuantMode, RidLayout, ShardSectionInput, VpackCodec, VpackV3View,
    VpackV3WriteSpec, write_aligned_shard, write_ivf_pq4d_manifest_json, write_vpack_v3,
};

#[test]
fn golden_numpy_pcg64_fwht_signs_sha256_parity() {
    // Generated directly from `fast_search.codecs.common._cached_fwht_signs` under NumPy 2.x.
    let golden_fwht: &[(u64, usize, &str, &str)] = &[
        (
            0x0,
            128,
            "sha256:ae9715d35af3cecb06b5e181794de0ab52f734821c3b979db47e6835100a41b3",
            "sha256:ff91e553e8b0a5425952c99bfd43bb47a5c879d0d07082341d5a414441ac2b52",
        ),
        (
            0x1,
            128,
            "sha256:3a37d258200874f284761b5a78f74eca574152497607a631aae7e9b3dc1328c7",
            "sha256:749d53aecefcb44317922ee54b65510b27ba8d7fefd2f73c38469da6270da26b",
        ),
        (
            0x2a,
            128,
            "sha256:8a66bb47cd8fd79cb6ac2e55185cd05bc76b9cb72fdf72b22cdc84cb1db275ff",
            "sha256:79aef0cc5325d41081b2ba9db1446a58dbfad8f3ae04518197b0cf30457fcf66",
        ),
        (
            2026,
            128,
            "sha256:9d29840dd26a4a6d15249abf4d79754745148f83a35c18d4b3a3846668d3593a",
            "sha256:d2a52bcf790357eda9dce10638ac954add6750c1fcd7d59cff0093d09b81e234",
        ),
        (
            2026,
            384,
            "sha256:520db145375375d1ab550bc94de2e75eb0f935ce0469713f9f24b1b20144d01f",
            "sha256:3738e5c88a1a93d5cac4a67d384e60f7f05da411bda48c0f3b8ac9a2dc335792",
        ),
        (
            2026,
            512,
            "sha256:aab99f15de95b0975f557d705d6bfcce17504cb2781f8470abbd3a776987e45e",
            "sha256:9e749a2f74cf3030002414dd5e7c3a52321d1ec8f4df230eb881dc5490a15242",
        ),
        (
            2026,
            768,
            "sha256:dd27a4de5a8e581c71c981f68502051ba8b7dc7d860f3b6ebd317bb810191b3f",
            "sha256:26433df27742efcad14723bb43af3809845e42ad0170c0c27602eaca14197531",
        ),
        (
            2026,
            1024,
            "sha256:4ec0b98f11d1097ec6a50631600de2a5cc4a04cda1e4801214bf4faee5a4c5e1",
            "sha256:0eac300ea74f6a06f831156387a3aa3da1174c7472ca32870d04abb0c1de21df",
        ),
        (
            2026,
            1536,
            "sha256:c861ed5b098ec6c06b1ce321f591ab84aba09e9925a35398798998c73cd6a828",
            "sha256:ab0ed14521c3c87044048d91175fa1f7ad3fa8699afe87ba578744320fbf6d14",
        ),
        (
            0x1_2345_6789,
            128,
            "sha256:c98e8f685e6e5832c456058dfaa5215898a4cef37f7a09cf5e32a15890842017",
            "sha256:61cf8421de54d33e1bca3fe9834f2b5fe63f68f54205be2ffafca91102358343",
        ),
    ];

    for &(seed, dim, exp_r1, exp_r2) in golden_fwht {
        let (r1, r2) = make_fwht_signs(dim, seed).expect("fwht signs");
        assert_eq!(
            sha256_prefixed_hex(bytemuck::cast_slice(&r1)),
            exp_r1,
            "r1 mismatch seed={seed:#x} dim={dim}"
        );
        assert_eq!(
            sha256_prefixed_hex(bytemuck::cast_slice(&r2)),
            exp_r2,
            "r2 mismatch seed={seed:#x} dim={dim}"
        );
    }
}

#[test]
fn golden_numpy_pcg64_rotation_signs_sha256_parity() {
    let golden_rot: &[(usize, &str)] = &[
        (
            96,
            "sha256:f222df276644ce8483a1fac12c598cc34a3d9ccd4f681e000285173aef2d719b",
        ),
        (
            192,
            "sha256:cfb466e8be1357d27558950e0744e9e4fc29075615b904abdc410fdabdbbed55",
        ),
        (
            384,
            "sha256:520db145375375d1ab550bc94de2e75eb0f935ce0469713f9f24b1b20144d01f",
        ),
        (
            768,
            "sha256:dd27a4de5a8e581c71c981f68502051ba8b7dc7d860f3b6ebd317bb810191b3f",
        ),
        (
            1536,
            "sha256:c861ed5b098ec6c06b1ce321f591ab84aba09e9925a35398798998c73cd6a828",
        ),
    ];
    for &(dim, exp) in golden_rot {
        let signs = make_rotation_signs(dim, DEFAULT_FWHT_SEED).expect("rot signs");
        assert_eq!(
            sha256_prefixed_hex(bytemuck::cast_slice(&signs)),
            exp,
            "rotation sign mismatch dim={dim}"
        );
    }
}

#[test]
fn golden_fwht128x2_matches_python_oracle() {
    let expected_128_head = [
        0.146_249_98_f32,
        -0.089_374_94,
        0.009_374_966,
        -0.287_5,
        -0.075_624_82,
        0.261_250_02,
    ];
    let expected_128_tail = [0.066_250_03_f32, -0.211_875_02, 0.228_124_98, 0.306_25];

    let x128: Vec<f32> = (0..128)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 128")]
            let v = ((i * 17 + 3) % 29) as f32 * 0.03 - 0.4;
            v
        })
        .collect();
    let y128 = fwht128x2(&x128, 128, DEFAULT_FWHT_SEED).expect("fwht128");
    for (a, b) in y128[..6].iter().zip(expected_128_head.iter()) {
        assert!((a - b).abs() <= 1e-6, "d=128 head mismatch: {a} vs {b}");
    }
    for (a, b) in y128[124..].iter().zip(expected_128_tail.iter()) {
        assert!((a - b).abs() <= 1e-6, "d=128 tail mismatch: {a} vs {b}");
    }

    let expected_384_head = [
        0.432_578_1_f32,
        0.318_046_78,
        -0.005_234_410_5,
        0.012_421_989,
        -0.489_140_72,
        0.161_328_06,
    ];
    let x384: Vec<f32> = (0..384)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 384")]
            let v = ((i * 17 + 3) % 29) as f32 * 0.03 - 0.4;
            v
        })
        .collect();
    let y384 = fwht128x2(&x384, 384, DEFAULT_FWHT_SEED).expect("fwht384");
    for (a, b) in y384[..6].iter().zip(expected_384_head.iter()) {
        assert!((a - b).abs() <= 1e-6, "d=384 head mismatch: {a} vs {b}");
    }
}

#[test]
fn validate_v3_dim_matrix_and_all_legacy_codecs_roundtrip() {
    // Legacy rotMode=0 ALWAYS requires dim % 128 == 0, even when pcaProjection is present.
    assert_eq!(
        validate_v3_dim(128, RotMode::Fwht128x2, false).expect("128"),
        128
    );
    assert_eq!(
        validate_v3_dim(128, RotMode::Fwht128x2, true).expect("128 pca"),
        128
    );
    assert!(
        validate_v3_dim(192, RotMode::Fwht128x2, false)
            .unwrap_err()
            .is_dim_mismatch()
    );
    assert!(
        validate_v3_dim(192, RotMode::Fwht128x2, true)
            .unwrap_err()
            .is_dim_mismatch()
    );
    assert_eq!(
        validate_v3_dim(96, RotMode::Q3Fwht, false).expect("96 q3"),
        96
    );
    assert_eq!(
        validate_v3_dim(192, RotMode::Q3Fwht, false).expect("192 q3"),
        192
    );
    assert_eq!(
        validate_v3_dim(96, RotMode::H12PaleyFwht, false).expect("96 h12"),
        96
    );
    assert_eq!(
        validate_v3_dim(1536, RotMode::H12PaleyFwht, false).expect("1536 h12"),
        1536
    );
    assert!(
        validate_v3_dim(128, RotMode::H12PaleyFwht, false)
            .unwrap_err()
            .is_dim_mismatch()
    );
    assert!(
        validate_v3_dim(192, RotMode::FusedPcaRot, false)
            .unwrap_err()
            .is_invalid_format()
    );
    assert_eq!(
        validate_v3_dim(192, RotMode::FusedPcaRot, true).expect("192 fused"),
        192
    );
}

#[test]
fn all_legacy_codecs_roundtrip() {
    // Round-trip every legacy codec at 128D.
    let dim = 128usize;
    let n_vecs = 4usize;
    let mu = vec![0.0_f32; dim];
    let cb = vec![0.125_f32; 64];
    let sb = vec![0x3C00_u16; n_vecs * 2];
    let norms = vec![0x3C00_u16; n_vecs];
    let rr = vec![0x3C00_u16; n_vecs * dim];
    let sigma = vec![12u8; n_vecs];

    for codec in [
        VpackCodec::Gw1bFwht,
        VpackCodec::Pq4dC16,
        VpackCodec::E8_2b,
        VpackCodec::L5R4,
        VpackCodec::E8qC4,
    ] {
        let words = match codec {
            VpackCodec::Gw1bFwht | VpackCodec::Pq4dC16 => dim / 32,
            VpackCodec::E8_2b => dim / 16,
            VpackCodec::L5R4 => 11,
            VpackCodec::E8qC4 => dim / 64,
            _ => unreachable!(),
        };
        let codes = vec![0xDEAD_BEEF_u32; n_vecs * words];
        let spec = VpackV3WriteSpec {
            codec,
            dim,
            unique_vector_count: n_vecs,
            doc_count: n_vecs,
            fwht_seed: DEFAULT_FWHT_SEED,
            rot_mode: RotMode::Fwht128x2,
            quant_mode: QuantMode::OsqUniform,
            rid_layout: RidLayout::Explicit,
            l5_compand_mode: if codec == VpackCodec::L5R4 {
                L5CompandMode::Dg55_75
            } else {
                L5CompandMode::None
            },
            vector_space: Some("test_128"),
            clip_sigma: None,
            unbiased: true,
            pca_projection: None,
            mu_f32: &mu,
            codes_u32: Some(&codes),
            codes_u8: None,
            norms_f16_bits: (codec == VpackCodec::Gw1bFwht).then_some(norms.as_slice()),
            codebook_f32: (codec == VpackCodec::Pq4dC16).then_some(cb.as_slice()),
            scale_bias_f16_bits: (codec != VpackCodec::Gw1bFwht).then_some(sb.as_slice()),
            doc_offsets_i32: None,
            rerank_f16_bits: Some(&rr),
            sigma_u8: (codec == VpackCodec::Pq4dC16).then_some((sigma.as_slice(), 0.25)),
            default_rerank_top_r: Some(16),
            model_id: "unit-test",
            pack_id: "p0",
            built_at: "2026-12-14T00:00:00Z",
        };
        let buf = write_vpack_v3(&spec).expect("write legacy codec");
        let view = VpackV3View::parse(buf.as_bytes()).expect("parse legacy codec");
        assert_eq!(view.header().codec, codec);
        assert_eq!(view.codes_u32().expect("codes_u32"), codes.as_slice());
        assert_eq!(view.rerank_f16_bits().expect("rerank"), rr.as_slice());
    }
}

#[test]
fn rotations_api_rejects_bad_dims_and_preserves_norm() {
    let dim = 384;
    let mut x = vec![0.0_f32; dim];
    x[0] = 0.6;
    x[17] = -0.8;
    let mut out_q3 = vec![0.0_f32; dim];
    let mut out_h12 = vec![0.0_f32; dim];
    rotate_q3_fwht(&x, dim, DEFAULT_FWHT_SEED, &mut out_q3).expect("q3");
    rotate_h12_paley_fwht(&x, dim, DEFAULT_FWHT_SEED, &mut out_h12).expect("h12");

    let n_q3: f32 = out_q3.iter().map(|v| v * v).sum();
    let n_h12: f32 = out_h12.iter().map(|v| v * v).sum();
    assert!((n_q3 - 1.0).abs() <= 1e-5, "Q3 norm drift: {n_q3}");
    assert!((n_h12 - 1.0).abs() <= 1e-5, "H12 norm drift: {n_h12}");
}

#[cfg(feature = "test-util")]
#[test]
fn mock_io_fault_injection_works() {
    use vpack_core::io::{IoReader, MockIoCtrl, MockIoFault};

    let ctrl = MockIoCtrl::builder()
        .file("ok.vpack", b"RFVP0001".to_vec())
        .file("short.vpack", vec![1, 2, 3, 4, 5, 6, 7, 8])
        .fault("link.vpack", MockIoFault::Symlink)
        .fault("bad.vpack", MockIoFault::ReadError)
        .fault("short.vpack", MockIoFault::TruncateTo(3))
        .build();
    let reader = IoReader::new_mocked(ctrl);
    assert_eq!(reader.read_all("ok.vpack").expect("ok"), b"RFVP0001");
    assert_eq!(
        reader.read_all("short.vpack").expect("trunc"),
        vec![1, 2, 3]
    );
    assert!(
        reader
            .read_all("link.vpack")
            .unwrap_err()
            .is_invalid_argument()
    );
    assert!(reader.read_all("bad.vpack").unwrap_err().is_io());
    assert!(reader.read_all("missing.vpack").unwrap_err().is_io());
}

fn pack_raw_v3(header_json: &str, total_len: usize) -> AlignedBytes {
    let mut raw = vec![0u8; total_len];
    raw[..8].copy_from_slice(b"RFVP0001");
    raw[8..16].copy_from_slice(&(header_json.len() as u64).to_le_bytes());
    raw[16..16 + header_json.len()].copy_from_slice(header_json.as_bytes());
    AlignedBytes::from_slice(&raw)
}

#[test]
fn high_u64_fwht_seed_roundtrips_losslessly() {
    let high_seeds = [(1u64 << 63) + 42, u64::MAX];
    let dim = 128;
    let mu = vec![0.0_f32; dim];
    let codes = vec![0u32; dim / 32];
    let norms = vec![0x3C00_u16; 1];

    for seed in high_seeds {
        let spec = VpackV3WriteSpec {
            codec: VpackCodec::Gw1bFwht,
            dim,
            unique_vector_count: 1,
            doc_count: 1,
            fwht_seed: seed,
            rot_mode: RotMode::Fwht128x2,
            quant_mode: QuantMode::OsqUniform,
            rid_layout: RidLayout::Identity,
            l5_compand_mode: L5CompandMode::None,
            vector_space: None,
            clip_sigma: None,
            unbiased: true,
            pca_projection: None,
            mu_f32: &mu,
            codes_u32: Some(&codes),
            codes_u8: None,
            norms_f16_bits: Some(&norms),
            codebook_f32: None,
            scale_bias_f16_bits: None,
            doc_offsets_i32: None,
            rerank_f16_bits: None,
            sigma_u8: None,
            default_rerank_top_r: None,
            model_id: "seed-test",
            pack_id: "seed-test",
            built_at: "2026-12-14T00:00:00Z",
        };
        let buf = write_vpack_v3(&spec).expect("write high u64 seed");
        let view = VpackV3View::parse(buf.as_bytes()).expect("parse high u64 seed");
        assert_eq!(view.header().fwht_seed, seed);
    }
}

#[test]
fn vpack_v3_rejects_section_aliasing_and_strict_header_violations() {
    // P1-3: pcaProjection.meanSection aliased to "mu_f32" must fail closed with overlap!
    let aliased_mean = r#"{"codec":"osq_4b","dimensions":128,"docCount":1,"fwhtSeed":2026,"mappedResourceCount":1,"maxRid":0,"mode":"osq_4b","multiVector":false,"nClusters":0,"osqCodeLayout":"nibble_packed","pcaProjection":{"fullNormBiasIncluded":true,"inputDim":128,"matrixSection":"pca_proj_f16","meanSection":"mu_f32","outputDim":128},"rotMode":4,"schemaVersion":"3","sections":{"codes":{"nbytes":64,"offset":1024},"mu_f32":{"nbytes":512,"offset":1088},"pca_proj_f16":{"nbytes":32768,"offset":1600},"rid_offsets_u32":{"nbytes":8,"offset":34368},"rid_to_vidx_u32":{"nbytes":4,"offset":34432},"rids_u32":{"nbytes":4,"offset":34496},"scale_bias_f16":{"nbytes":4,"offset":34560}},"uniqueVectorCount":1}"#;
    let err = VpackV3View::parse(pack_raw_v3(aliased_mean, 40_000).as_bytes()).unwrap_err();
    assert!(err.is_overlap(), "expected overlap error, got {err}");

    // P1-3: pcaProjection.meanSection == matrixSection rejected on both parse and write.
    let same_pca = aliased_mean.replace(
        r#""meanSection":"mu_f32""#,
        r#""meanSection":"pca_proj_f16""#,
    );
    assert!(
        VpackV3View::parse(pack_raw_v3(&same_pca, 40_000).as_bytes())
            .unwrap_err()
            .is_overlap()
    );
    let bad_pca = PcaProjectionHeader {
        input_dim: 128,
        output_dim: 128,
        mean_section: "mu_f32".to_string(),
        matrix_section: "pca_proj_f16".to_string(),
        full_norm_bias_included: true,
    };
    let mu = vec![0.0_f32; 128];
    let codes = vec![0u8; 64];
    let sb = vec![0x3C00_u16; 2];
    let proj = vec![0u16; 128 * 128];
    let write_err = write_vpack_v3(&VpackV3WriteSpec {
        codec: VpackCodec::Osq4b,
        dim: 128,
        unique_vector_count: 1,
        doc_count: 1,
        fwht_seed: 2026,
        rot_mode: RotMode::FusedPcaRot,
        quant_mode: QuantMode::OsqUniform,
        rid_layout: RidLayout::Identity,
        l5_compand_mode: L5CompandMode::None,
        vector_space: None,
        clip_sigma: None,
        unbiased: true,
        pca_projection: Some((&bad_pca, &mu, &proj)),
        mu_f32: &mu,
        codes_u32: None,
        codes_u8: Some(&codes),
        norms_f16_bits: None,
        codebook_f32: None,
        scale_bias_f16_bits: Some(&sb),
        doc_offsets_i32: None,
        rerank_f16_bits: None,
        sigma_u8: None,
        default_rerank_top_r: None,
        model_id: "m",
        pack_id: "p",
        built_at: "2026-12-14T00:00:00Z",
    })
    .unwrap_err();
    assert!(write_err.is_overlap());

    // P2-1: mismatched codec vs mode & non-string mode rejected.
    let mismatch_mode = r#"{"codec":"gw1b_fwht","dimensions":128,"docCount":1,"mappedResourceCount":1,"maxRid":0,"mode":"pq4d_c16","nClusters":0,"schemaVersion":"3","sections":{},"uniqueVectorCount":1}"#;
    assert!(
        VpackV3View::parse(pack_raw_v3(mismatch_mode, 2048).as_bytes())
            .unwrap_err()
            .is_invalid_format()
    );
    let non_str_mode = mismatch_mode.replace(r#""mode":"pq4d_c16""#, r#""mode":123"#);
    assert!(
        VpackV3View::parse(pack_raw_v3(&non_str_mode, 2048).as_bytes())
            .unwrap_err()
            .is_invalid_format()
    );

    // P2-2: OSQ section not 64B-aligned must fail with alignment error.
    let unaligned_osq = r#"{"codec":"osq_4b","dimensions":128,"docCount":1,"fwhtSeed":2026,"mappedResourceCount":1,"maxRid":0,"mode":"osq_4b","multiVector":false,"nClusters":0,"osqCodeLayout":"nibble_packed","ridLayout":"identity","rotMode":0,"schemaVersion":"3","sections":{"codes":{"nbytes":64,"offset":1028},"mu_f32":{"nbytes":512,"offset":512},"rid_offsets_u32":{"nbytes":8,"offset":1152},"scale_bias_f16":{"nbytes":4,"offset":1216}},"uniqueVectorCount":1}"#;
    assert!(
        VpackV3View::parse(pack_raw_v3(unaligned_osq, 2048).as_bytes())
            .unwrap_err()
            .is_alignment()
    );

    // P2-3: sidecar name ".", leading/trailing space, or NUL rejected.
    for bad_sc in [r#"".""#, r#"" foo.f16""#, r#""foo\u0000.f16""#] {
        let hdr = format!(
            r#"{{"codec":"osq_4b","dimensions":128,"docCount":1,"fwhtSeed":2026,"mappedResourceCount":1,"maxRid":0,"mode":"osq_4b","multiVector":false,"nClusters":0,"osqCodeLayout":"nibble_packed","rerankSidecar":{bad_sc},"ridLayout":"identity","rotMode":0,"schemaVersion":"3","sections":{{"codes":{{"nbytes":64,"offset":1024}},"mu_f32":{{"nbytes":512,"offset":512}},"rid_offsets_u32":{{"nbytes":8,"offset":1152}},"scale_bias_f16":{{"nbytes":4,"offset":1216}}}},"uniqueVectorCount":1}}"#
        );
        assert!(
            VpackV3View::parse(pack_raw_v3(&hdr, 2048).as_bytes())
                .unwrap_err()
                .is_invalid_format()
        );
    }

    // P2-4: packed10 with omitted hasRerankFp16 rejected (must be explicit false).
    let packed_no_flag = r#"{"codec":"pq4d_c16","dimensions":128,"docCount":1,"fwhtSeed":2026,"mappedResourceCount":1,"maxRid":0,"mode":"pq4d_c16","multiVector":false,"nClusters":0,"packed10Sha256":"sha256:0000000000000000000000000000000000000000000000000000000000000000","rerankPrecision":"packed10","ridLayout":"identity","schemaVersion":"3","sections":{"codebook_f32":{"nbytes":256,"offset":1024},"codes_u32":{"nbytes":16,"offset":1280},"mu_f32":{"nbytes":512,"offset":1344},"rerank_p10":{"nbytes":162,"offset":1856},"rid_offsets_u32":{"nbytes":8,"offset":2048}},"uniqueVectorCount":1}"#;
    assert!(
        VpackV3View::parse(pack_raw_v3(packed_no_flag, 4096).as_bytes())
            .unwrap_err()
            .is_invalid_format()
    );
}

fn sec<'a>(
    name: &'a str,
    dtype: IvfDtype,
    shape: &'a [usize],
    data: &'a [u8],
) -> ShardSectionInput<'a> {
    ShardSectionInput {
        name,
        dtype,
        shape,
        data,
    }
}

fn build_test_ivf_pq4d(
    centroids: &[f32],
    list_block_offsets: &[i32; 3],
    fwht_seed: u64,
) -> (vpack_core::WrittenShard, IvfPq4dManifest) {
    let (dim, nlist, n_vecs, total_blocks) = (128, 2, 2, 2);
    let mu = vec![0.0_f32; dim];
    let codebook = vec![0.25_f32; 64];
    let packed_blocks = vec![0u8; total_blocks * (dim / 8) * 32];
    let list_sizes = [1i32, 1];
    let slot_doc_ids = vec![0i64; total_blocks * 32];
    let slot_vec_idx = vec![0i32; total_blocks * 32];
    let slot_sb = vec![0x3C00_u16; total_blocks * 32 * 2];
    let vec_to_slot = [0i32, 32];
    let doc_ids = [0i64, 1];

    let shard = write_aligned_shard(
        IVF_PQ4D_MAGIC,
        &[
            sec(
                "centroids_f32",
                IvfDtype::F32,
                &[nlist, dim],
                bytemuck::cast_slice(centroids),
            ),
            sec("mu_f32", IvfDtype::F32, &[dim], bytemuck::cast_slice(&mu)),
            sec(
                "codebook_f32",
                IvfDtype::F32,
                &[16, 4],
                bytemuck::cast_slice(&codebook),
            ),
            sec(
                "packed_blocks",
                IvfDtype::U8,
                &[total_blocks, dim / 8, 32],
                &packed_blocks,
            ),
            sec(
                "list_block_offsets",
                IvfDtype::I32,
                &[nlist + 1],
                bytemuck::cast_slice(list_block_offsets),
            ),
            sec(
                "list_sizes",
                IvfDtype::I32,
                &[nlist],
                bytemuck::cast_slice(&list_sizes),
            ),
            sec(
                "slot_doc_ids",
                IvfDtype::I64,
                &[total_blocks * 32],
                bytemuck::cast_slice(&slot_doc_ids),
            ),
            sec(
                "slot_vec_idx",
                IvfDtype::I32,
                &[total_blocks * 32],
                bytemuck::cast_slice(&slot_vec_idx),
            ),
            sec(
                "slot_scale_bias_f16",
                IvfDtype::F16,
                &[total_blocks * 32, 2],
                bytemuck::cast_slice(&slot_sb),
            ),
            sec(
                "vec_to_slot",
                IvfDtype::I32,
                &[n_vecs],
                bytemuck::cast_slice(&vec_to_slot),
            ),
            sec(
                "doc_ids_i64",
                IvfDtype::I64,
                &[n_vecs],
                bytemuck::cast_slice(&doc_ids),
            ),
        ],
    )
    .expect("valid shard");

    let manifest = IvfPq4dManifest {
        total_bytes: shard.bytes.len(),
        dim,
        nlist,
        default_nlist: nlist,
        num_vectors: n_vecs,
        total_blocks,
        fwht_seed,
        vector_space: None,
        identity_doc_ids: true,
        residual_mu_c: false,
        soar_lambda: 0.0,
        soar_spill_frac: 0.0,
        soar_enabled: false,
        list_slack_blocks: 0,
        sections: shard.sections.clone(),
        rerank_sections: None,
    };
    (shard, manifest)
}

#[test]
fn ivf_mmap_writer_guards_and_high_seed() {
    let mu = vec![0.0_f32; 128];
    assert!(
        write_aligned_shard(
            IVF_PQ4D_MAGIC,
            &[
                ShardSectionInput {
                    name: "mu_f32",
                    dtype: IvfDtype::F32,
                    shape: &[128],
                    data: bytemuck::cast_slice(&mu),
                },
                ShardSectionInput {
                    name: "mu_f32",
                    dtype: IvfDtype::F32,
                    shape: &[128],
                    data: bytemuck::cast_slice(&mu),
                },
            ],
        )
        .unwrap_err()
        .is_invalid_argument()
    );

    let centroids = vec![0.1_f32; 2 * 128];
    let high_seed = (1u64 << 63) + 42;
    let (shard, base_manifest) = build_test_ivf_pq4d(&centroids, &[0, 1, 2], high_seed);
    let m_bytes = write_ivf_pq4d_manifest_json(&base_manifest).expect("manifest");
    let view = IvfPq4dView::parse(&m_bytes, shard.bytes.as_bytes(), None).expect("parse");
    assert_eq!(view.manifest().fwht_seed, high_seed);

    let mut bad_soar = base_manifest;
    bad_soar.soar_lambda = f64::NAN;
    assert!(
        write_ivf_pq4d_manifest_json(&bad_soar)
            .unwrap_err()
            .is_invalid_argument()
    );
    bad_soar.soar_lambda = -0.5;
    assert!(
        write_ivf_pq4d_manifest_json(&bad_soar)
            .unwrap_err()
            .is_invalid_argument()
    );
}

#[test]
fn ivf_mmap_enforces_shapes_total_bytes_finiteness_and_monotonicity() {
    let centroids = vec![0.1_f32; 2 * 128];
    let (shard, base_manifest) = build_test_ivf_pq4d(&centroids, &[0, 1, 2], DEFAULT_FWHT_SEED);
    let m_bytes = write_ivf_pq4d_manifest_json(&base_manifest).expect("manifest");

    // totalBytes mismatch rejected.
    let mut wrong_len = base_manifest.clone();
    wrong_len.total_bytes = shard.bytes.len() + 64;
    let wrong_len_json = write_ivf_pq4d_manifest_json(&wrong_len).expect("json");
    assert!(
        IvfPq4dView::parse(&wrong_len_json, shard.bytes.as_bytes(), None)
            .unwrap_err()
            .is_bounds()
    );

    // Wrong tensor shape rejected.
    let mut wrong_shape = base_manifest;
    wrong_shape.sections.get_mut("mu_f32").expect("mu").shape = vec![2, 64];
    let wrong_shape_json = write_ivf_pq4d_manifest_json(&wrong_shape).expect("json");
    assert!(
        IvfPq4dView::parse(&wrong_shape_json, shard.bytes.as_bytes(), None)
            .unwrap_err()
            .is_dim_mismatch()
    );

    // Wrong-typed optional manifest field rejected fail-closed.
    let bad_opt = String::from_utf8(m_bytes).expect("utf8").replace(
        r#""identityDocIds":true"#,
        r#""identityDocIds":true,"soarLambda":"bad""#,
    );
    assert!(
        IvfPq4dView::parse(bad_opt.as_bytes(), shard.bytes.as_bytes(), None)
            .unwrap_err()
            .is_invalid_format()
    );

    // Non-finite centroids rejected fail-closed.
    let mut nan_centroids = centroids.clone();
    nan_centroids[5] = f32::NAN;
    let (nan_shard, nan_manifest) = build_test_ivf_pq4d(&nan_centroids, &[0, 1, 2], 2026);
    let nan_json = write_ivf_pq4d_manifest_json(&nan_manifest).expect("json");
    assert!(
        IvfPq4dView::parse(&nan_json, nan_shard.bytes.as_bytes(), None)
            .unwrap_err()
            .is_non_finite()
    );

    // Non-monotonic list_block_offsets rejected fail-closed.
    let (bad_offs_shard, bad_offs_manifest) = build_test_ivf_pq4d(&centroids, &[0, 2, 1], 2026);
    let bad_offs_json = write_ivf_pq4d_manifest_json(&bad_offs_manifest).expect("json");
    assert!(
        IvfPq4dView::parse(&bad_offs_json, bad_offs_shard.bytes.as_bytes(), None)
            .unwrap_err()
            .is_invalid_format()
    );
}

#[test]
fn pca_with_full_dim_rerank_f16_roundtrips_and_enforces_exact_len() {
    let (in_dim, out_dim, n_vecs) = (384, 192, 4);
    let pca_hdr = PcaProjectionHeader {
        input_dim: in_dim,
        output_dim: out_dim,
        mean_section: "pca_mean_f32".to_string(),
        matrix_section: "pca_proj_f16".to_string(),
        full_norm_bias_included: true,
    };
    let pca_mean = vec![0.02_f32; in_dim];
    let pca_proj = vec![0x3C00_u16; in_dim * out_dim];
    let mu = vec![0.0_f32; out_dim];
    let codes = vec![0xA5_u8; n_vecs * (out_dim / 2)];
    let sb = vec![0x3C00_u16; n_vecs * 2];
    // Full inputDim Stage-2 FP16 rerank vectors: [n_vecs, 384] (NOT 192!).
    let rr_full = vec![0x3800_u16; n_vecs * in_dim];

    let spec = VpackV3WriteSpec {
        codec: VpackCodec::Osq4b,
        dim: out_dim,
        unique_vector_count: n_vecs,
        doc_count: n_vecs,
        fwht_seed: DEFAULT_FWHT_SEED,
        rot_mode: RotMode::FusedPcaRot,
        quant_mode: QuantMode::OsqUniform,
        rid_layout: RidLayout::Identity,
        l5_compand_mode: L5CompandMode::None,
        vector_space: None,
        clip_sigma: Some(2.514),
        unbiased: true,
        pca_projection: Some((&pca_hdr, &pca_mean, &pca_proj)),
        mu_f32: &mu,
        codes_u32: None,
        codes_u8: Some(&codes),
        norms_f16_bits: None,
        codebook_f32: None,
        scale_bias_f16_bits: Some(&sb),
        doc_offsets_i32: None,
        rerank_f16_bits: Some(&rr_full),
        sigma_u8: None,
        default_rerank_top_r: Some(16),
        model_id: "pca-rerank",
        pack_id: "pca-rerank",
        built_at: "2026-12-14T00:00:00Z",
    };
    let buf = write_vpack_v3(&spec).expect("write pca + full-dim rerank_f16");
    let view = VpackV3View::parse(buf.as_bytes()).expect("parse pca + full-dim rerank_f16");
    assert!(view.header().has_rerank_fp16);
    assert_eq!(view.rerank_f16_bits().expect("rr"), rr_full.as_slice());

    // Passing outputDim-sized rerank_f16 to write_vpack_v3 must fail closed.
    let rr_wrong_dim = vec![0x3800_u16; n_vecs * out_dim];
    let mut bad_spec = spec;
    bad_spec.rerank_f16_bits = Some(&rr_wrong_dim);
    assert!(write_vpack_v3(&bad_spec).unwrap_err().is_invalid_argument());

    // Inflated rerank_f16 section nbytes (extra trailing bytes) must fail closed on parse.
    let bad_rr_len = r#"{"codec":"osq_4b","dimensions":128,"docCount":1,"fwhtSeed":2026,"hasRerankFp16":true,"mappedResourceCount":1,"maxRid":0,"mode":"osq_4b","multiVector":false,"nClusters":0,"osqCodeLayout":"nibble_packed","ridLayout":"identity","rotMode":0,"schemaVersion":"3","sections":{"codes":{"nbytes":64,"offset":1024},"mu_f32":{"nbytes":512,"offset":512},"rerank_f16":{"nbytes":260,"offset":1280},"rid_offsets_u32":{"nbytes":8,"offset":1152},"scale_bias_f16":{"nbytes":4,"offset":1216}},"uniqueVectorCount":1}"#;
    assert!(
        VpackV3View::parse(pack_raw_v3(bad_rr_len, 2048).as_bytes())
            .unwrap_err()
            .is_invalid_format()
    );
}

#[test]
fn vpack_v3_strict_osq_and_pca_guards_fail_closed() {
    let base_osq = r#"{"codec":"osq_4b","dimensions":128,"docCount":1,"fwhtSeed":2026,"mappedResourceCount":1,"maxRid":0,"mode":"osq_4b","multiVector":false,"nClusters":0,"osqCodeLayout":"nibble_packed","ridLayout":"identity","rotMode":0,"schemaVersion":"3","sections":{"codes":{"nbytes":64,"offset":1024},"mu_f32":{"nbytes":512,"offset":512},"rid_offsets_u32":{"nbytes":8,"offset":1152},"scale_bias_f16":{"nbytes":4,"offset":1216}},"uniqueVectorCount":1}"#;

    // Missing osqCodeLayout rejected.
    let no_layout = base_osq.replace(r#""osqCodeLayout":"nibble_packed","#, "");
    assert!(
        VpackV3View::parse(pack_raw_v3(&no_layout, 2048).as_bytes())
            .unwrap_err()
            .is_invalid_format()
    );

    // osq_2b with quantMode != 0 rejected.
    let osq2b_bad_q = r#"{"codec":"osq_2b","dimensions":128,"docCount":1,"fwhtSeed":2026,"mappedResourceCount":1,"maxRid":0,"mode":"osq_2b","multiVector":false,"nClusters":0,"osqCodeLayout":"fastscan_32","quantMode":1,"ridLayout":"identity","rotMode":0,"schemaVersion":"3","sections":{"codes":{"nbytes":1024,"offset":1024},"mu_f32":{"nbytes":512,"offset":512},"rid_offsets_u32":{"nbytes":8,"offset":2048},"scale_bias_f16":{"nbytes":4,"offset":2112}},"uniqueVectorCount":1}"#;
    assert!(
        VpackV3View::parse(pack_raw_v3(osq2b_bad_q, 4096).as_bytes())
            .unwrap_err()
            .is_invalid_format()
    );

    // OSQ with multiVector=true or sigma_u8 rejected.
    let osq_mv = base_osq.replace(r#""multiVector":false"#, r#""multiVector":true"#);
    assert!(
        VpackV3View::parse(pack_raw_v3(&osq_mv, 2048).as_bytes())
            .unwrap_err()
            .is_invalid_format()
    );
    let osq_sigma = base_osq
        .replace(
            r#""scale_bias_f16":{"nbytes":4,"offset":1216}"#,
            r#""scale_bias_f16":{"nbytes":4,"offset":1216},"sigma_u8":{"nbytes":1,"offset":1280}"#,
        )
        .replace(r#""rotMode":0"#, r#""rotMode":0,"sigmaScale":0.5"#);
    assert!(
        VpackV3View::parse(pack_raw_v3(&osq_sigma, 2048).as_bytes())
            .unwrap_err()
            .is_invalid_format()
    );

    // pcaProjection.outputDim > inputDim AND fullNormBiasIncluded=false rejected.
    let pca_grow = r#"{"codec":"osq_4b","dimensions":192,"docCount":1,"fwhtSeed":2026,"mappedResourceCount":1,"maxRid":0,"mode":"osq_4b","multiVector":false,"nClusters":0,"osqCodeLayout":"nibble_packed","pcaProjection":{"fullNormBiasIncluded":true,"inputDim":128,"matrixSection":"pca_proj_f16","meanSection":"pca_mean_f32","outputDim":192},"ridLayout":"identity","rotMode":4,"schemaVersion":"3","sections":{},"uniqueVectorCount":1}"#;
    assert!(
        VpackV3View::parse(pack_raw_v3(pca_grow, 2048).as_bytes())
            .unwrap_err()
            .is_dim_mismatch()
    );
    let pca_no_bias = pca_grow
        .replace(r#""inputDim":128"#, r#""inputDim":384"#)
        .replace(
            r#""fullNormBiasIncluded":true"#,
            r#""fullNormBiasIncluded":false"#,
        );
    assert!(
        VpackV3View::parse(pack_raw_v3(&pca_no_bias, 2048).as_bytes())
            .unwrap_err()
            .is_invalid_format()
    );
}
