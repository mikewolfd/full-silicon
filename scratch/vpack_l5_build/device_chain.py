"""Compare device-chained default L5 builds with the public builder on identical input."""

import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp
from fast_shared.l5_lattice import is_in_l5_int


def build_chained(vectors, encoder, buffers=6):
    """Stage-0 candidate for the default dual-grid, single-alpha, dense L5 build."""
    n, dim = vectors.shape
    if n < 512:
        # The production builder chooses CPU FWHT on these sizes.
        return build(vectors, encoder)
    spec = vp.l5_r4_compand_spec(vp.L5_R4_DEFAULT_COMPAND_MODE)
    assert spec.dual_grid
    normed = vp.l2_normalize_f32(vectors)
    zero = np.linalg.norm(normed, axis=-1) < np.float32(1e-6)
    normed[zero] = 0
    usable = normed[~zero] if zero.any() else normed
    mu = (
        usable.mean(axis=0, dtype=np.float64).astype(np.float32)
        if len(usable)
        else np.zeros(dim, np.float32)
    )
    rerank = normed.astype(np.float16)
    signs = vp._cached_fwht_signs(dim, vp.DEFAULT_FWHT_SEED)
    mean, r1, r2 = map(mx.array, (mu, *signs))
    lists = (4, 2) if encoder == "B2_4x2" else (1, 1)
    encode = vp._build_l5_r4_warped_block_encoder_kernel(*lists)
    finalize = vp._build_l5_r4_dual_pack_finalize_kernel(dim, spec.mode)
    words = vp.l5_r4_words_per_vec(dim)
    codes = np.empty((n, words), np.uint32)
    scales = np.empty((n, 2), np.float16)
    # Six full row buffers cover rotation intermediates, two warped encoder
    # outputs, norm reductions, and packed output at one alpha per grid.
    chunk = max(1, (128 << 20) // (buffers * dim * 4))
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        count = end - start
        x = vp.fwht128x2_mlx(
            mx.array(normed[start:end]) - mean, r1, r2, chunk_rows=chunk
        )
        inv = mx.rsqrt(mx.mean(x.reshape(-1, 64) ** 2, axis=-1) + 1e-24)
        outputs = []
        for cz1, alpha in (
            (spec.c_z1_mode0, spec.alpha_mode0_1a),
            (spec.c_z1_mode1, spec.alpha_mode1_1a),
        ):
            outputs.extend(
                vp._encode_l5_r4_warped_blocks_metal(
                    mx, encode, x, inv, c_z1=cz1, alphas=(alpha,), symmetric=True
                )
            )
        c, sb = finalize(
            inputs=[*outputs, mx.array([count], mx.uint32)],
            grid=(((count + 127) // 128) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(count, words), (count, 2)],
            output_dtypes=[mx.uint32, mx.float16],
        )
        mx.eval(c, sb)
        codes[start:end] = np.asarray(c)
        scales[start:end] = np.asarray(sb)
    codes[zero] = 0
    scales[zero] = [0, 1]
    return vp.CompressedVPackIndex(
        codec="l5_r4",
        dim=dim,
        fwht_seed=vp.DEFAULT_FWHT_SEED,
        mu_f32=mu,
        codes_u32=codes,
        scale_bias_f16=scales,
        rerank_fp16=rerank,
        l5_compand_mode=spec.mode,
    )


def build(x, encoder):
    return vp.CompressedVPackIndex.build(
        x, codec="l5_r4", use_metal=True, l5_encoder=encoder
    )


def benchmark(n, dim):
    x = np.random.default_rng(137).standard_normal((n, dim), dtype=np.float32)
    if n:
        x[0] = 0
    ref = build(x, "B2_4x2")
    candidate = build_chained(x, "B2_4x2")
    for attr in ("codes_u32", "scale_bias_f16", "rerank_fp16", "mu_f32"):
        np.testing.assert_array_equal(getattr(candidate, attr), getattr(ref, attr))
    # Enumerate all decoded lattice blocks without allocating a corpus-sized temporary.
    count = 0
    for part in np.array_split(candidate.codes_u32, max(1, n // 128)):
        pts = vp.unpack_l5_r4_codes_np(part, dim)[0].reshape(-1, 32)
        assert np.all(is_in_l5_int(pts, k_level=5))
        count += len(pts)
    del ref, candidate
    if n < 512:
        return dict(
            n=n,
            dim=dim,
            checked_blocks=count,
            bit_identical=True,
            route="existing small-index path",
        )

    times = []
    fast_times = []
    for alternate in (False, True, False):
        # Alternate both ways. Measure each changed mode against the stock
        # accurate public build, including normalization, FWHT and final copies.
        for enc, samples in (("B2_4x2", times), ("B2_1x1", fast_times)):
            round_times = {"stock": [], "candidate": []}
            order = (
                ("candidate", "stock", "stock", "candidate")
                if alternate
                else ("stock", "candidate", "candidate", "stock")
            )
            for arm in order:
                gc.collect()
                mx.synchronize()
                start = time.perf_counter()
                result = build(x, "B2_4x2") if arm == "stock" else build_chained(x, enc)
                mx.synchronize()
                round_times[arm].append(time.perf_counter() - start)
                del result
            samples.append(round_times)

    def summarize(samples):
        ratios = [sum(r["stock"]) / sum(r["candidate"]) for r in samples]
        return {
            "rounds_s": samples,
            "speedup": statistics.median(ratios),
            "range": [min(ratios), max(ratios)],
        }

    return dict(
        n=n,
        dim=dim,
        checked_blocks=count,
        bit_identical=True,
        peak_metal_bytes=mx.get_peak_memory(),
        accurate=summarize(times),
        fast=summarize(fast_times),
    )


if __name__ == "__main__":
    out = {
        "production_sha256": hashlib.sha256(Path(vp.__file__).read_bytes()).hexdigest(),
        "rows": [],
    }
    for n, dim in (
        (0, 384),
        (1, 384),
        (133, 384),
        (20000, 384),
        (50000, 512),
        (50000, 1024),
    ):
        mx.reset_peak_memory()
        row = benchmark(n, dim)
        out["rows"].append(row)
        print(
            n,
            dim,
            row.get("accurate", {}).get("speedup"),
            row.get("fast", {}).get("speedup"),
            flush=True,
        )
        Path("result.json").write_text(json.dumps(out, indent=2))
