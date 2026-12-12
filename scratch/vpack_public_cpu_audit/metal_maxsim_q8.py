"""Compare exact PQ4D short-query Metal scoring against the Q16 implementation."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared import spill_guard, vpack_compressed as vp
from metal_maxsim_prep import compare, fixture, load_reference
from metal_rotate_probe import paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vpack_reference", type=Path)
    parser.add_argument("pq4d_reference", type=Path)
    args = parser.parse_args()
    old = load_reference(args.vpack_reference)
    pq = load_reference(args.pq4d_reference)
    old._build_pq4d_c16_maxsim_kernel = pq._build_pq4d_c16_maxsim_kernel
    old._build_pq4d_c16_maxsim_lut_kernel = pq._build_pq4d_c16_maxsim_lut_kernel
    spills = {}
    specs = spill_guard.collect_repo_kernels(
        Path.cwd(), modules=["fast_shared.vpack_compressed"]
    )
    for spec in specs:
        if not spec.label.startswith(("pq4d_maxsim_lut8_", "pq4d_maxsim_q8_")):
            continue
        res = spill_guard.audit_kernel_spec(spec)
        assert res.status == "ok" and not res.const_device_violation, res
        spills[spec.label] = res.spill_bytes
    assert len(spills) == 48 and set(spills.values()) == {0}, spills
    print("All short query specializations are spill free", flush=True)
    rng = np.random.default_rng(1843)
    offsets = np.r_[0, np.cumsum([0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 65, 128])]
    n = offsets[-1]
    checked = 0
    for dim in range(128, 1025, 128):
        cb = mx.array(rng.normal(size=(16, 4)).astype("f4"))
        cb_half = mx.sum(cb * cb, axis=-1) * 0.5
        codes = mx.array(rng.integers(0, 2**32, (n, dim // 32), dtype="u4"))
        sb = rng.normal(size=(n, 2)).astype("f2")
        sb[::3, 1] = 1
        sb[16, 0] = np.nan
        for nt in (0, 1, 2, 5, 8, 9, 16, 17, 34):
            q = rng.normal(size=(2, nt, dim)).astype("f4")
            qc = rng.normal(size=(2, nt)).astype("f4")
            for scaled in (False, True):
                for agg in ("sum", "mean", "max"):
                    for single in (False, True):
                        inputs = [
                            mx.array(q[0] if single else q),
                            mx.array(qc[0] if single else qc),
                            cb,
                            cb_half,
                            codes,
                            mx.array(offsets.astype("i4")),
                            mx.array(sb) if scaled else None,
                        ]
                        x = np.asarray(
                            old.pq4d_c16_maxsim_score_metal(*inputs, agg=agg)
                        )
                        y = np.asarray(vp.pq4d_c16_maxsim_score_metal(*inputs, agg=agg))
                        np.testing.assert_array_equal(np.isnan(x), np.isnan(y))
                        finite = ~np.isnan(x)
                        np.testing.assert_array_equal(
                            x[finite].view("u4"), y[finite].view("u4")
                        )
                        checked += 1
    docs, offsets, queries, truth = fixture(64)
    idx = vp.CompressedVPackIndex.build(
        docs,
        codec="pq4d_c16",
        doc_offsets=offsets,
        include_rerank_fp16=True,
        use_metal=False,
    )

    def search(module, q):
        idx.__class__ = module.CompressedVPackIndex
        return idx.search_maxsim(q, k=10, rerank_top_r=64, use_metal=True)

    hits = 0
    for i in range(0, 64, 16):
        q = queries[i : i + 16]
        ids, _ = compare(lambda: search(old, q), lambda: search(vp, q))
        hits += int((ids[:, :, None] == truth[i : i + 16, None, :]).any(axis=2).sum())
    times = {}
    for nt in (1, 4, 8, 16):
        source = queries[:32].reshape(16, 16, -1)[:, :nt]
        for batch in (1, 16):
            q = source[0] if batch == 1 else source
            times[f"tokens{nt}_batch{batch}"] = paired(
                lambda: search(old, q), lambda: search(vp, q), 4
            )
    Path("result.json").write_text(
        json.dumps(
            dict(
                spills=spills,
                cases=checked,
                hits=hits,
                possible=truth.size,
                timing=times,
            )
        )
    )
    print(checked, hits, {k: v["median_speedup"] for k, v in times.items()}, flush=True)


if __name__ == "__main__":
    main()
