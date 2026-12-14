"""Measure complete MaxSim searches with a previous vpack module and one index."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared import spill_guard, vpack_compressed as vp

from metal_rotate_probe import paired


def load_reference(path):
    spec = importlib.util.spec_from_file_location("fast_shared._maxsim_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compare(before, after):
    lhs, rhs = before(), after()
    for x, y in zip(
        lhs if isinstance(lhs, tuple) else (lhs,),
        rhs if isinstance(rhs, tuple) else (rhs,),
        strict=True,
    ):
        np.testing.assert_array_equal(
            np.asarray(x).view("u4"), np.asarray(y).view("u4")
        )
    return rhs


def fixture(n_queries):
    data = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(data / "corpus.npy", mmap_mode="r")[:12288]
    queries = np.load(data / "queries.npy")[: n_queries * 8].reshape(n_queries, 8, 1024)
    # Group passage embeddings into ragged documents, including empty documents.
    lengths = np.tile([0, 4, 8, 12, 8], 384)
    offsets = np.r_[0, lengths.cumsum()].astype("i4")
    nonempty = lengths > 0
    norm_docs = vp.l2_normalize_f32(docs)
    truth = []
    for q in vp.l2_normalize_f32(queries):
        sims = q @ norm_docs.T
        scores = np.maximum.reduceat(sims, offsets[:-1][nonempty], axis=1).sum(axis=0)
        truth.append(np.flatnonzero(nonempty)[np.argsort(-scores, kind="stable")[:10]])
    truth = np.array(truth)
    return docs, offsets, queries, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference", type=Path, help="vpack_compressed.py from ac020bfe"
    )
    old = load_reference(parser.parse_args().reference)
    spills = {}
    for spec in spill_guard.collect_repo_kernels(
        Path.cwd(), modules=["fast_shared.vpack_compressed"]
    ):
        if not spec.label.startswith(("vpack_q_fwht_rotate_d", "vpack_q_fwht_signs_d")):
            continue
        audit = spill_guard.audit_kernel_spec(spec)
        assert audit.status == "ok" and not audit.const_device_violation, audit
        spills[spec.label] = audit.spill_bytes
    assert len(spills) == 32 and set(spills.values()) == {0}, spills
    rng = np.random.default_rng(1346)
    for dim in range(128, 2049, 128):
        q = rng.normal(size=(9, dim)).astype("f4")
        q[0] = 0
        q[2] = -0.0
        q[4] = np.eye(1, dim, dtype="f4") * 1e-7
        signs = [mx.array(rng.choice([-1, 1], dim).astype("f4")) for _ in range(2)]
        args = (mx.array(q)[::2], mx.zeros((dim,)), *signs)
        compare(
            lambda: old.q_center_fwht_pack_metal(*args)[1:],
            lambda: vp._q_center_fwht_signs_metal(*args),
        )
    docs, offsets, queries, truth = fixture(64)
    report = dict(
        spill_bytes=spills,
        vectors=len(docs),
        documents=len(offsets) - 1,
        queries=len(queries),
        tokens_per_query=8,
        reference_commit="ac020bfe",
        codecs={},
    )
    for codec in ("gw1b_fwht", "pq4d_c16"):
        idx = vp.CompressedVPackIndex.build(
            docs,
            codec=codec,
            doc_offsets=offsets,
            include_rerank_fp16=True,
            use_metal=False,
        )

        def call(module, method, q, **kwargs):
            idx.__class__ = module.CompressedVPackIndex
            return getattr(idx, method)(q, use_metal=True, query_bits=1, **kwargs)

        def checked(method, q, **kwargs):
            return compare(
                lambda: call(old, method, q, **kwargs),
                lambda: call(vp, method, q, **kwargs),
            )

        for q in (queries[0], queries[:16]):
            checked("score_maxsim", q)
            for agg in ("sum", "mean", "max"):
                checked("score_dc_maxsim", q, q_neg=q[..., :2, :], neg_agg=agg)
        hits = 0
        for i in range(0, len(queries), 16):
            ids, _ = checked(
                "search_maxsim", queries[i : i + 16], k=10, rerank_top_r=64
            )
            hits += int(
                (ids[:, :, None] == truth[i : i + 16, None, :]).any(axis=2).sum()
            )
        timings = {}
        for n in (1, 16):
            q = queries[0] if n == 1 else queries[:n]
            timings[f"search_{n}"] = paired(
                lambda: call(old, "search_maxsim", q, k=10, rerank_top_r=64),
                lambda: call(vp, "search_maxsim", q, k=10, rerank_top_r=64),
                3,
            )
        if codec == "gw1b_fwht":
            q = queries[:16].reshape(128, 1024)
            checked("score_dense", q)
            bufs = idx._get_mlx_buffers(mx)
            args = (mx.array(q), bufs["mu"], bufs["r1"], bufs["r2"])
            mx.eval(*args)
            timings["signs_128"] = paired(
                lambda: mx.eval(*old.q_center_fwht_pack_metal(*args)[1:]),
                lambda: mx.eval(*vp._q_center_fwht_signs_metal(*args)),
                12,
            )
        report["codecs"][codec] = dict(hits=hits, possible=truth.size, timing=timings)
        print(
            codec,
            hits,
            {k: v["median_speedup"] for k, v in timings.items()},
            flush=True,
        )
    Path("result.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
