"""Metal stage-zero probe for signed nine-bit refinement with 16-coordinate scales."""

import argparse
import copy
from functools import cache
import json
import math
from pathlib import Path

import numpy as np
from fast_shared.vpack_compressed import CompressedVPackIndex, l2_normalize_f32
from ceiling import load
from grouped_ceiling import exhaustive
from public_benchmark import calibrate, grouped_hits, times


@cache
def kernel(dim):
    import mlx.core as mx

    source = f"""
        constexpr uint dim = {dim}u;
        const uint row = threadgroup_position_in_grid.y;
        const uint rank = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint depth = ids_shape[1];
        if (rank >= depth) return;
        const size_t slot = (size_t)row * depth + rank;
        const uint doc = ids[slot];
        if (doc >= uint(high_shape[0])) {{
            if (lane == 0) scores[slot] = -INFINITY;
            return;
        }}
        const size_t base = (size_t)doc * dim;
        float total = 0;
        for (uint group = lane; group < dim / 16; group += 32) {{
            const uint start = group * 16u;
            float subtotal = 0;
            for (uint j = 0; j < 2; ++j) {{
                const uint low_byte = low[(base + start) / 8 + j];
                #pragma unroll
                for (uint k = 0; k < 8; ++k) {{
                    const uint coord = start + 8u * j + k;
                    const int v = 2 * int(high[base + coord]) + int((low_byte >> k) & 1u);
                    subtotal = fma(float(q[(size_t)row * dim + coord]), float(v), subtotal);
                }}
            }}
            total = fma(subtotal, float(scales[base / 16u + group]), total);
        }}
        const float dot = simd_sum(total);
        if (lane == 0) scores[slot] = dot;
    """
    return mx.fast.metal_kernel(
        name=f"grouped9_gather_d{dim}",
        input_names=["q", "ids", "high", "low", "scales"],
        output_names=["scores"],
        source=source,
    )


class Grouped9:
    def __init__(self, docs):
        rows, dim = docs.shape
        self.high = np.empty((rows, dim), np.int8)
        self.low = np.empty((rows, dim // 8), np.uint8)
        self.scales = np.empty((rows, dim // 16), np.float16)
        for i in range(0, rows, 1024):
            window = slice(i, i + 1024)
            group = docs[window].reshape(-1, dim // 16, 16)
            scale = (np.max(np.abs(group), axis=-1) / 255).astype(np.float16)
            self.scales[window] = np.where(scale > 0, scale, np.float16(1))
            vals = np.rint(group / self.scales[window, :, None].astype(np.float32))
            vals = vals.clip(-255, 255).astype(np.int16).reshape(-1, dim)
            self.high[window] = vals >> 1
            self.low[window] = np.packbits(vals & 1, axis=1, bitorder="little")
        self.device = None

    def metal_scores(self, mx, q, ids):
        if self.device is None:
            self.device = tuple(mx.array(a) for a in (self.high, self.low, self.scales))
        n, depth = ids.shape
        (result,) = kernel(q.shape[1])(
            inputs=[q.astype(mx.float16), ids.astype(mx.uint32), *self.device],
            output_shapes=[(n, depth)],
            output_dtypes=[mx.float32],  # guard: allow-fp32
            grid=(((depth + 3) // 4 * 128), n, 1),
            threadgroup=(128, 1, 1),
        )
        return result

    def verify(self, queries):
        import mlx.core as mx

        dim = self.high.shape[1]
        ids = np.random.default_rng(607).integers(
            len(self.high), size=(4, 67), dtype=np.uint32
        )
        q = l2_normalize_f32(queries[:4]).astype(np.float16)
        result = self.metal_scores(mx, mx.array(q), mx.array(ids))
        bits = np.unpackbits(self.low[ids], axis=-1, bitorder="little")
        ints = self.high[ids].astype(np.int16) * 2 + bits
        decoded = ints.reshape(*ids.shape, dim // 16, 16) * self.scales[
            ids, :, None
        ].astype(np.float32)
        expected = np.einsum(
            "qrd,qd->qr", decoded.reshape(*ids.shape, dim), q.astype(np.float32)
        )
        actual = np.asarray(result)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
        return float(np.max(np.abs(actual - expected)))


def run(model):
    raw, queries, hashes = load(model)
    docs = l2_normalize_f32(raw)
    truth = (
        exhaustive(docs, l2_normalize_f32(queries))
        if model != "msmarco"
        else np.load(
            Path.home()
            / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1/gt_ids.npy"
        )
    )
    base = CompressedVPackIndex.build(raw, codec="pq4d_c16", use_metal=True)
    store = Grouped9(docs)
    delta = store.verify(queries)
    del docs
    candidate = copy.copy(base)
    candidate.rerank_fp16 = None
    candidate.rerank_packed10 = (
        store  # In-memory probe uses the existing shortlist scoring interface.
    )
    indexes = dict(fp16=base, grouped9=candidate)
    goal = math.ceil(0.9951 * truth.size)
    matched = {
        name: calibrate(index, queries, truth, goal, True)
        for name, index in indexes.items()
    }
    for name, schedule in matched.items():
        if "low" in schedule:
            low = grouped_hits(indexes[name], queries, truth, schedule["low"], True)
            high = grouped_hits(indexes[name], queries, truth, schedule["high"], True)
            count = schedule["high_batches"]
            assert int(high[:count].sum() + low[count:].sum()) == schedule["hits"]
    timing = (
        times(indexes, matched, queries, True)
        if all(s.get("hits") == goal for s in matched.values())
        else None
    )
    return dict(
        model=model,
        hashes=hashes,
        rows=len(raw),
        dim=raw.shape[1],
        goal=goal,
        slots=truth.size,
        fp16_bytes=base.rerank_fp16.nbytes,
        grouped9_bytes=sum(a.nbytes for a in (store.high, store.low, store.scales)),
        score_reference_max_error=delta,
        matched=matched,
        timing=timing,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=("bge", "eg2", "pplx", "msmarco"))
    args = parser.parse_args()
    results = []
    for name in args.models:
        results.append(run(name))
        print(name, results[-1]["matched"], flush=True)
    Path("result.json").write_text(json.dumps(results, indent=2))
