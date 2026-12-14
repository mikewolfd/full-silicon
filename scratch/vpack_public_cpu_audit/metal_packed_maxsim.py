"""Stage-0 packed refinement study using the production PQ4D shortlist and MaxSim MMA."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from fast_shared import spill_guard as sg, vpack_compressed as vp
from fast_shared._vpack_grouped9 import PACKED_TYPES
from metal_pq4d_legal import gold_rows
from metal_rotate_probe import paired


def packed_kernel(dim, tile, mode):
    # Keep the production matrix multiply, reduction, masking and layout identical.
    # Replace only the aligned eight-coordinate document load for this experiment.
    builder = vp._build_fp16_maxsim_rerank_kernel
    (rec,) = sg._capture_kernels(lambda: builder.__wrapped__(dim, tile))
    src = rec["source"]
    declaration = (
        "auto d_src = doc_toks_f16 + (size_t)(j + (int)(d_ok ? r : 0u)) * D + k + col;"
    )
    statement = "for (uint u = 0u; u < 8u; ++u) d_sh[dst + u] = d_src[u];"
    if declaration not in src:
        declaration = "auto d_src = doc_toks_f16 + (size_t)(j + (int)r) * D + k + col;"
    assert src.count(declaration) == src.count(statement) == 1
    divisor, bits, scale_index = {
        "packed10": (4, 2, "row"),
        "grouped9": (8, 1, "base / 16u"),
        "grouped12": (2, 4, "base / 32u"),
    }[mode]
    src = src.replace(
        declaration,
        f"""const size_t row = size_t(j + int(d_ok ? r : 0u));
                const size_t base = row * D + k + col;""",
    )
    src = src.replace(
        statement,
        f"""for (uint u = 0u; u < 8u; ++u) {{
                    uint lower = (low[(base + u) / {divisor}u] >> ((u % {divisor}u) * {bits}u)) & {2**bits-1}u;
                    int value = int(high[base + u]) * {2**bits} + int(lower);
                    d_sh[dst + u] = half(float(value) * float(scales[{scale_index}]));
                }}""",
    )
    names = [
        "Q_f16",
        "high",
        "low",
        "scales",
        "doc_offsets",
        "cand_docs",
        "q_toks_param",
    ]
    name = f"vpack_probe_maxsim_{mode}_qt{tile}_d{dim}"
    spec = sg.KernelAuditSpec(
        key=name,
        package="fast-shared",
        module="probe",
        label=name,
        source=src,
        header=rec["header"],
        input_names=tuple(names),
        output_names=("cand_scores",),
        t_metal="half",
        buf_overrides={
            "high": "const device char*",
            "low": "const device uchar*",
            "scales": "const device half*",
            "doc_offsets": "const device int*",
            "cand_docs": "const device uint*",
            "q_toks_param": "const device uint*",
            "cand_scores": "device float*",
        },
    )
    result = sg.audit_kernel_spec(spec)
    assert (
        result.status == "ok"
        and result.spill_bytes == 0
        and not result.const_device_violation
    ), result
    return (
        mx.fast.metal_kernel(
            name=name,
            input_names=names,
            output_names=["cand_scores"],
            source=src,
            header=rec["header"],
        ),
        result.spill_bytes,
    )


def adapter(kernels, buffers):
    def build(dim, q_tile):
        kern = kernels[dim, q_tile]

        def launch(*, inputs, **kwargs):
            query, _fp16_control, offsets, candidates, params = inputs
            return kern(inputs=[query, *buffers, offsets, candidates, params], **kwargs)

        return launch

    return build


def quantize_grouped12(rows):
    groups = rows.reshape(len(rows), -1, 32)
    scales = (np.max(np.abs(groups), axis=-1) / 2047).astype("f2")
    scales[scales == 0] = 1
    integers = (
        np.rint(groups / scales[:, :, None].astype("f4")).clip(-2047, 2047).astype("i2")
    )
    flat = integers.reshape(rows.shape)
    high = (flat >> 4).astype("i1")
    low = ((flat[:, ::2] & 15) | ((flat[:, 1::2] & 15) << 4)).astype("u1")
    restored = (integers.astype("f4") * scales[:, :, None]).reshape(rows.shape)
    return (high, low, scales), restored


def scifact_labels():
    from fast_shared.outcome_eval import load_nanobeir_subset

    data = load_nanobeir_subset("NanoSciFact", local_files_only=True)
    doc_rows = {key: i for i, key in enumerate(sorted(data["corpus"]))}
    return {
        "scifact": [
            [
                doc_rows[doc]
                for doc, score in data["qrels"].get(key, {}).items()
                if score > 0
            ]
            for key in sorted(data["queries"])
        ]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument(
        "--scifact",
        action="store_true",
        help="Evaluate the fixed LegalBench passage depths on NanoSciFact",
    )
    args = parser.parse_args()
    if args.labels:
        labels = json.loads(args.labels.read_text())
    elif args.scifact:
        labels = scifact_labels()
    else:
        labels = gold_rows()
    with np.load(args.archive) as z:
        prefix = "sf" if args.scifact else "lb2"
        docs = z[f"{prefix}_sub_vecs"]
        raw_q = z[f"{prefix}_qp_vecs"]
        qo = z[f"{prefix}_qp_offsets"]
        doc_offsets = (
            {"scifact": z["sf_doc_offsets"]}
            if args.scifact
            else {k: z[f"lb2_{k}_offsets"] for k in ("chunk4k", "contract")}
        )
    docs_unit = vp.l2_normalize_f32(docs)
    q_unit = vp.l2_normalize_f32(raw_q)
    report = dict(
        vectors=len(docs),
        dim=docs.shape[1],
        queries=len(qo) - 1,
        spill_bytes={},
        payload_bytes={},
        collections={},
    )
    modes = ("fp16", "packed10", "grouped9", "grouped12")
    builders = {"fp16": vp._build_fp16_maxsim_rerank_kernel}
    report["payload_bytes"]["fp16"] = docs.size * 2
    reconstructed = {}
    for mode in modes[1:]:
        if mode == "grouped12":
            planes, restored = quantize_grouped12(docs_unit)
        else:
            storage = PACKED_TYPES[mode].encode(docs_unit)
            planes = (storage.high, storage.low, storage.scales)
            restored = storage.reconstruct(np.arange(len(docs)))
        device = tuple(mx.array(a) for a in planes)
        mx.eval(*device)
        kernels = {}
        for tile in (16, 32):
            kern, spill = packed_kernel(docs.shape[1], tile, mode)
            kernels[docs.shape[1], tile] = kern
            report["spill_bytes"][f"{mode}_{tile}"] = spill
        builders[mode] = adapter(kernels, device)
        reconstructed[mode] = mx.array(restored.astype("f2"))
        report["payload_bytes"][mode] = sum(a.nbytes for a in planes)

    groups = {int(t): np.flatnonzero(np.diff(qo) == t) for t in np.unique(np.diff(qo))}
    for label, offsets in doc_offsets.items():
        index = vp.CompressedVPackIndex.build(
            docs,
            codec="pq4d_c16",
            doc_offsets=offsets,
            include_rerank_fp16=True,
            use_metal=False,
        )
        assert (
            index.num_vectors > 8192
        )  # The public search uses compressed selection and the MMA reranker.
        depth = 32 if label == "contract" else 64
        wide = min(len(offsets) - 1, 2 * depth)

        def search(mode, q, r=depth):
            with patch.object(vp, "_build_fp16_maxsim_rerank_kernel", builders[mode]):
                return index.search_maxsim(q, k=10, rerank_top_r=r, use_metal=True)

        # Check both tile widths against the FP16 kernel fed fully reconstructed rows.
        mx_offsets = mx.array(offsets)
        for mode in modes[1:]:
            for nt in (3, 8, 17, 37):
                q = mx.array(q_unit[: 2 * nt].reshape(2, nt, -1).astype("f2"))
                stage = mx.array(
                    np.broadcast_to(
                        np.arange(len(offsets) - 1, dtype="f4"), (2, len(offsets) - 1)
                    ).copy()
                )
                expected = vp.rerank_maxsim_fp16_metal(
                    stage, q, reconstructed[mode], mx_offsets, top_r=depth, top_k=depth
                )
                with patch.object(
                    vp, "_build_fp16_maxsim_rerank_kernel", builders[mode]
                ):
                    got = vp.rerank_maxsim_fp16_metal(
                        stage,
                        q,
                        reconstructed[mode],
                        mx_offsets,
                        top_r=depth,
                        top_k=depth,
                    )
                for a, b in zip(expected, got, strict=True):
                    np.testing.assert_array_equal(
                        np.asarray(a).view("u4"), np.asarray(b).view("u4")
                    )
        if args.scifact:
            depths = {"fp16": 47, "grouped9": 69, "grouped12": 66}
            quality = {}
            for mode, r in depths.items():
                hits = at1 = at10 = 0
                for nt, ids in groups.items():
                    rows = qo[ids, None] + np.arange(nt)[None, :]
                    found, _ = search(mode, raw_q[rows], r)
                    dots = q_unit[rows].reshape(-1, docs.shape[1]) @ docs_unit.T
                    scores = (
                        np.maximum.reduceat(dots, offsets[:-1], axis=1)
                        .reshape(len(ids), nt, -1)
                        .sum(axis=1)
                    )
                    truth = np.argsort(-scores, axis=1, kind="stable")[:, :10]
                    hits += int(
                        (found[:, :, None] == truth[:, None, :]).any(axis=2).sum()
                    )
                    for ranking, idx in zip(found, ids, strict=True):
                        gold = labels[label][idx]
                        at1 += int(ranking[0] in gold)
                        at10 += int(any(doc in gold for doc in ranking))
                quality[mode] = dict(
                    depth=r, hits=hits, relevant_at1=at1, relevant_at10=at10
                )
            report["collections"][label] = dict(
                documents=len(offsets) - 1,
                neighbors=(len(qo) - 1) * 10,
                quality=quality,
            )
            print(label, quality, flush=True)
            continue
        totals = {
            f"{mode}_r{r}": dict(hits=0, answer_at1=0, answer_at10=0)
            for mode in modes
            for r in (depth, wide)
        }
        reference_batches = []
        for nt, ids in groups.items():
            rows = qo[ids, None] + np.arange(nt)[None, :]
            for i in range(0, len(rows), 16):
                selected = rows[i : i + 16]
                q = raw_q[selected]
                dots = q_unit[selected].reshape(-1, docs.shape[1]) @ docs_unit.T
                scores = (
                    np.maximum.reduceat(dots, offsets[:-1], axis=1)
                    .reshape(len(q), nt, -1)
                    .sum(axis=1)
                )
                truth = np.argsort(-scores, axis=1, kind="stable")[:, :10]
                reference_batches.append((q, truth))
                for mode in modes:
                    for r in (depth, wide):
                        found, _ = search(mode, q, r)
                        row = totals[f"{mode}_r{r}"]
                        row["hits"] += int(
                            (found[:, :, None] == truth[:, None, :]).any(axis=2).sum()
                        )
                        for ranking, idx in zip(found, ids[i : i + 16], strict=True):
                            gold = labels[label][idx]
                            row["answer_at1"] += int(ranking[0] in gold)
                            row["answer_at10"] += int(any(v in gold for v in ranking))
        timings = {}
        eight = raw_q[qo[groups[8][:16], None] + np.arange(8)[None, :]]
        for mode in modes[1:]:
            for n in (1, 16):
                q = eight[0] if n == 1 else eight
                timings[f"{mode}_b{n}"] = paired(
                    lambda: search("fp16", q), lambda: search(mode, q), 6
                )
        target = totals[f"fp16_r{depth}"]["hits"]
        matched = {}
        for mode in modes:
            observed = {r: totals[f"{mode}_r{r}"]["hits"] for r in (depth, wide)}

            def hits_at(r):
                if r not in observed:
                    observed[r] = sum(
                        int(
                            (search(mode, q, r)[0][:, :, None] == truth[:, None, :])
                            .any(axis=2)
                            .sum()
                        )
                        for q, truth in reference_batches
                    )
                return observed[r]

            # Binary search for a tested fixed depth at equal aggregate recall.
            lo, hi = 10, wide
            chosen = next((r for r in (depth, wide) if observed[r] == target), None)
            while chosen is None and lo <= hi and observed[wide] >= target:
                r = (lo + hi) // 2
                n_hits = hits_at(r)
                if n_hits < target:
                    lo = r + 1
                elif n_hits > target:
                    hi = r - 1
                else:
                    chosen = r
            if chosen is not None:
                # Find the lower end of the observed quality plateau and replay its actual hit count.
                lo, hi = 10, chosen - 1
                while lo <= hi:
                    r = (lo + hi) // 2
                    if hits_at(r) == target:
                        chosen, hi = r, r - 1
                    elif hits_at(r) < target:
                        lo = r + 1
                    else:
                        hi = r - 1
                for n in () if mode == "fp16" else (1, 16):
                    q = eight[0] if n == 1 else eight
                    timings[f"{mode}_matched_b{n}"] = paired(
                        lambda: search("fp16", q, matched["fp16"]["depth"]),
                        lambda: search(mode, q, chosen),
                        8,
                    )
            matched[mode] = dict(depth=chosen, target=target, observed=observed)
        report["collections"][label] = dict(
            documents=len(offsets) - 1,
            depth=depth,
            wide=wide,
            neighbors=(len(qo) - 1) * 10,
            quality=totals,
            matched=matched,
            timing=timings,
        )
        print(
            label,
            totals,
            {k: v["median_speedup"] for k, v in timings.items()},
            flush=True,
        )
    Path("result.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
