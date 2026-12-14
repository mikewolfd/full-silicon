"""Verify and time reopened grouped9 MaxSim indexes on LegalBench-RAG tier 2."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from fast_shared import spill_guard, vpack_compressed as vp
from grouped9_decode_asm import audit
from metal_rotate_probe import paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    specs = spill_guard.collect_repo_kernels(
        Path.cwd(), modules=["fast_shared.vpack_compressed"]
    )
    spills = {}
    for spec in specs:
        if spec.label.startswith("vpack_grouped9_maxsim_qt"):
            res = spill_guard.audit_kernel_spec(spec)
            assert res.status == "ok" and not res.const_device_violation, res
            spills[spec.label] = res.spill_bytes
    assert len(spills) == 32 and set(spills.values()) == {0}, spills
    with np.load(args.archive) as data:
        docs = data["lb2_sub_vecs"]
        qraw = data["lb2_qp_vecs"]
        qo = data["lb2_qp_offsets"]
        offsets = {k: data[f"lb2_{k}_offsets"] for k in ("chunk4k", "contract")}
    qunit = vp.l2_normalize_f32(qraw)
    dunit = vp.l2_normalize_f32(docs)
    groups = {int(t): np.flatnonzero(np.diff(qo) == t) for t in np.unique(np.diff(qo))}
    out = dict(cpu_decoder=audit(), spills=spills, queries=len(qo) - 1, collections={})
    with tempfile.TemporaryDirectory() as temp:
        for label, offs in offsets.items():
            sizes = {}
            paths = {}
            for precision in ("fp16", "grouped9"):
                path = Path(temp) / f"{label}-{precision}.vpack"
                vp.write_vpack_v3(
                    path,
                    docs,
                    codec="pq4d_c16",
                    doc_offsets=offs,
                    rerank_precision=precision,
                    rerank_sidecar=True,
                    use_metal=False,
                )
                with vp.open_vpack_v3(path) as h:
                    side = path.with_name(h.header["rerankSidecar"])
                    sizes[precision] = dict(
                        index_bytes=path.stat().st_size,
                        sidecar_bytes=side.stat().st_size,
                        total_bytes=path.stat().st_size + side.stat().st_size,
                    )
                paths[precision] = path
            with (
                vp.open_vpack_v3(paths["fp16"]) as fp,
                vp.open_vpack_v3(paths["grouped9"]) as g,
            ):
                assert g.index.rerank_fp16 is None and g.index.is_multi_vector
                depths = (47, 69) if label == "chunk4k" else (30, 38)
                hits = {}
                timing = {}
                for metal in (True, False):
                    device = "metal" if metal else "cpu"
                    counts = dict(fp16=0, grouped9=0)
                    for nt, qids in groups.items():
                        rows = qo[qids, None] + np.arange(nt)[None, :]
                        for i in range(0, len(rows), 16):
                            selected = rows[i : i + 16]
                            q = qraw[selected]
                            dots = qunit[selected].reshape(-1, docs.shape[1]) @ dunit.T
                            truth = np.argsort(
                                -np.maximum.reduceat(dots, offs[:-1], axis=1)
                                .reshape(len(q), nt, -1)
                                .sum(axis=1),
                                kind="stable",
                                axis=1,
                            )[:, :10]
                            for name, index, depth in (
                                ("fp16", fp, depths[0]),
                                ("grouped9", g, depths[1]),
                            ):
                                ids, _ = index.search_maxsim(
                                    q, k=10, rerank_top_r=depth, use_metal=metal
                                )
                                counts[name] += int(
                                    (ids[:, :, None] == truth[:, None, :])
                                    .any(axis=2)
                                    .sum()
                                )
                    hits[device] = counts
                    eight = qraw[qo[groups[8][:16], None] + np.arange(8)[None, :]]
                    for batch in (1, 16):
                        q = eight[0] if batch == 1 else eight
                        timing[f"{device}_b{batch}"] = paired(
                            lambda: fp.search_maxsim(
                                q, k=10, rerank_top_r=depths[0], use_metal=metal
                            ),
                            lambda: g.search_maxsim(
                                q, k=10, rerank_top_r=depths[1], use_metal=metal
                            ),
                            4 if metal else 1,
                        )
                    print(
                        label,
                        device,
                        counts,
                        {k: v["median_speedup"] for k, v in timing.items()},
                        flush=True,
                    )
                out["collections"][label] = dict(
                    sizes=sizes,
                    depths=dict(fp16=depths[0], grouped9=depths[1]),
                    hits=hits,
                    possible=(len(qo) - 1) * 10,
                    timing=timing,
                )
    Path("result.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
