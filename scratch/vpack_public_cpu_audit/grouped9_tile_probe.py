"""Sweep grouped9 CPU decoded tile sizes on a reopened LegalBench index."""
import argparse
import importlib.util
from functools import partial
import ctypes
import json
from pathlib import Path
import tempfile
import tracemalloc
from unittest.mock import patch

import numpy as np

from fast_shared import _vpack_grouped9 as g9, vpack_compressed as vp
from metal_rotate_probe import paired


def historical_scorer(path):
    spec = importlib.util.spec_from_file_location("fast_shared._grouped9_tile_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Grouped9


def allocations(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def effective_threads():
    lib = g9.ck._compile_shared_kernel(
        "vpack_thread_probe",
        g9.ck._COMMON_RUNTIME_CPP + '\nextern "C" int probe() { return detect_worker_threads(0); }',
        "portable_cpp",
    )
    lib.probe.restype = ctypes.c_int
    return lib.probe()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--confirm-mib", type=int, choices=(2, 4, 8))
    args = parser.parse_args()
    candidate = g9.Grouped9.maxsim_scores, g9.Grouped9._decode_selected_rows
    historical = historical_scorer(args.baseline)
    original = historical.maxsim_scores, historical._decode_selected_rows
    assert g9._row_decoder() is not None
    budgets = [args.confirm_mib] if args.confirm_mib else [2, 4, 8]
    with np.load(args.archive) as data:
        tokens, qs, qo = (data[k] for k in ("lb2_sub_vecs", "lb2_qp_vecs", "lb2_qp_offsets"))
        offsets = {k: data["lb2_" + k + "_offsets"] for k in ("chunk4k", "contract")}
    same_len = np.flatnonzero(np.diff(qo) == 8)
    sample = same_len[-16:] if args.confirm_mib else same_len[:16]
    eight = qs[qo[sample, None] + np.arange(8)]
    limit = effective_threads()
    assert limit == 4, f"Expected four native workers, detected {limit}"
    results = {"native_thread_limit": limit}
    with tempfile.TemporaryDirectory() as tmp:
        for label, offs in offsets.items():
            path = Path(tmp) / (label + ".vpack")
            vp.write_vpack_v3(path, tokens, codec="pq4d_c16", doc_offsets=offs,
                              rerank_precision="grouped9", rerank_sidecar=True, use_metal=False)
            depth = 69 if label == "chunk4k" else 38
            rec = results[label] = {}
            with vp.open_vpack_v3(path) as index:
                def search(q, scorer):
                    with (patch.object(g9.Grouped9, "maxsim_scores", scorer[0]),
                          patch.object(g9.Grouped9, "_decode_selected_rows", scorer[1])):
                        return index.search_maxsim(q, k=10, rerank_top_r=depth, use_metal=False)
                for mib in budgets:
                    g9._NATIVE_MAXSIM_TILE_BYTES = mib << 20
                    alt = candidate
                    times = {}
                    for b in (1, 16):
                        q = eight[0] if b == 1 else eight
                        ia, sa = search(q, original)
                        ib, sb = search(q, alt)
                        np.testing.assert_array_equal(ia, ib)
                        np.testing.assert_allclose(sa, sb, rtol=2e-6, atol=2e-6)
                        before = partial(search, q, original)
                        after = partial(search, q, alt)
                        times[str(b)] = paired(before, after, 2)
                        times[str(b)]["peak_traced_bytes"] = [allocations(before), allocations(after)]
                    rec[str(mib)] = dict(timing=times)
                    print(label, mib, [round(v["median_speedup"], 3) for v in times.values()], flush=True)
                    if args.confirm_mib:
                        changed_ids = changed_bits = queries = 0
                        max_diff = 0.0
                        for n in np.unique(np.diff(qo)):
                            rr = np.flatnonzero(np.diff(qo) == n)
                            for first in range(0, len(rr), 16):
                                q = qs[qo[rr[first:first + 16], None] + np.arange(n)]
                                ia, sa = search(q, original)
                                ib, sb = search(q, alt)
                                changed_ids += int(np.count_nonzero(ia != ib))
                                changed_bits += int(np.count_nonzero(sa.view("u4") != sb.view("u4")))
                                max_diff = max(max_diff, float(np.max(np.abs(sa - sb))))
                                queries += len(q)
                        rec[str(mib)]["agreement"] = dict(queries=queries, changed_ids=changed_ids,
                                                         changed_score_bits=changed_bits, max_difference=max_diff)
    Path("result.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
