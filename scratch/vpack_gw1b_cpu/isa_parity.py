"""Check repeated and concurrent dimensions through all five native GW1B operations."""

import argparse
import importlib.util
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def load_kernels(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outputs(module, dim, backend):
    rng = np.random.default_rng(dim)
    bits = rng.integers(0, 256, (512, dim // 8), dtype=np.uint8)
    query = rng.integers(0, 256, (4, dim // 8), dtype=np.uint8)
    norms = rng.uniform(0.1, 1, len(bits)).astype(np.float16)
    common = (query, np.ones(4, np.float32), np.zeros(4, np.float32))
    args = (*common, bits, norms)
    offsets = np.arange(0, len(bits) + 1, 4, dtype=np.int32)
    opts = {"cpu_backend": backend, "max_threads": 1}
    batched = (query.reshape(2, 2, -1), *common[1:], bits, norms)
    return (
        module.gw1b_1bq_score_dense(*args, dim, **opts),
        *module.gw1b_1bq_topk_dense(*args, dim, **opts),
        module.gw1b_1bq_score_maxsim_fast(*args, offsets, dim, **opts),
        module.gw1b_1bq_score_maxsim_fast(*batched, offsets, dim, **opts),
        *module.gw1b_1bq_maxsim_search_topk_fast(*args, offsets, dim, **opts),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("backends", nargs="+")
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path("packages/fast-shared/src/fast_shared/cpu_kernels.py"),
    )
    parser.add_argument("--callers", type=int, default=4)
    parser.add_argument("--numpy-reference", action="store_true")
    args = parser.parse_args()
    current = load_kernels(args.candidate, "candidate_kernels")
    prior = load_kernels(args.baseline, "baseline_kernels")
    for backend in args.backends:
        for module in (current, prior):
            active, lib = module.get_cpu_retrieval_lib(backend)
            assert active == backend and (lib is None) == (backend == "numpy"), (
                backend,
                active,
            )
        dims = (128, 384, 512, 1024, 2048)
        refs = {d: outputs(prior, d, backend) for d in dims}
        if args.numpy_reference:
            for d in dims:
                for native, reference in zip(refs[d], outputs(prior, d, "numpy")):
                    if native.dtype.kind == "f":
                        np.testing.assert_allclose(
                            native, reference, rtol=2e-5, atol=2e-6
                        )
                    else:
                        np.testing.assert_array_equal(native, reference)

        def compare(offset):
            for i in range(len(dims) * 2):
                d = dims[(offset + i) % len(dims)]
                for actual, expected in zip(outputs(current, d, backend), refs[d]):
                    np.testing.assert_array_equal(actual, expected)

        with ThreadPoolExecutor(max_workers=args.callers) as executor:
            list(executor.map(compare, range(args.callers)))
        print(
            json.dumps(
                {
                    "backend": backend,
                    "architecture": platform.machine(),
                    "system": platform.system(),
                    "caller_threads": args.callers,
                    "dimensions": dims,
                    "operations": 5,
                    "dimension_changes": args.callers * len(dims) * 2,
                    "parity": "exact",
                    "numpy_reference": args.numpy_reference,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
