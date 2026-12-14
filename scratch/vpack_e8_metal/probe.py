"""Run with four threads and headroom. M5 is the acceptance machine."""

import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp
from fast_shared.spill_guard import KernelAuditSpec, audit_kernel_spec
from candidates import encode, score, encoder_source, scorer_source


def benches(base, candidate, repeats):
    for fn in (base, candidate):
        fn()
    rounds = []
    for rep in range(3):
        times = [[], []]
        for arm in (0, 1, 1, 0) if rep % 2 == 0 else (1, 0, 0, 1):
            start = time.perf_counter()
            for _ in range(repeats):
                (base, candidate)[arm]()
            times[arm].append((time.perf_counter() - start) / repeats)
        baseline, trial = map(statistics.mean, times)
        rounds.append(
            dict(
                baseline_ms=1000 * baseline,
                candidate_ms=1000 * trial,
                ratio=baseline / trial,
            )
        )
    return rounds


def audit(dim, kind, source=None, buffer_types=None):
    desc = (source or (encoder_source if kind == "encode" else scorer_source))(dim)
    types = (
        dict(
            src="const device float*",
            alphas="const device float*",
            codes="device uint*",
            sb="device half*",
        )
        if kind == "encode"
        else dict(
            codes="const device uint*",
            q="const device float*",
            qc="const device float*",
            sb="const device half*",
            out="device float*",
        )
    )
    spec = KernelAuditSpec(
        key=desc["name"],
        package="scratch",
        module="candidates",
        label=kind,
        header=desc["header"],
        source=desc["source"],
        input_names=tuple(desc["input_names"]),
        output_names=tuple(desc["output_names"]),
        t_metal="float",
        buf_overrides=buffer_types or types,
    )
    result = audit_kernel_spec(spec)
    return {
        k: getattr(result, k)
        for k in (
            "status",
            "spill_bytes",
            "compile_error",
            "const_device_violation",
            "const_device_error",
        )
    }


def load_real(path):
    with np.load(path) as f:
        return {name: np.array(f[name], np.float32) for name in f.files}


def run(real):
    mx.set_memory_limit(768 * 1024**2)
    rng = np.random.default_rng(392)
    out = {"audit": {}, "encode": {}, "score": []}
    for kind in ("encode", "score"):
        for dim in (128, 384, 512, 768, 1024):
            result = audit(dim, kind)
            out["audit"][f"{kind}:{dim}"] = result
            print(kind, dim, result, flush=True)
    can_run = lambda k, d: (
        lambda a: a["status"] == "ok"
        and a["spill_bytes"] == 0
        and not a["const_device_violation"]
    )(out["audit"][f"{k}:{d}"])
    for model, x in real.items():
        dim = x.shape[1]
        if not can_run("encode", dim):
            continue
        x = vp.fwht128x2(x - x.mean(0), *vp.make_fwht_signs(dim))
        a, s = encode(x)
        b, t = vp.encode_e8_2b(x, use_metal=False)
        base, basesb = vp.encode_e8_2b(x, use_metal=True)
        u, _ = vp.unpack_e8_2b_codes_np(a)
        ref, _ = vp.dequantize_e8_2b(b, t)
        cand, _ = vp.dequantize_e8_2b(a, s)
        rounds = benches(
            lambda: vp.encode_e8_2b(x, use_metal=True), lambda: encode(x), 2
        )
        row = dict(
            shape=x.shape,
            cpu_code_word_mismatches=int((a != b).sum()),
            gpu_code_word_mismatches=int((a != base).sum()),
            gpu_scale_bias_mismatches=int((s != basesb).sum()),
            cpu_scale_bias_mismatches=int((s != t).sum()),
            parity_failures=int((u.sum(-1) % 2).sum()),
            sqnr_delta_db=float(
                10 * np.log10(np.sum((x - ref) ** 2) / np.sum((x - cand) ** 2))
            ),
            rounds=rounds,
        )
        out["encode"][model] = row
        print(model, row, flush=True)
    for d in (128, 384, 512, 768, 1024):
        if not can_run("score", d):
            continue
        small = 256
        codes = rng.integers(0, 2**32, size=(small, d // 16), dtype=np.uint32)
        sb = np.column_stack(
            [rng.uniform(0.02, 0.05, small), rng.uniform(-0.8, -0.1, small)]
        ).astype(np.float16)
        qr = rng.normal(size=d).astype(np.float32) / np.float32(np.sqrt(d))
        qc = np.array([0.9], np.float32)
        cpu = vp.e8_2b_score_dense_cpu(qr, qc, codes, sb, use_fastscan=False)
        q, qconst = mx.array(qr), mx.array(qc)
        for n in (0, 1, 133, 262144):
            codes_n = np.resize(codes, (n, d // 16))
            sb_n = np.resize(sb, (n, 2))
            c, s = mx.array(codes_n), mx.array(sb_n)
            mx.eval(c, s)

            def base():
                mx.eval(vp.e8_2b_dense_score_metal(q, qconst, c, s))

            def trial():
                mx.eval(score(q, qconst, c, s))

            y = np.array(score(q, qconst, c, s))
            expected = np.resize(cpu, n)
            row = dict(
                dim=d, n=n, max_abs_err=float(np.abs(y - expected).max(initial=0))
            )
            if n == 262144 and d in (512, 1024):
                row["rounds"] = benches(base, trial, 7)
                row["streamed_gbps"] = (
                    (d / 4 + 4)
                    * n
                    / (
                        statistics.median(t["candidate_ms"] for t in row["rounds"])
                        * 1e6
                    )
                )
            out["score"].append(row)
            print("score", row, flush=True)
            del c, s
            mx.clear_cache()
        gc.collect()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(load_real(args.fixture)), indent=2) + "\n")
