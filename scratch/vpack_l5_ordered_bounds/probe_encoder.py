"""Run compiler, bit-parity and ABBA gates on the exact scratch MSL."""

import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared import l5_metal as lm
from fast_shared import spill_guard as sg
from pruning import generate, compact_capture, capture, streamed_capture, narrow_capture


def bench_variant(variant, bits):
    if variant.endswith("_narrow"):
        rec = narrow_capture(variant)
    elif variant in ("vpack_stream", "weight_stream"):
        rec = streamed_capture(variant, bits)
    elif variant in ("vpack", "compact"):
        rec = compact_capture(variant, bits)
    elif variant.startswith("baseline"):
        rec = capture(variant.split("_")[1], bits)
    else:
        rec = generate(variant, bits)
    name = rec["name"]
    spec = sg.KernelAuditSpec(
        key=name,
        module="l5_metal",
        package="fast-shared",
        label=name,
        source=rec["source"],
        header=rec["header"],
        t_metal="float",
        input_names=rec["input_names"],
        output_names=rec["output_names"],
        buf_overrides={
            "params": "const device uint*",
            "w_in": "const device half*",
            "x_in": "const device float*",
            "inv_rms": "const device float*",
            "out_w0": "device uint*",
            "out_w1": "device uint*",
            "out_w2": "device uint*",
            "out_stats": "device float*",
            "alphas": "const device float*",
            "out_fused": "device uint*",
            "stats": "device float*",
        },
    )
    audit = sg.audit_kernel_spec(spec).to_dict()
    print(name, audit, flush=True)
    row = dict(variant=variant, bits=bits, compiler=audit)
    if (
        variant.startswith("baseline")
        or audit["status"] != "ok"
        or audit["spill_bytes"]
        or audit["const_device_violation"]
    ):
        return row
    opts = {k: rec[k] for k in ("input_names", "output_names", "source", "header")}
    kern = mx.fast.metal_kernel(name=name, **opts)
    if variant.startswith("vpack"):
        return bench_vpack(row, kern)
    mode = "accurate" if variant == "exact_bounds" else "fast"
    key = (mode, bits, True, True, 4, False, False)
    lm._ENC_KERNELS.clear()
    ref = lm._get_l5_fused_enc_kernel(
        encoder_mode=mode, box_bits=bits, apply_fwht64=True, use_subgain=True
    )
    w = mx.array(
        np.random.default_rng(419).standard_normal((1024, 2048), dtype=np.float32),
        dtype=mx.float16,
    )
    # Six explicit alpha values make both selectors cover the identical grid.
    grid = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)

    def run(k):
        lm._ENC_KERNELS[key] = k
        out = lm.quantize_l5_layer_weights(
            w,
            box_bits=bits,
            encoder_mode=mode,
            use_subgain=True,
            dual_grid=False,
            input_transform="fwht64",
            alpha_grid=grid,
        )
        mx.eval(out)
        return out

    a, b = run(ref), run(kern)
    row["different_words"] = int(np.count_nonzero(np.array(a) != np.array(b)))
    if row["different_words"] and variant != "two_stage":
        return row
    samples = []
    for reverse in (False, True, False):
        times = {"original": [], "candidate": []}
        for arm in (
            ["candidate", "original", "original", "candidate"]
            if reverse
            else ["original", "candidate", "candidate", "original"]
        ):
            start = time.perf_counter()
            run(kern if arm == "candidate" else ref)
            times[arm].append(time.perf_counter() - start)
        samples.append(times)
    row["rounds_s"] = samples
    row["speedup"] = statistics.median(
        sum(r["original"]) / sum(r["candidate"]) for r in samples
    )
    print(name, row["speedup"], row.get("different_words"), flush=True)
    return row


def bench_vpack(row, kern):
    from fast_shared import vpack_compressed as vp

    w = np.random.default_rng(293).standard_normal((20000, 384), dtype=np.float32)
    original = vp._build_l5_r4_block_encoder_kernel
    original.cache_clear()

    def run(candidate):
        vp._build_l5_r4_block_encoder_kernel = (
            (lambda **kw: kern) if candidate else original
        )
        try:
            return vp.encode_l5_r4(
                w, encoder="B2_4x2", compand_mode="none", use_metal=True
            )
        finally:
            vp._build_l5_r4_block_encoder_kernel = original

    a, b = run(False), run(True)
    row["different_words"] = sum(int(np.count_nonzero(x != y)) for x, y in zip(a, b))
    if row["different_words"]:
        return row
    samples = []
    for reverse in (False, True, False):
        times = {"original": [], "candidate": []}
        for arm in (
            ["candidate", "original", "original", "candidate"]
            if reverse
            else ["original", "candidate", "candidate", "original"]
        ):
            start = time.perf_counter()
            run(arm == "candidate")
            times[arm].append(time.perf_counter() - start)
        samples.append(times)
    row["rounds_s"] = samples
    row["speedup"] = statistics.median(
        sum(x["original"]) / sum(x["candidate"]) for x in samples
    )
    return row


if __name__ == "__main__":
    rows = []
    for variant in (
        "vpack_narrow",
        "weight_narrow",
        "vpack_stream",
        "weight_stream",
        "baseline_fast",
        "baseline_accurate",
        "compact",
        "vpack",
        "bounds",
        "two_stage",
        "exact_bounds",
    ):
        for bits in (
            (4,)
            if variant.startswith("vpack") or variant.endswith("_narrow")
            else (4, 5)
        ):
            rows.append(bench_variant(variant, bits))
            Path("result.json").write_text(json.dumps(rows, indent=2))
