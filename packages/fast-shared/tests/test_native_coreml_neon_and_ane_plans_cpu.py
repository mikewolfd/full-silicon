"""Pure-CPU unit & native ABI tests for shared CoreML/NEON headers and unified `fast_shared.ane_plans` (`fs-x9ar`)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import shutil
import subprocess
import threading
import warnings

import numpy as np
import pytest

from fast_shared.ane_plans import (
    ThreadLocalStatsStore,
    emit_ane_fallback_warning,
    inspect_ane_plans,
    inspect_mil_attention_ops,
    inspect_mil_text,
    parse_mil_functions,
)
from fast_shared.paths import artifact_completeness_score


def _packages_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _shared_include_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "src" / "fast_shared" / "include"


@pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64", reason="Apple Silicon ARM64 NEON test")
def test_shared_neon_transpose_and_f16_cvt_bit_exact_0ulp_cpu(tmp_path: Path) -> None:
    """Compile and run a C++17 ARM64 NEON harness verifying 0-ULP bit-exact transpose & FP16->FP32 conversion."""
    cxx = shutil.which("clang++")
    if cxx is None:
        pytest.skip("clang++ unavailable")

    cpp_src = tmp_path / "test_neon_shared.cpp"
    bin_path = tmp_path / "test_neon_shared"
    cpp_src.write_text(
        r"""
#include "fast_shared_apple.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int check_transpose(int rows, int cols, size_t src_pad, size_t dst_pad) {
    const size_t src_stride = static_cast<size_t>(cols) + src_pad;
    const size_t dst_stride = static_cast<size_t>(rows) + dst_pad;
    std::vector<uint16_t> src(static_cast<size_t>(rows) * src_stride, 0xDEADu);
    std::vector<uint16_t> dst(static_cast<size_t>(cols) * dst_stride, 0xBEEFu);
    std::vector<uint16_t> ref(static_cast<size_t>(cols) * dst_stride, 0xBEEFu);

    uint32_t state = static_cast<uint32_t>(rows * 131 + cols * 17 + 42);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            state = state * 1664525u + 1013904223u;
            uint16_t v = static_cast<uint16_t>(state >> 16);
            src[static_cast<size_t>(r) * src_stride + static_cast<size_t>(c)] = v;
            ref[static_cast<size_t>(c) * dst_stride + static_cast<size_t>(r)] = v;
        }
    }

    fast_shared::transpose_u16_2d(src.data(), src_stride, dst.data(), dst_stride, rows, cols);
    for (size_t i = 0; i < ref.size(); ++i) {
        if (dst[i] != ref[i]) {
            std::fprintf(stderr, "transpose mismatch (%dx%d) at %zu: got 0x%04x want 0x%04x\n",
                         rows, cols, i, dst[i], ref[i]);
            return 1;
        }
    }
    return 0;
}

static int check_cvt_all_65536() {
    constexpr int N = 65536 + 7;  // exercises 8-wide, 4-wide, and scalar tail paths
    std::vector<uint16_t> in(N);
    std::vector<float> out(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        in[i] = static_cast<uint16_t>(i & 0xFFFF);
    }
    fast_shared::cvt_f16_to_f32(in.data(), out.data(), N);
    for (int i = 0; i < N; ++i) {
        _Float16 h;
        std::memcpy(&h, &in[i], sizeof(h));
        float ref = static_cast<float>(h);
        uint32_t ob = 0, rb = 0;
        std::memcpy(&ob, &out[i], sizeof(ob));
        std::memcpy(&rb, &ref, sizeof(rb));
        if (std::isnan(ref)) {
            if (!std::isnan(out[i])) {
                std::fprintf(stderr, "cvt NaN mismatch at 0x%04x\n", in[i]);
                return 2;
            }
        } else if (ob != rb) {
            std::fprintf(stderr, "cvt bit mismatch at 0x%04x: got 0x%08x want 0x%08x\n", in[i], ob, rb);
            return 3;
        }
    }
    return 0;
}

int main() {
    const int shapes[][4] = {
        {8, 8, 0, 0},
        {64, 384, 0, 0},
        {512, 384, 0, 0},
        {512, 512, 0, 0},
        {128, 1024, 0, 0},
        {13, 29, 0, 0},
        {19, 512, 3, 5},
        {1, 1, 0, 0},
        {7, 9, 4, 2},
    };
    for (const auto& s : shapes) {
        int rc = check_transpose(s[0], s[1], static_cast<size_t>(s[2]), static_cast<size_t>(s[3]));
        if (rc != 0) return rc;
    }
    return check_cvt_all_65536();
}
""",
        encoding="utf-8",
    )

    subprocess.check_call(
        [
            cxx,
            "-std=c++17",
            "-O3",
            "-arch",
            "arm64",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{_shared_include_dir()}",
            str(cpp_src),
            "-framework",
            "Accelerate",
            "-o",
            str(bin_path),
        ]
    )
    subprocess.check_call([str(bin_path)])


@pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64", reason="Apple Silicon ObjC++ build test")
def test_bge_runner_zero_384kib_stack_and_c_abi_preserved_cpu(tmp_path: Path) -> None:
    """Verify bge_ane_runner.mm kills 384 KiB stack array (<= 6 KiB stack frame enforced by clang) & preserves C ABI."""
    pkg_root = _packages_root() / "fast-bge-small"
    mm_path = pkg_root / "native" / "bge_ane_runner.mm"
    mm_src = mm_path.read_text(encoding="utf-8")

    # 1. Source invariants: 384 KiB tmp[512 * 384] eliminated; shared headers & BGE 0/1/2 ABI preserved
    assert "tmp[512 * 384]" not in mm_src
    assert "fast_shared_coreml.hpp" in mm_src
    assert "fast_shared::transpose_u16_8x8_store" in mm_src
    assert "fast_shared::cvt_f16_to_f32" in mm_src
    assert "fast_shared::inspect_compute_plan" in mm_src
    assert "if (compute_mode == 0) return fast_shared::resolve_compute_units(fast_shared::ComputeMode::kCpuOnly);" in mm_src
    assert (
        "if (compute_mode == 1) return fast_shared::resolve_compute_units(fast_shared::ComputeMode::kCpuAndNeuralEngine);"
        in mm_src
    )

    # 2. Compiler-enforced stack frame ceiling: <= 6144 B with -Werror
    cxx = shutil.which("clang++")
    if cxx is None:
        pytest.skip("clang++ unavailable")
    out_dylib = tmp_path / "libbge_ane_runner_framecheck.dylib"
    subprocess.check_call(
        [
            cxx,
            "-std=c++17",
            "-O3",
            "-arch",
            "arm64",
            "-mmacosx-version-min=15.0",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            "-Wframe-larger-than=6144",
            "-Werror",
            "-DACCELERATE_NEW_LAPACK",
            f"-I{pkg_root / 'native'}",
            f"-I{_shared_include_dir()}",
            "-ObjC++",
            "-fobjc-arc",
            "-shared",
            "-fPIC",
            str(mm_path),
            "-framework",
            "CoreML",
            "-framework",
            "Foundation",
            "-framework",
            "Accelerate",
            "-framework",
            "CoreFoundation",
            "-o",
            str(out_dylib),
        ]
    )

    # 3. C ABI exported symbols & error return codes
    lib = ctypes.CDLL(str(out_dylib))
    for sym in (
        "bge_ane_init_tables",
        "bge_ane_init_tables_borrowed",
        "bge_ane_clear_borrowed_tables",
        "bge_ane_inspect_plan",
        "bge_ane_get_plan_counts",
        "bge_ane_get_plan_counts_fn",
        "bge_ane_last_error",
        "bge_ane_load_bucket",
        "bge_ane_load_bucket_fn",
        "bge_ane_query",
        "bge_ane_encode_bucket",
        "bge_ane_free_bucket",
        "bge_ane_free_all",
    ):
        assert hasattr(lib, sym), f"Missing BGE C ABI symbol: {sym}"

    lib.bge_ane_get_plan_counts.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.bge_ane_get_plan_counts.restype = ctypes.c_int
    lib.bge_ane_last_error.argtypes = []
    lib.bge_ane_last_error.restype = ctypes.c_char_p

    a, g, c = ctypes.c_int(-1), ctypes.c_int(-1), ctypes.c_int(-1)
    assert lib.bge_ane_get_plan_counts(None, 1, ctypes.byref(a), ctypes.byref(g), ctypes.byref(c)) == -1
    assert lib.bge_ane_get_plan_counts(b"/nonexistent/missing.mlmodelc", 1, ctypes.byref(a), ctypes.byref(g), ctypes.byref(c)) == -2
    assert (a.value, g.value, c.value) == (0, 0, 0)
    assert lib.bge_ane_last_error()

    lib.bge_ane_load_bucket.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.bge_ane_load_bucket.restype = ctypes.c_int
    assert lib.bge_ane_load_bucket(b"/nonexistent/m.mlmodelc", 1, 7, 1, 1) == -3  # S not multiple of 8


@pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64", reason="Apple Silicon native dylib test")
def test_emb2_and_pplx_native_transpose_0ulp_parity_cpu() -> None:
    """Verify compiled libemb2_coreml_runner & libpplx_fast_io produce 0-ULP bit-exact NEON transposes."""
    pkgs = _packages_root()

    emb2_dylib = pkgs / "fast-embeddinggemma-2" / "build" / "libemb2_coreml_runner.dylib"
    if emb2_dylib.is_file():
        lib_emb2 = ctypes.CDLL(str(emb2_dylib))
        lib_emb2.emb2_transpose_512xS_to_Sx512.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib_emb2.emb2_transpose_512xS_to_Sx512.restype = None
        rng = np.random.default_rng(7)
        for S in (128, 19, 512):
            src = rng.integers(0, 65536, size=(512, S), dtype=np.uint16)
            dst = np.empty((S, 512), dtype=np.uint16)
            lib_emb2.emb2_transpose_512xS_to_Sx512(S, src.ctypes.data, dst.ctypes.data)
            np.testing.assert_array_equal(dst, src.T)

    pplx_io = pkgs / "fast-pplx" / "build" / "libpplx_fast_io.dylib"
    if pplx_io.is_file():
        lib_io = ctypes.CDLL(str(pplx_io))
        lib_io.pplx_pack_bucket_f16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib_io.pplx_pack_bucket_f16.restype = None
        rng = np.random.default_rng(11)
        vocab, hidden, seq_len, chunk_sz, rope_half, max_pos = 64, 128, 32, 32, 16, 64
        embed = rng.integers(0, 65536, size=(vocab, hidden), dtype=np.uint16)
        toks = rng.integers(0, vocab, size=(seq_len,), dtype=np.int32)
        docs = np.array([0] * 24 + [-1] * 8, dtype=np.int32)
        pos = np.arange(seq_len, dtype=np.int32)
        rcos = np.zeros((max_pos, rope_half), dtype=np.uint16)
        rsin = np.zeros((max_pos, rope_half), dtype=np.uint16)
        out_h = np.empty((hidden, seq_len), dtype=np.uint16)
        out_bias = np.empty((seq_len, seq_len), dtype=np.uint16)
        out_c = np.empty((seq_len, rope_half), dtype=np.uint16)
        out_s = np.empty((seq_len, rope_half), dtype=np.uint16)
        out_tv = np.empty((seq_len,), dtype=np.uint16)
        out_gc = np.empty((seq_len // chunk_sz,), dtype=np.uint16)
        lib_io.pplx_pack_bucket_f16(
            embed.ctypes.data, vocab, hidden, seq_len, chunk_sz, rope_half,
            toks.ctypes.data, docs.ctypes.data, pos.ctypes.data,
            rcos.ctypes.data, rsin.ctypes.data, max_pos,
            out_h.ctypes.data, out_bias.ctypes.data, out_c.ctypes.data,
            out_s.ctypes.data, out_tv.ctypes.data, out_gc.ctypes.data,
        )
        expected = np.zeros((seq_len, hidden), dtype=np.uint16)
        expected[:24] = embed[toks[:24]]
        np.testing.assert_array_equal(out_h, expected.T)


def test_all_five_runners_delegate_to_shared_compute_plan_cpu() -> None:
    """Verify all 5 native CoreML runners delegate MLComputePlan inspection to fast_shared_coreml.hpp."""
    pkgs = _packages_root()
    header_src = (_shared_include_dir() / "fast_shared_coreml.hpp").read_text(encoding="utf-8")
    assert "inspect_compute_plan" in header_src
    assert "URLByResolvingSymlinksInPath" in header_src
    assert "timeout_sec = 30" in header_src

    for rel in (
        "fast-bge-small/native/bge_ane_runner.mm",
        "fast-embeddinggemma-2/native/emb2_coreml_runner.mm",
        "fast-pplx/native/pplx_coreml_runner.mm",
        "fast-decision-models/native/laya_ane_runner.mm",
        "fast-gemma4/native/gemma4_ane_prefix.mm",
    ):
        src = (pkgs / rel).read_text(encoding="utf-8")
        assert "fast_shared_coreml.hpp" in src, f"{rel} missing fast_shared_coreml.hpp include"
        assert "fast_shared::inspect_compute_plan" in src, f"{rel} does not delegate to inspect_compute_plan"
        assert "[MLComputePlan loadContentsOfURL:" not in src, f"{rel} still has duplicated MLComputePlan call"


def test_unified_inspect_ane_plans_and_thread_local_stats_store_cpu(tmp_path: Path) -> None:
    """Verify unified `inspect_ane_plans` honors compute_mode ABI & warns properly, and ThreadLocalStatsStore isolates threads."""
    seen_calls: list[tuple[str, str | None, int]] = []

    class _FakeLib:
        def get_plan(self, path_b: bytes, mode: int, a_p: object, g_p: object, c_p: object) -> int:
            seen_calls.append((path_b.decode(), None, mode))
            ctypes.cast(a_p, ctypes.POINTER(ctypes.c_int))[0] = 42
            ctypes.cast(g_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            ctypes.cast(c_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            return 0

        def get_plan_fn(self, path_b: bytes, fn_b: bytes, mode: int, a_p: object, g_p: object, c_p: object) -> int:
            seen_calls.append((path_b.decode(), fn_b.decode(), mode))
            if fn_b == b"bad_cpu":
                ctypes.cast(a_p, ctypes.POINTER(ctypes.c_int))[0] = 10
                ctypes.cast(g_p, ctypes.POINTER(ctypes.c_int))[0] = 0
                ctypes.cast(c_p, ctypes.POINTER(ctypes.c_int))[0] = 3
                return 0
            if fn_b == b"fail_rc":
                return -2
            ctypes.cast(a_p, ctypes.POINTER(ctypes.c_int))[0] = 99
            ctypes.cast(g_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            ctypes.cast(c_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            return 0

        def last_err(self) -> bytes:
            return b"simulated E5RT failure"

    m1 = tmp_path / "m1.mlmodelc"
    m2 = tmp_path / "m2.mlmodelc"
    m3 = tmp_path / "m3.mlmodelc"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plans = inspect_ane_plans(
            _FakeLib(),
            {64: m1, 128: m2, 256: m3},
            get_counts_symbol="get_plan",
            get_counts_fn_symbol="get_plan_fn",
            last_error_symbol="last_err",
            bucket_fn_names={64: None, 128: "bad_cpu", 256: "fail_rc"},
            compute_mode=1,
            warn_on_cpu_fallback=True,
        )
    assert plans == {
        64: {"ane_ops": 42, "gpu_ops": 0, "cpu_ops": 0},
        128: {"ane_ops": 10, "gpu_ops": 0, "cpu_ops": 3},
    }
    assert seen_calls == [
        (str(m1), None, 1),
        (str(m2), "bad_cpu", 1),
        (str(m3), "fail_rc", 1),
    ]
    rt_msgs = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_msgs) == 2
    assert any("CPU=3" in m for m in rt_msgs)
    assert any("simulated E5RT failure" in m for m in rt_msgs)

    with warnings.catch_warnings(record=True) as fb_caught:
        warnings.simplefilter("always")
        emit_ane_fallback_warning("DemoEngine", requested_mode="hetero", reason="missing bundles")
    assert any(
        issubclass(w.category, RuntimeWarning) and "gpu_fallback_no_ane" in str(w.message)
        for w in fb_caught
    )

    # ThreadLocalStatsStore isolates concurrent threads without clobbering
    store = ThreadLocalStatsStore()
    assert store.get() is None
    barrier = threading.Barrier(2)
    observed: dict[str, dict[str, int] | None] = {}

    def _worker(name: str, val: int) -> None:
        store.set({"worker": val})
        barrier.wait()
        observed[name] = store.get()

    t1 = threading.Thread(target=_worker, args=("t1", 101))
    t2 = threading.Thread(target=_worker, args=("t2", 202))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert observed["t1"] == {"worker": 101}
    assert observed["t2"] == {"worker": 202}
    # Main thread never wrote -> receives latest snapshot
    assert store.get() in ({"worker": 101}, {"worker": 202})


def test_artifact_completeness_score_recognizes_laya_typed_coreml_bundles_cpu(tmp_path: Path) -> None:
    """Laya Core ML bundles inside artifacts/laya_typed/ outscore weights-only caches (tier 7 > tier 5)."""
    weights_only = tmp_path / "weights_only"
    (weights_only / "artifacts" / "laya_typed").mkdir(parents=True)
    (weights_only / "artifacts" / "laya_typed" / "laya_typed_emb_f16.npz").write_bytes(b"w")

    with_ane = tmp_path / "with_ane"
    (with_ane / "artifacts" / "laya_typed" / "laya_w8.mlmodelc").mkdir(parents=True)
    (with_ane / "artifacts" / "laya_typed" / "laya_typed_emb_f16.npz").write_bytes(b"w")
    (with_ane / "artifacts" / "laya_typed" / "laya_w8.mlmodelc" / "model.mil").write_text("p", encoding="utf-8")

    assert artifact_completeness_score(with_ane)[0] == 7
    assert artifact_completeness_score(weights_only)[0] == 5
    assert artifact_completeness_score(with_ane) > artifact_completeness_score(weights_only)


def test_mil_matmul_vs_einsum_staleness_detection_cpu(tmp_path: Path) -> None:
    """fs-2gaz Part A: pure-CPU MIL staleness detector catches pre-fs-zxw2 matmul attention with zero false positives."""
    stale_attn_mil = """program(1.3)
[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3520.4.1"}})]
{
    func main<ios18>(tensor<fp16, [1, 384, 1, 512]> emb_sum, tensor<fp16, [1, 1, 1, 512]> ext_mask) {
        tensor<fp16, [1, 1152, 1, 512]> conv_0 = conv(x = emb_sum)[name = string("conv_0")];
        bool matmul_0_tx = const()[name = string("matmul_0_tx"), val = bool(true)];
        tensor<fp16, [1, 12, 512, 512]> matmul_0 = matmul(x = q, y = k)[name = string("matmul_0")];
        tensor<fp16, [1, 12, 512, 512]> softmax_0 = softmax(axis = ax, x = matmul_0)[name = string("softmax_0")];
        tensor<fp16, [1, 12, 512, 32]> matmul_1 = matmul(x = softmax_0, y = v)[name = string("matmul_1")];
    } -> (matmul_1);
}
"""
    fresh_einsum_mil = """program(1.3)
{
    func main<ios18>(tensor<fp16, [1, 384, 1, 512]> emb_sum) {
        tensor<fp16, [1, 1152, 1, 512]> conv_0 = conv(x = emb_sum)[name = string("conv_0")];
        // comment with fake = matmul(x, y) must be ignored
        string dbg = const()[name = string("= matmul(x, y)"), val = string("softmax(x) = matmul(a, b)")];
        tensor<fp16, [1, 512, 1, 512]> qk0 = einsum(equation = eq1, values = (k0, q0))[name = string("qk0")];
        tensor<fp16, [1, 512, 1, 512]> sm0 = softmax(axis = ax, x = qk0)[name = string("sm0")];
        tensor<fp16, [1, 32, 1, 512]> av0 = einsum(equation = eq2, values = (v0, sm0))[name = string("av0")];
    } -> (av0);
}
"""
    non_attn_conv_mil = """program(1.3)
{
    func main<ios18>(tensor<fp16, [1, 384, 1, 256]> x) {
        tensor<fp16, [1, 32768, 1, 256]> y = conv(x = x)[name = string("c0")];
    } -> (y);
}
"""
    non_attn_mlp_classifier_mil = """program(1.3)
{
    func main<ios18>(tensor<fp16, [1, 512]> x) {
        tensor<fp16, [1, 256]> h = matmul(x = x, y = w1)[name = string("fc1")];
        tensor<fp16, [1, 10]> logits = matmul(x = h, y = w2)[name = string("fc2")];
        tensor<fp16, [1, 10]> probs = softmax(axis = ax, x = logits)[name = string("probs")];
    } -> (probs);
}
"""
    hybrid_einsum_and_matmul_mil = """program(1.3)
{
    func main<ios18>(tensor<fp16, [1, 512, 1, 64]> x) {
        tensor<fp16, [1, 64, 1, 64]> qk = einsum(equation = eq1, values = (k, q))[name = string("qk")];
        tensor<fp16, [1, 64, 1, 64]> sm = softmax(axis = ax, x = qk)[name = string("sm")];
        tensor<fp16, [1, 32, 1, 64]> av = einsum(equation = eq2, values = (v, sm))[name = string("av")];
        tensor<fp16, [1, 32, 1, 64]> aux = matmul(x = av, y = p)[name = string("aux")];
    } -> (aux);
}
"""
    multifunction_mil = """program(1.3)
[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3520.4.1"}})]
{
    func bge_b1_s512<ios18>(tensor<fp16, [1, 384, 1, 512]> emb_sum) {
        tensor<fp16, [1, 512, 1, 512]> qk0 = einsum(equation = eq1, values = (k0, q0))[name = string("qk0")];
        tensor<fp16, [1, 512, 1, 512]> sm0 = softmax(axis = ax, x = qk0)[name = string("sm0")];
        tensor<fp16, [1, 32, 1, 512]> av0 = einsum(equation = eq2, values = (v0, sm0))[name = string("av0")];
    } -> (av0);
    func bge_b2_s512<ios18>(tensor<fp16, [2, 384, 1, 512]> emb_sum) {
        tensor<fp16, [2, 12, 512, 512]> qk0 = matmul(x = q, y = k)[name = string("qk0")];
        tensor<fp16, [2, 12, 512, 512]> sm0 = softmax(axis = ax, x = qk0)[name = string("sm0")];
        tensor<fp16, [2, 12, 512, 32]> av0 = matmul(x = sm0, y = v)[name = string("av0")];
    } -> (av0);
}
"""

    # Direct pure-CPU MIL text checks
    st_stale = inspect_mil_text(stale_attn_mil)
    assert st_stale is not None
    assert st_stale["stale_matmul_attention"] is True
    assert st_stale["einsum_ops"] == 0 and st_stale["matmul_ops"] == 2 and st_stale["softmax_ops"] == 1

    st_fresh = inspect_mil_text(fresh_einsum_mil)
    assert st_fresh is not None
    assert st_fresh["stale_matmul_attention"] is False
    assert st_fresh["einsum_ops"] == 2 and st_fresh["matmul_ops"] == 0 and st_fresh["softmax_ops"] == 1

    st_conv = inspect_mil_text(non_attn_conv_mil)
    assert st_conv is not None and st_conv["stale_matmul_attention"] is False
    assert st_conv["conv_ops"] == 1 and st_conv["matmul_ops"] == 0 and st_conv["einsum_ops"] == 0

    st_mlp = inspect_mil_text(non_attn_mlp_classifier_mil)
    assert st_mlp is not None and st_mlp["stale_matmul_attention"] is False
    assert st_mlp["matmul_ops"] == 2 and st_mlp["softmax_ops"] == 1 and st_mlp["einsum_ops"] == 0

    st_hyb = inspect_mil_text(hybrid_einsum_and_matmul_mil)
    assert st_hyb is not None and st_hyb["stale_matmul_attention"] is False
    assert st_hyb["einsum_ops"] == 2 and st_hyb["matmul_ops"] == 1

    # Multifunction parsing & per-function isolation
    parsed_mf = parse_mil_functions(multifunction_mil)
    assert set(parsed_mf.keys()) == {"bge_b1_s512", "bge_b2_s512"}
    assert inspect_mil_text(multifunction_mil, fn_name="bge_b1_s512")["stale_matmul_attention"] is False  # type: ignore[index]
    assert inspect_mil_text(multifunction_mil, fn_name="bge_b2_s512")["stale_matmul_attention"] is True  # type: ignore[index]
    assert inspect_mil_text(multifunction_mil, fn_name="missing_fn") is None

    # End-to-end inspect_ane_plans integration with real bundle dirs + symlink
    stale_dir = tmp_path / "bge_b1_s512_fp16.mlmodelc"
    fresh_dir = tmp_path / "emb2_pk_s512_w8.mlmodelc"
    non_attn_dir = tmp_path / "router_conv1x1.mlmodelc"
    mlp_dir = tmp_path / "classifier_mlp.mlmodelc"
    mf_dir = tmp_path / "bge_ane_w8a16.mlmodelc"
    for d, content in (
        (stale_dir, stale_attn_mil),
        (fresh_dir, fresh_einsum_mil),
        (non_attn_dir, non_attn_conv_mil),
        (mlp_dir, non_attn_mlp_classifier_mil),
        (mf_dir, multifunction_mil),
    ):
        d.mkdir()
        (d / "model.mil").write_text(content, encoding="utf-8")

    sym_fresh = tmp_path / "bge_b1_s512_w8a16.mlmodelc"
    sym_fresh.symlink_to(mf_dir.name)
    sym_info = inspect_mil_attention_ops(sym_fresh)
    assert sym_info is not None
    assert sym_info["function_name"] == "bge_b1_s512"
    assert sym_info["stale_matmul_attention"] is False

    class _AllAneLib:
        def get_plan(self, _p: bytes, _mode: int, a_p: object, g_p: object, c_p: object) -> int:
            ctypes.cast(a_p, ctypes.POINTER(ctypes.c_int))[0] = 893
            ctypes.cast(g_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            ctypes.cast(c_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            return 0

        def get_plan_fn(self, _p: bytes, _fn: bytes, _mode: int, a_p: object, g_p: object, c_p: object) -> int:
            ctypes.cast(a_p, ctypes.POINTER(ctypes.c_int))[0] = 893
            ctypes.cast(g_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            ctypes.cast(c_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            return 0

    # Stale bundle triggers warning despite 100% ANE (cpu=0, gpu=0); fresh & non-attention bundles stay silent
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plans = inspect_ane_plans(
            _AllAneLib(),
            {
                1: stale_dir,
                2: fresh_dir,
                3: non_attn_dir,
                4: mlp_dir,
                5: mf_dir,
                6: mf_dir,
            },
            get_counts_symbol="get_plan",
            get_counts_fn_symbol="get_plan_fn",
            bucket_fn_names={1: None, 2: None, 3: None, 4: None, 5: "bge_b1_s512", 6: "bge_b2_s512"},
            compute_mode=1,
            warn_on_cpu_fallback=True,
        )

    assert plans[1] == {"ane_ops": 893, "gpu_ops": 0, "cpu_ops": 0, "mil_einsum_ops": 0, "mil_matmul_ops": 2}
    assert plans[2] == {"ane_ops": 893, "gpu_ops": 0, "cpu_ops": 0, "mil_einsum_ops": 2, "mil_matmul_ops": 0}
    assert plans[3] == {"ane_ops": 893, "gpu_ops": 0, "cpu_ops": 0, "mil_einsum_ops": 0, "mil_matmul_ops": 0}
    assert plans[4] == {"ane_ops": 893, "gpu_ops": 0, "cpu_ops": 0, "mil_einsum_ops": 0, "mil_matmul_ops": 2}
    assert plans[5] == {"ane_ops": 893, "gpu_ops": 0, "cpu_ops": 0, "mil_einsum_ops": 2, "mil_matmul_ops": 0}
    assert plans[6] == {"ane_ops": 893, "gpu_ops": 0, "cpu_ops": 0, "mil_einsum_ops": 0, "mil_matmul_ops": 2}

    rt_msgs = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_msgs) == 2, f"Expected exactly 2 stale warnings (keys 1 and 6), got {rt_msgs}"
    assert any("bge_b1_s512_fp16.mlmodelc" in m and "mil_einsum_ops=0" in m for m in rt_msgs)
    assert any("bge_ane_w8a16.mlmodelc [bge_b2_s512]" in m and "mil_matmul_ops=2" in m for m in rt_msgs)

    # Explicit warn_on_stale_matmul=False silences staleness warnings while preserving MIL counts
    with warnings.catch_warnings(record=True) as silenced:
        warnings.simplefilter("always")
        plans_silent = inspect_ane_plans(
            _AllAneLib(),
            {1: stale_dir},
            get_counts_symbol="get_plan",
            warn_on_cpu_fallback=True,
            warn_on_stale_matmul=False,
        )
    assert plans_silent[1]["mil_matmul_ops"] == 2
    assert not [w for w in silenced if issubclass(w.category, RuntimeWarning)]

    # warn_on_cpu_fallback=False + warn_on_stale_matmul=True still surfaces staleness warning
    with warnings.catch_warnings(record=True) as explicit_on:
        warnings.simplefilter("always")
        _ = inspect_ane_plans(
            _AllAneLib(),
            {1: stale_dir},
            get_counts_symbol="get_plan",
            warn_on_cpu_fallback=False,
            warn_on_stale_matmul=True,
        )
    assert len([w for w in explicit_on if issubclass(w.category, RuntimeWarning)]) == 1

    # Mixed multifunction inspected with fn_name=None reports truthful mil_einsum_ops count (not hardcoded 0)
    with warnings.catch_warnings(record=True) as mixed_caught:
        warnings.simplefilter("always")
        mixed_plans = inspect_ane_plans(
            _AllAneLib(),
            {1: mf_dir},
            get_counts_symbol="get_plan",
            warn_on_cpu_fallback=True,
        )
    assert mixed_plans[1]["mil_einsum_ops"] == 2
    assert mixed_plans[1]["mil_matmul_ops"] == 2
    mixed_rt = [str(w.message) for w in mixed_caught if issubclass(w.category, RuntimeWarning)]
    assert len(mixed_rt) == 1 and "mil_einsum_ops=2" in mixed_rt[0] and "mil_matmul_ops=2" in mixed_rt[0]


def test_mil_parser_ignores_comments_strings_func_attrs_and_handles_oserror_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fs-2gaz hardening: comments/strings/attrs before or inside funcs never desync MIL parsing; cache & OSError safe."""
    import fast_shared.ane_plans as ane_plans_mod

    tricky_mil = """program(1.3)
[buildInfo = dict<string, string>({{"note", "func fake_in_str(unbalanced"}, {"ver", "1.0"}})]
{
    // func fake_in_line_comment(unbalanced
    /* func fake_in_block_comment(unbalanced {
       tensor<fp16, [1]> z = matmul(x = a, y = b);
    */
    func main<ios18>(tensor<fp16, [1, 384, 1, 128]> emb_sum)
    [fnInfo = dict<string, string>({{"k", "v"}})]
    {
        /* tensor<fp16, [1]> bad1 = matmul(x = a, y = b);
           tensor<fp16, [1]> bad2 = softmax(x = bad1);
           tensor<fp16, [1]> bad3 = matmul(x = bad2, y = c); */
        tensor<fp16, [1, 128, 1, 128]> qk = einsum(equation = eq1, values = (k, q))[name = string("qk")];
        tensor<fp16, [1, 128, 1, 128]> sm = softmax(axis = ax, x = qk)[name = string("sm")];
        tensor<fp16, [1, 32, 1, 128]> av = einsum(equation = eq2, values = (v, sm))[name = string("av")];
    } -> (av);
}
"""
    funcs = parse_mil_functions(tricky_mil)
    assert list(funcs.keys()) == ["main"]
    st = inspect_mil_text(tricky_mil)
    assert st is not None
    assert st["function_name"] == "main"
    assert st["einsum_ops"] == 2
    assert st["matmul_ops"] == 0
    assert st["softmax_ops"] == 1
    assert st["stale_matmul_attention"] is False

    # Verify _parsed_cache prevents redundant parse_mil_functions calls when fn_name=None
    bundle_dir = tmp_path / "cached_bundle.mlmodelc"
    bundle_dir.mkdir()
    (bundle_dir / "model.mil").write_text(tricky_mil, encoding="utf-8")
    parse_calls = 0
    orig_parse = ane_plans_mod.parse_mil_functions

    def _counting_parse(txt: str) -> dict[str, str]:
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(txt)

    monkeypatch.setattr(ane_plans_mod, "parse_mil_functions", _counting_parse)
    cache: dict[Path, tuple[str, dict[str, str]]] = {}
    info1 = inspect_mil_attention_ops(bundle_dir, _parsed_cache=cache)
    info2 = inspect_mil_attention_ops(bundle_dir, _parsed_cache=cache)
    assert info1 == info2 and info1 is not None and info1["einsum_ops"] == 2
    assert parse_calls == 1, f"Expected single parse via _parsed_cache, got {parse_calls}"

    # Verify symlink loop (ELOOP OSError on .mil path) returns None cleanly
    loop_a = tmp_path / "loop_a.mil"
    loop_b = tmp_path / "loop_b.mil"
    loop_a.symlink_to(loop_b.name)
    loop_b.symlink_to(loop_a.name)
    assert inspect_mil_attention_ops(loop_a) is None
