"""Static MLX Python / Metal 4 kernel and CoreML MIL Program IR dtype & regression guard.

Targets known Apple Silicon M4 (Apple9) / M5+ (Apple10/NAX) silent performance & accuracy regressions:
  1. Integer (`int32`/`int64`/`bool`) or `float32` SDPA masks and Q/K/V-vs-mask dtype mismatches.
  2. Mixed `bfloat16` x `float16` or `bf16/fp16` x `float32` scale/bias/weight implicit upcasts,
     including unpacked `mx.quantize(...)` tuples and `gather_qmm` missing `lhs_indices` / `sorted_indices=True`.
  3. Unintended `mx.float32` outputs, mutable `device float*` pointers, Metal 4 `tensor<device ...>`
     mismatches, and `const device` half/bfloat mismatches in custom Metal kernels.
  4. `0D` scalar arrays (`reshape(())`, `mx.zeros(())`, `mx.ones(())`, `mx.full((), ...)`, scalar `mx.array(x)`)
     and non-contiguous transposed views (`.T`, `mx.transpose`) passed to `mx.fast.metal_kernel`.
  5. `mx.compile` inside loops, synchronous offset/layer/while-loop `mx.eval`, and implicit host-GPU syncs.
  6. CoreML MIL `Program` `cast(..., dtype="fp32")`, `common::add_fp16_cast` pass artifacts,
     non-FP16 I/O, FP32 compute ops, non-FP16 SDPA masks, static-weight `mb.matmul`/`mb.linear`
     ANE warnings, FP16/ANE subnormal `< 2^-14` `clamp`/`rsqrt`/`layer_norm` eps constants,
     FP16 attention mask constants `< -65504.0` (`-1e9`, `-inf`), and uncast Python float literals
     in FP16 MIL builder ops.
  7. MSL/PTQ safety rules (`fs-xh68`): lane-divergent `simd_shuffle*` (`METAL_DIVERGENT_SIMD_SHUFFLE`),
     FP16 horizontal-add overflow before widening (`METAL_HALF_HADD_OVERFLOW`), inactive-lane zero-mask
     scale multiplies (`METAL_INACTIVE_LANE_ZERO_MUL`), truncated `uint32` RNG in MLX benchmarks
     (`MLX_BENCH_TRUNCATED_UINT32_RNG`), FP16 Viterbi state-0 anchoring (`METAL_FP16_VITERBI_STATE0_SHIFT`),
     and curvature-weighted pre-Viterbi scale RMS init (`PTQ_CURVATURE_WEIGHTED_PRE_VITERBI_RMS`).
  8. Signed 32-bit MSL pointer-offset wrap rule (`fs-ummu`, clean-room port of Blaze `TV-ADDR-WIDTH`):
     catches unguarded signed `int`/`int32_t` multiplicative pointer indexing (`Buf[r * N + c]`,
     `auto p = Buf + r * N;`, `int off = r * N + c; Buf[off]`) without 64-bit `size_t`/`ulong`/`uint64_t`
     widening (`MSL_INT32_INDEX_WRAP`).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Literal, Sequence

Severity = Literal["error", "warning"]

# IEEE-754 binary16 smallest positive normal (2^-14 = 6.103515625e-5) and max finite magnitude.
_FP16_MIN_NORMAL: float = float(2.0**-14)
_FP16_MAX_FINITE: float = 65504.0
_TORCH_ONLY_QUANT_DTYPES: frozenset[str] = frozenset({"mxint8", "int6", "uint6"})
_COREML_QUANT_CONFIG_SUFFIXES: tuple[str, ...] = (
    "OpLinearQuantizerConfig",
    "OpPalettizerConfig",
    "ModuleLinearQuantizerConfig",
    "ModulePalettizerConfig",
)

_NON_ANE_FP32_SCOPE_RE = re.compile(
    r"(?:^|_)(?:cpu|fp32|f32|mm32)(?:_|$)|(?:rmsnorm|layernorm|lin|rope|norm|matmul|conv|attn|mlp)32$",
    re.IGNORECASE,
)
_TRIL_TRIU_HELPER_RE = re.compile(r"(?:^|_)(?:tril|triu|cumsum|eye)(?:_|$)", re.IGNORECASE)
_TRIL_TRIU_VAR_RE = re.compile(r"(?:^|_)(?:tril|triu|cumsum|causal|eye)(?:_|$)", re.IGNORECASE)
_SAFE_CLAMP_EPS_CALLS = frozenset(
    {
        "clamp_fp16_eps",
        "safe_fp16_layernorm_epsilon",
        "_laya_ln_gain_and_eps",
    }
)
_COREML_FLOAT_LITERAL_OP_ARGS: dict[str, tuple[tuple[str, int | None], ...]] = {
    "add": (("x", 0), ("y", 1)),
    "sub": (("x", 0), ("y", 1)),
    "mul": (("x", 0), ("y", 1)),
    "real_div": (("x", 0), ("y", 1)),
    "maximum": (("x", 0), ("y", 1)),
    "minimum": (("x", 0), ("y", 1)),
    "pow": (("x", 0), ("y", 1)),
    "const": (("val", 0),),
    "fill": (("value", None),),
    "select": (("a", 1), ("b", 2)),
    "clip": (("alpha", 1), ("beta", 2)),
    "pad": (("constant_val", None),),
    "layer_norm": (("epsilon", None),),
}

_ALLOWED_FP32_STATS_OUTPUTS = frozenset(
    {
        "ml_part",
        "lse",
        "lse_part",
        "m_l",
        "stats",
        "acc_f32",
    }
)

_INT_DTYPES = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
)
_LOW_FLOAT_DTYPES = frozenset({"float16", "bfloat16"})
_FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32"})

# Metal pointer patterns (Metal 3 & Metal 4)
_DEVICE_FP32_PTR_RE = re.compile(r"\bdevice\s+(?:const\s+)?(?:packed_)?float(?:[234])?\s*\*")
_DEVICE_BF16_PTR_RE = re.compile(r"\bdevice\s+(?:const\s+)?(?:packed_)?bfloat(?:[234])?\s*\*")
_DEVICE_FP16_PTR_RE = re.compile(r"\bdevice\s+(?:const\s+)?(?:packed_)?half(?:[234])?\s*\*")

# Metal 4 <metal_tensor> declarations
_TENSOR_FP32_RE = re.compile(r"\btensor\s*<\s*(?:const\s+)?device\s+(?:const\s+)?float\b")
_TENSOR_BF16_RE = re.compile(r"\btensor\s*<\s*(?:const\s+)?device\s+(?:const\s+)?bfloat\b")
_TENSOR_FP16_RE = re.compile(r"\btensor\s*<\s*(?:const\s+)?device\s+(?:const\s+)?half\b")

_METAL_DTYPE_BYTES: dict[str, int] = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "uint16": 2,
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "int64": 8,
    "uint64": 8,
}
_SMALL_ROW_BUF_NAME_RE = re.compile(
    r"(?:^|_)(?:scale_bias|scales|biases|norms|q_const|q_norm|q_delta|q_f16|q_c_rot|q_bits|q_planes|q_pad|params|meta|doc_offsets|cand_idx)(?:_|$)",
    re.IGNORECASE,
)

# Consolidated MSL / PTQ safety rule patterns (`fs-xh68`)
_MSL_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_MSL_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_MSL_SIMD_SHUFFLE_RE = re.compile(
    r"\b(?:simd_shuffle(?:_xor|_up|_down|_rotate_up|_rotate_down)?|simd_broadcast)\s*\("
)
_MSL_IF_RE = re.compile(r"\bif\s*\(")
_MSL_FOR_RE = re.compile(r"\bfor\s*\(")
_MSL_LANE_DIVERGENT_COND_RE = re.compile(
    r"\b(?:lane(?:_id|_k|_idx)?|simd_lane(?:_id)?|thread_index_in_simdgroup"
    r"|sub2|sub_k|odd_l|g_valid|gv|col_valid|col_base|lane_valid|k_valid"
    r"|tid(?:_in_tg)?|thread_position_in_threadgroup)\b"
)
_MSL_UNIFORM_SIMD_ID_RE = re.compile(
    r"\b(?:tid(?:_in_tg)?|thread_position_in_threadgroup(?:\.x)?)\s*(?:>>\s*5u?|/\s*32u?)"
)
_MSL_FLOAT_CAST_RE = re.compile(r"(?:\bstatic_cast\s*<\s*float\s*>|\(\s*float\s*\)|\bfloat)\s*\(")
_MSL_NON_HALF_VEC_TYPE_RE = re.compile(
    r"\b(?:float|int|uint|short|ushort|char|uchar|long|ulong)[234]\b"
)
_MSL_PARAM_TYPE_START_RE = re.compile(
    r"^(?:const|device|thread|threadgroup|constant|half|bfloat|float|int|uint|short|ushort|char|uchar|long|ulong|bool|size_t)\d*\b"
)
_MSL_VEC_LANE_HADD_RE = re.compile(
    r"\b([A-Za-z_]\w*)(?:\[[^\]]+\])?\.[xyzwrgba]\s*[+-]\s*([A-Za-z_]\w*)(?:\[[^\]]+\])?\.[xyzwrgba]\b"
)
_MSL_INACTIVE_MASK_MUL_RE = re.compile(
    r"(?:[\w)\]]\s*\*=\s*(?:g_valid|gv|col_valid|lane_valid|k_valid|\bg\s*<\s*\w+|\bcol_base\s*<\s*\w+)\s*\?\s*1\.0[fh]?\s*:\s*0\.0[fh]?"
    r"|[\w)\]]\s*\*=?\s*(?:g_mask|lane_mask|valid_mask|col_mask|k_mask)\b"
    r"|\b(?:g_mask|lane_mask|valid_mask|col_mask|k_mask)\s*\*\s*[\w(]"
    r"|[\w)\]]\s*\*=?\s*(?:float|half|static_cast\s*<\s*(?:float|half)\s*>)\s*\(\s*(?:g_valid|gv|col_valid|lane_valid|k_valid)\s*\)"
    r"|\b(?:float|half|static_cast\s*<\s*(?:float|half)\s*>)\s*\(\s*(?:g_valid|gv|col_valid|lane_valid|k_valid)\s*\)\s*\*\s*[\w(]"
    r"|[\w)\]]\s*\*=?\s*\(\s*(?:g_valid|gv|col_valid|lane_valid|k_valid|\bg\s*<\s*\w+|\bcol_base\s*<\s*\w+)\s*\?\s*1\.0[fh]?\s*:\s*0\.0[fh]?\s*\)"
    r"|\(\s*(?:g_valid|gv|col_valid|lane_valid|k_valid|\bg\s*<\s*\w+|\bcol_base\s*<\s*\w+)\s*\?\s*1\.0[fh]?\s*:\s*0\.0[fh]?\s*\)\s*\*\s*[\w(])"
)
_MSL_INACTIVE_MASK_VAR_DEF_RE = re.compile(
    r"\b(?:float|half)\s+([A-Za-z_]\w*)\s*=\s*(?:"
    r"\(?\s*(?:g_valid|gv|col_valid|lane_valid|k_valid|\bg\s*<\s*\w+|\bcol_base\s*<\s*\w+)\s*\)?\s*\?\s*1\.0[fh]?\s*:\s*0\.0[fh]?"
    r"|(?:float|half)\s*\(\s*(?:g_valid|gv|col_valid|lane_valid|k_valid)\s*\))"
)
_MSL_TG_HALF_BUF_DECL_RE = re.compile(r"\bthreadgroup\s+half\s+([A-Za-z_]\w*)\s*\[")
_MSL_TG_FLOAT_BUF_DECL_RE = re.compile(r"\bthreadgroup\s+float\s+([A-Za-z_]\w*)\s*\[")
_MSL_A_BUF_STATE0_SHIFT_FRAG_RE = re.compile(
    r"(?:\bfloat\s+[A-Za-z_]\w*\s*=\s*(?:static_cast\s*<\s*float\s*>|\(\s*float\s*\)|\bfloat)\s*\(\s*a_buf\s*\[[^\]]+\]\s*\[\s*0u?\s*\]\s*\)"
    r"|-\s*(?:static_cast\s*<\s*float\s*>|\(\s*float\s*\)|\bfloat)\s*\(\s*a_buf\s*\[[^\]]+\]\s*\[\s*0u?\s*\]\s*\))"
)
_MSL_SYNTAX_HINT_RE = re.compile(
    r"(?:\bsimd_shuffle|\bsimd_broadcast|\bthreadgroup\s+(?:half|float|uint|int|short)\b"
    r"|\bas_type\s*<|\bfma\s*\(|\bdevice\s+|\bhalf[234]\b|\bfloat[234]\b|\buint[234]\b|;\s*(?://.*)?$)",
    re.MULTILINE,
)
_EMBEDDED_PYTHON_FIXTURE_RE = re.compile(
    r"(?:^|\n)\s*(?:import\s+\w+|from\s+\w+\s+import\s+|def\s+\w+\s*\(|class\s+\w+|mx\.fast\.metal_kernel\s*\()"
)
_CURVATURE_VAR_RE = re.compile(
    r"^(?:om|om_\w+|omega\w*|h_diag\w*|h_eff\w*|hess\w*|curv\w*)$",
    re.IGNORECASE,
)
_CURVATURE_SUM_VAR_RE = re.compile(
    r"^(?:om_sum\w*|omega_sum\w*|sum_om\w*|h_sum\w*|curv_sum\w*|hess_sum\w*|om_e_sum\w*)$",
    re.IGNORECASE,
)
_VITERBI_CONTEXT_RE = re.compile(r"(?:viterbi|trellis|xort)", re.IGNORECASE)
_SKIP_MSL_CALL_CHAINS = frozenset(
    {
        "re.compile",
        "re.search",
        "re.match",
        "re.finditer",
        "re.findall",
        "re.sub",
        "re.fullmatch",
        "self._emit",
        "self._emit_once",
        "self._emit_coreml_once",
        "GuardFinding",
        "check_mlx_source",
        "ir_dtype_guard.check_mlx_source",
        "pytest.raises",
    }
)
# Wave 4/5/5b certified dead-end macOS UMA & cold-NVMe APIs (zero-false-positive code-only rules)
_DEAD_UMA_PURGEABLE_IDENTS = frozenset({"MTLPurgeableStateEmpty", "setPurgeableState"})
_DEAD_PLAIN_MADV_FREE_IDENT = "MADV_FREE"
_DEAD_COLD_NVME_FCNTL_IDENTS = frozenset({"F_RDADVISE", "F_RDADVISEV", "F_NOCACHE_EXT", "F_BARRIERFSYNC"})
_NATIVE_C_OBJC_HINT_RE = re.compile(
    r"(?:#include\s*<|@autoreleasepool\b|\bid\s*<\s*MTL|extern\s+\"C\")"
)
_NATIVE_PURGEABLE_RE = re.compile(r"\bMTLPurgeableStateEmpty\b|\bsetPurgeableState\s*:")
_NATIVE_PLAIN_MADV_FREE_RE = re.compile(r"\bmadvise\s*\([^;]*\bMADV_FREE\b(?!_REUSABLE)")
_NATIVE_DEAD_FCNTL_RE = re.compile(
    r"\bfcntl\s*\([^;]*\b(F_RDADVISEV|F_RDADVISE|F_NOCACHE_EXT|F_BARRIERFSYNC)\b"
)


def _strip_msl_comments(text: str) -> str:
    """Strip C++/MSL `//` and `/* ... */` comments while preserving exact line breaks."""
    no_block = _MSL_BLOCK_COMMENT_RE.sub(
        lambda m: "".join("\n" if ch == "\n" else " " for ch in m.group(0)),
        text,
    )
    return _MSL_LINE_COMMENT_RE.sub(lambda m: " " * len(m.group(0)), no_block)


def _msl_is_in_ternary_arm(clean_src: str, call_start: int) -> bool:
    """Return True if a call at `call_start` sits inside the `? ...` or `: ...` arm of a ternary.

    Uses parenthesis-depth-aware backward scanning so C++ scope `::` (e.g. `metal::max(..., simd_shuffle_xor)`)
    and uniform shuffles whose *arguments* use ternaries (e.g. `simd_shuffle_xor(odd_l ? v0 : v1, 1)`)
    or closed prior ternaries (`(odd_l ? v1 : v0) + simd_shuffle_xor(...)`) never false-trigger.
    """
    i = call_start - 1
    paren_depth = 0
    in_prior_arg = False
    n = len(clean_src)
    while i >= 0:
        ch = clean_src[i]
        if ch in (";", "{", "}"):
            return False
        if ch == ")":
            paren_depth += 1
        elif ch == "(":
            if paren_depth > 0:
                paren_depth -= 1
            else:
                # Stepped out of an enclosing call/grouping `( ... )`;
                # any earlier `,` belonged to a sibling argument inside it.
                in_prior_arg = False
        elif paren_depth == 0:
            if ch == ",":
                in_prior_arg = True
            elif not in_prior_arg:
                if ch == "?":
                    return True
                if ch == ":":
                    prev_is_colon = i > 0 and clean_src[i - 1] == ":"
                    next_is_colon = i + 1 < n and clean_src[i + 1] == ":"
                    if prev_is_colon:
                        i -= 1
                    elif not next_is_colon:
                        # Potential false arm of `cond ? a : simd_shuffle(...)`;
                        # keep scanning left for its matching `?`.
                        pass
        i -= 1
    return False


def _find_msl_divergent_simd_shuffles(clean_src: str) -> list[tuple[int, str]]:
    """Detect `simd_shuffle*` / `simd_broadcast` inside ternary arms or lane-divergent `if` branches."""
    hits: list[tuple[int, str]] = []
    seen_lines: set[int] = set()

    # 1. Ternary-arm check (`cond ? simd_shuffle*(...) : ...` or `cond ? ... : simd_shuffle*(...)`)
    for m in _MSL_SIMD_SHUFFLE_RE.finditer(clean_src):
        if _msl_is_in_ternary_arm(clean_src, m.start()):
            rel_line = clean_src.count("\n", 0, m.start())
            if rel_line not in seen_lines:
                seen_lines.add(rel_line)
                fn_name = m.group(0).split("(")[0].strip()
                hits.append(
                    (
                        rel_line,
                        f"`{fn_name}` placed inside one arm of a ternary (`?:`) executes in lane-divergent control flow (UB on Apple GPU); hoist `{fn_name}` into a uniform temporary before the ternary.",
                    )
                )

    # 2. Enclosing lane-divergent `if (...)`, `else`, and `for (...)` check
    stack: list[tuple[str, str]] = []
    last_popped: tuple[str, str] | None = None
    pending_else_div: tuple[str, str] | None = None
    i = 0
    n = len(clean_src)
    while i < n:
        ch = clean_src[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "{":
            stack.append(("block", ""))
            last_popped = None
            pending_else_div = None
            i += 1
            continue
        if ch == "}":
            last_popped = stack.pop() if stack else None
            pending_else_div = None
            i += 1
            continue
        is_word_start = i == 0 or not (clean_src[i - 1].isalnum() or clean_src[i - 1] == "_")
        if (
            is_word_start
            and clean_src.startswith("else", i)
            and (i + 4 == n or not (clean_src[i + 4].isalnum() or clean_src[i + 4] == "_"))
        ):
            prev_pop = last_popped
            last_popped = None
            pending_else_div = None
            nxt = i + 4
            while nxt < n and clean_src[nxt].isspace():
                nxt += 1
            is_prev_div_if = prev_pop is not None and prev_pop[0] == "div_if"
            if (
                nxt < n
                and clean_src.startswith("if", nxt)
                and (nxt + 2 == n or not (clean_src[nxt + 2].isalnum() or clean_src[nxt + 2] == "_"))
            ):
                if is_prev_div_if:
                    pending_else_div = prev_pop
                i = nxt
                continue
            if nxt < n and clean_src[nxt] == "{":
                if is_prev_div_if and prev_pop is not None:
                    stack.append(("div_if", f"else` of `{prev_pop[1]}"))
                else:
                    stack.append(("block", ""))
                i = nxt + 1
                continue
            if is_prev_div_if and prev_pop is not None:
                semi = clean_src.find(";", nxt)
                if semi != -1:
                    stmt = clean_src[nxt : semi + 1]
                    m_sh = _MSL_SIMD_SHUFFLE_RE.search(stmt)
                    if m_sh is not None:
                        pos = nxt + m_sh.start()
                        rel_line = clean_src.count("\n", 0, pos)
                        if rel_line not in seen_lines:
                            seen_lines.add(rel_line)
                            fn_name = m_sh.group(0).split("(")[0].strip()
                            hits.append(
                                (
                                    rel_line,
                                    f"`{fn_name}` inside lane-divergent `else` of `{prev_pop[1]}` violates Metal uniform control-flow requirement; hoist `{fn_name}` before the branch.",
                                )
                            )
            i = nxt
            continue
        if is_word_start and clean_src.startswith("if", i):
            m_if = _MSL_IF_RE.match(clean_src, i)
            if m_if is not None:
                inherited_div = pending_else_div
                last_popped = None
                pending_else_div = None
                j = m_if.end() - 1
                d = 0
                k = j
                while k < n:
                    if clean_src[k] == "(":
                        d += 1
                    elif clean_src[k] == ")":
                        d -= 1
                        if d == 0:
                            break
                    k += 1
                if k < n and d == 0:
                    cond = clean_src[j + 1 : k].strip()
                    cond_norm = _MSL_UNIFORM_SIMD_ID_RE.sub("", cond)
                    is_div_cond = bool(_MSL_LANE_DIVERGENT_COND_RE.search(cond_norm)) or (inherited_div is not None)
                    label = f"if ({cond})"
                    nxt = k + 1
                    while nxt < n and clean_src[nxt].isspace():
                        nxt += 1
                    if nxt < n and clean_src[nxt] == "{":
                        stack.append(("div_if" if is_div_cond else "if", label))
                        i = nxt + 1
                        continue
                    if is_div_cond:
                        semi = clean_src.find(";", nxt)
                        if semi != -1:
                            stmt = clean_src[nxt : semi + 1]
                            m_sh = _MSL_SIMD_SHUFFLE_RE.search(stmt)
                            if m_sh is not None:
                                pos = nxt + m_sh.start()
                                rel_line = clean_src.count("\n", 0, pos)
                                if rel_line not in seen_lines:
                                    seen_lines.add(rel_line)
                                    fn_name = m_sh.group(0).split("(")[0].strip()
                                    hits.append(
                                        (
                                            rel_line,
                                            f"`{fn_name}` inside lane-divergent `{label}` violates Metal uniform control-flow requirement; hoist `{fn_name}` before the branch.",
                                        )
                                    )
                            if "{" not in stmt and "}" not in stmt and not _MSL_IF_RE.search(stmt) and not _MSL_FOR_RE.search(stmt):
                                last_popped = ("div_if", label)
                                i = semi + 1
                                continue
                    i = nxt
                    continue
        if is_word_start and clean_src.startswith("for", i):
            m_for = _MSL_FOR_RE.match(clean_src, i)
            if m_for is not None:
                last_popped = None
                pending_else_div = None
                j = m_for.end() - 1
                d = 0
                k = j
                while k < n:
                    if clean_src[k] == "(":
                        d += 1
                    elif clean_src[k] == ")":
                        d -= 1
                        if d == 0:
                            break
                    k += 1
                if k < n and d == 0:
                    hdr = clean_src[j + 1 : k].strip()
                    hdr_norm = _MSL_UNIFORM_SIMD_ID_RE.sub("", hdr)
                    is_div_for = bool(_MSL_LANE_DIVERGENT_COND_RE.search(hdr_norm))
                    label = f"for ({hdr})"
                    nxt = k + 1
                    while nxt < n and clean_src[nxt].isspace():
                        nxt += 1
                    if nxt < n and clean_src[nxt] == "{":
                        stack.append(("div_for" if is_div_for else "for", label))
                        i = nxt + 1
                        continue
                    if is_div_for:
                        semi = clean_src.find(";", nxt)
                        if semi != -1:
                            stmt = clean_src[nxt : semi + 1]
                            m_sh = _MSL_SIMD_SHUFFLE_RE.search(stmt)
                            if m_sh is not None:
                                pos = nxt + m_sh.start()
                                rel_line = clean_src.count("\n", 0, pos)
                                if rel_line not in seen_lines:
                                    seen_lines.add(rel_line)
                                    fn_name = m_sh.group(0).split("(")[0].strip()
                                    hits.append(
                                        (
                                            rel_line,
                                            f"`{fn_name}` inside lane-divergent `{label}` violates Metal uniform control-flow requirement; hoist `{fn_name}` outside the divergent loop.",
                                        )
                                    )
                    i = nxt
                    continue
        last_popped = None
        pending_else_div = None
        if is_word_start and clean_src.startswith("simd_", i):
            m_sh = _MSL_SIMD_SHUFFLE_RE.match(clean_src, i)
            if m_sh is not None:
                div_conds = [label for kind, label in stack if kind in ("div_if", "div_for")]
                if div_conds:
                    rel_line = clean_src.count("\n", 0, i)
                    if rel_line not in seen_lines:
                        seen_lines.add(rel_line)
                        fn_name = m_sh.group(0).split("(")[0].strip()
                        hits.append(
                            (
                                rel_line,
                                f"`{fn_name}` inside lane-divergent `{div_conds[-1]}` violates Metal uniform control-flow requirement; hoist `{fn_name}` before the branch.",
                            )
                        )
                i = m_sh.end()
                continue
        i += 1
    return hits


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int] | None:
    """Given `open_idx` pointing at `(`, return `(inner_text, close_idx)` or None."""
    n = len(text)
    if open_idx >= n or text[open_idx] != "(":
        return None
    depth = 0
    for j in range(open_idx, n):
        c = text[j]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : j], j
    return None


def _strip_inner_float_casts(expr: str) -> str:
    """Replace nested `float(...)` / `(float)(...)` / `static_cast<float>(...)` subexpressions with `_F_`."""
    out = expr
    for _ in range(8):
        m = _MSL_FLOAT_CAST_RE.search(out)
        if m is None:
            break
        res = _extract_balanced_parens(out, m.end() - 1)
        if res is None:
            break
        _, close_idx = res
        out = out[: m.start()] + "_F_" + out[close_idx + 1 :]
    return out


def _extract_non_half_vec_vars(clean_src: str) -> set[str]:
    """Extract variable names declared with non-`half` vector types (`float2..4`, `int2..4`, etc.),
    including initialized comma-separated declarators such as `int2 iv0 = int2(1,2), iv1 = int2(3,4);`."""
    out: set[str] = set()
    n = len(clean_src)
    for m in _MSL_NON_HALF_VEC_TYPE_RE.finditer(clean_src):
        pos = m.end()
        while pos < n and clean_src[pos] in " \t\r\n*&":
            pos += 1
        if pos >= n or not (clean_src[pos].isalpha() or clean_src[pos] == "_"):
            continue
        # Scan the declarator list up to `;`, `{`, `}`, or unmatched `)`, splitting at depth-0 commas.
        depth_p = 0
        depth_b = 0
        depth_c = 0
        chunks: list[str] = []
        chunk_start = pos
        k = pos
        while k < n:
            ch = clean_src[k]
            if ch == "(":
                depth_p += 1
            elif ch == ")":
                if depth_p == 0:
                    break
                depth_p -= 1
            elif ch == "[":
                depth_b += 1
            elif ch == "]":
                depth_b = max(0, depth_b - 1)
            elif ch == "{":
                depth_c += 1
            elif ch == "}":
                if depth_c == 0:
                    break
                depth_c -= 1
            elif depth_p == 0 and depth_b == 0 and depth_c == 0:
                if ch == ";":
                    break
                if ch == ",":
                    chunks.append(clean_src[chunk_start:k])
                    chunk_start = k + 1
            k += 1
        chunks.append(clean_src[chunk_start:k])
        for idx, chunk in enumerate(chunks):
            c = chunk.lstrip(" \t\r\n*&")
            if not c:
                continue
            if idx > 0 and _MSL_PARAM_TYPE_START_RE.match(c):
                # Parameter list moved on to a different typed parameter (e.g. `, half2 hv`).
                break
            vm = re.match(r"([A-Za-z_]\w*)", c)
            if vm is not None:
                out.add(vm.group(1))
    return out


def _find_msl_half_hadd_overflows(clean_src: str) -> list[tuple[int, str]]:
    """Detect `float(h.x + h.y)` horizontal sums that add `half` lanes before widening to FP32."""
    non_half_vars = _extract_non_half_vec_vars(clean_src)

    hits: list[tuple[int, str]] = []
    seen_lines: set[int] = set()
    for m in _MSL_FLOAT_CAST_RE.finditer(clean_src):
        res = _extract_balanced_parens(clean_src, m.end() - 1)
        if res is None:
            continue
        inner, _ = res
        if "." not in inner or ("+" not in inner and "-" not in inner):
            continue
        stripped = _strip_inner_float_casts(inner)
        hm = _MSL_VEC_LANE_HADD_RE.search(stripped)
        if hm is None:
            continue
        v1, v2 = hm.group(1), hm.group(2)
        if v1 in non_half_vars and v2 in non_half_vars:
            continue
        rel_line = clean_src.count("\n", 0, m.start())
        if rel_line not in seen_lines:
            seen_lines.add(rel_line)
            hits.append(
                (
                    rel_line,
                    f"Horizontal vector sum `{hm.group(0)}` is evaluated in `half` before widening to `float` (overflows FP16 at >65504); pre-widen each lane (`float({v1}.x) + float({v2}.y)`).",
                )
            )
    return hits


def _find_msl_inactive_lane_zero_mul(clean_src: str) -> list[tuple[int, str]]:
    """Detect inactive-lane zero-mask multiplies (`* g_mask` / `* float(g_valid)`) causing `Inf * 0 -> NaN`."""
    hits: list[tuple[int, str]] = []
    seen_lines: set[int] = set()

    for m in _MSL_INACTIVE_MASK_MUL_RE.finditer(clean_src):
        rel_line = clean_src.count("\n", 0, m.start())
        if rel_line not in seen_lines:
            seen_lines.add(rel_line)
            hits.append(
                (
                    rel_line,
                    f"Inactive-lane zero-mask multiplication `{m.group(0).strip()}` triggers IEEE-754 `Inf * 0.0f -> NaN` on trailing-K / clamped lanes; use unmasked scale loads with an `if (g_valid)` / `if (col_valid)` guard instead.",
                )
            )

    mask_vars = {dm.group(1) for dm in _MSL_INACTIVE_MASK_VAR_DEF_RE.finditer(clean_src)}
    for mv in sorted(mask_vars):
        esc = re.escape(mv)
        pat = re.compile(rf"(?:[\w)\]]\s*\*=?\s*\b{esc}\b|\b{esc}\b\s*\*\s*[\w(])")
        for m in pat.finditer(clean_src):
            rel_line = clean_src.count("\n", 0, m.start())
            if rel_line not in seen_lines:
                seen_lines.add(rel_line)
                hits.append(
                    (
                        rel_line,
                        f"Inactive-lane float mask `{mv}` multiplied in `{m.group(0).strip()}` triggers `Inf * 0.0f -> NaN` on clamped lanes; guard accumulation with `if (g_valid)` / `if (col_valid)` instead.",
                    )
                )
    return hits


def _find_msl_fp16_viterbi_state0_shift(clean_src: str) -> list[tuple[int, str]]:
    """Detect FP16 Viterbi DP kernels anchoring cost shifts to state 0 (`a_buf[...][0]`) instead of global `simd_min`."""
    hits: list[tuple[int, str]] = []
    seen_lines: set[int] = set()

    half_bufs = {m.group(1) for m in _MSL_TG_HALF_BUF_DECL_RE.finditer(clean_src)}
    float_bufs = {m.group(1) for m in _MSL_TG_FLOAT_BUF_DECL_RE.finditer(clean_src)}
    opt_float_open = r"(?:(?:static_cast\s*<\s*float\s*>|\(\s*float\s*\)|\bfloat)\s*\(\s*)?"

    for buf in sorted(half_bufs):
        esc = re.escape(buf)
        sub_re = re.compile(rf"-\s*{opt_float_open}\b{esc}\s*(?:\[[^\]]+\])?\s*\[\s*0u?\s*\]")
        for m in sub_re.finditer(clean_src):
            rel_line = clean_src.count("\n", 0, m.start())
            if rel_line not in seen_lines:
                seen_lines.add(rel_line)
                hits.append(
                    (
                        rel_line,
                        f"FP16 Viterbi buffer `{buf}` subtracts state-0 cost `{buf}[...][0]` instead of true global `simd_min` `step_min`, which pushes winning states into coarse FP16 exponents / clipping under outlier curvature.",
                    )
                )
        assign_re = re.compile(
            rf"\b(?:float|half)\s+([A-Za-z_]\w*)\s*=\s*{opt_float_open}\b{esc}\s*(?:\[[^\]]+\])?\s*\[\s*0u?\s*\]"
        )
        for m in assign_re.finditer(clean_src):
            vname = m.group(1)
            vlow = vname.lower()
            used_as_sub = bool(re.search(rf"-\s*\b{re.escape(vname)}\b", clean_src))
            is_shift_name = any(tok in vlow for tok in ("shift", "base", "anchor", "ref", "off", "min"))
            if used_as_sub or is_shift_name:
                rel_line = clean_src.count("\n", 0, m.start())
                if rel_line not in seen_lines:
                    seen_lines.add(rel_line)
                    hits.append(
                        (
                            rel_line,
                            f"FP16 Viterbi buffer `{buf}` anchors `{vname}` to state 0 (`{buf}[...][0]`) instead of global `simd_min` `step_min`; compute per-step global minimum via `simd_min`.",
                        )
                    )

    if "a_buf" not in float_bufs:
        for m in _MSL_A_BUF_STATE0_SHIFT_FRAG_RE.finditer(clean_src):
            rel_line = clean_src.count("\n", 0, m.start())
            if rel_line not in seen_lines:
                seen_lines.add(rel_line)
                hits.append(
                    (
                        rel_line,
                        "FP16 Viterbi DP anchors shift to `float(a_buf[...][0])` instead of true global `simd_min` `step_min`; replace state-0 subtraction with per-step global `simd_min`.",
                    )
                )
    return hits


# Signed 32-bit MSL pointer-offset wrap patterns (`fs-ummu`, Blaze `TV-ADDR-WIDTH`)
_MSL_CPP_HOST_RE = re.compile(
    r"(?:\bstd::|#include\s*<(?:vector|cstdio|cmath|cstring|cstdint|algorithm|arm_neon\.h|immintrin\.h)>|\bextern\s+\"C\"|\bint\s+main\s*\()"
)
_MSL_INDEX_CTX_RE = re.compile(
    r"(?:\bthread_position_in_grid|\bthreadgroup_position_in_grid|\bthread_position_in_threadgroup"
    r"|\bthread_index_in_simdgroup|\bsimdgroup_index_in_threadgroup|\bthread_index_in_threadgroup"
    r"|\bthreadgroup_barrier|\bthreadgroup\s+|\bdevice\s+|\bconstant\s+|\bsimd_shuffle|\bsimd_sum|\bsimd_max"
    r"|\bget_multidimensional_index|\bcooperative_tensor|\bmatmul2d|\bdextents\s*<|\bkernel\s+void\b)"
)
_MSL_WIDE_TYPE_RE = re.compile(r"\b(?:size_t|ulong|uint64_t|int64_t|long|ptrdiff_t)\b")
_MSL_SIGNED_INT32_DECL_RE = re.compile(r"\b(?:(?:const|constant)\s+)?(?:int|int32_t)\s+")
_MSL_CONSTEXPR_INT32_DECL_RE = re.compile(r"\bconstexpr\s+(?:(?:const|constant)\s+)?(?:int|int32_t)\s+")
_MSL_UINT32_DECL_RE = re.compile(r"\b(?:(?:const|constant)\s+)?(?:uint|uint32_t)\s+")
_MSL_WIDE_DECL_RE = re.compile(
    r"\b(?:(?:const|constant)\s+)?(?:size_t|ulong|uint64_t|int64_t|long|ptrdiff_t)\s+"
)
_MSL_FLOAT_DECL_RE = re.compile(
    r"\b(?:(?:const|constant|constexpr)\s+)?(?:float|half|bfloat|bfloat16_t|double)\s+"
)
_MSL_BOOL_DECL_RE = re.compile(r"\b(?:(?:const|constant|constexpr)\s+)?bool\s+")
_MSL_FLOAT_EXPR_RE = re.compile(
    r"(?:\b(?:float|half|bfloat|bfloat16_t|double)\b|\b\d+\.\d*(?:[eE][+-]?\d+)?[fh]?|\b\d+[eE][+-]?\d+[fh]?)"
)
_MSL_LOCAL_ARR_RE = re.compile(
    r"\b(?:threadgroup|thread)\s+(?:const\s+)?[\w:]+\s*(?:\*\s*)?([A-Za-z_]\w*)\b"
    r"|\b(?:float|half|bfloat|bfloat16_t|int|uint|short|ushort|char|uchar|bool|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|uint64_t|int64_t|size_t)\d*\s+([A-Za-z_]\w*)\s*\["
)
_MSL_KNOWN_PTR_DECL_RE = re.compile(
    r"\b(?:device|constant)\s+(?:const\s+)?[\w:]+\s*\*\s*(?:const\s+)?([A-Za-z_]\w*)\b"
)
_MSL_PTR_INIT_HEAD_RE = re.compile(
    r"\b(?:(auto)\s+|(?:const\s+)?(?:device|constant)\s+(?:const\s+)?[\w:]+\s*\*\s*(?:const\s+)?)([A-Za-z_]\w*)\s*="
)
_MSL_PTR_ADD_RHS_RE = re.compile(
    r"^\s*(?:const_cast\s*<[^>]+>\s*\(\s*)?([A-Za-z_]\w*)\s*\+\s*(.+)$",
    re.DOTALL,
)
_MSL_DEREF_PTR_RE = re.compile(
    r"(?:^|[=(,;{}\?:\+\-!~]|\breturn)\s*\*\s*(?:(?:reinterpret_cast|const_cast)\s*<[^>]+>\s*)?\(?\s*([A-Za-z_]\w*)\b"
)
_MSL_DECL_BEFORE_ARR_RE = re.compile(
    r"(?:\b(?:threadgroup|thread|device|constant|const|constexpr|static|float|half|bfloat|bfloat16_t|int|uint|short|ushort|char|uchar|bool|size_t|ulong|long|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|T|InT|OutT|StT|StInT|StOutT|AccT|WeightT|ScaleT)\d*|>)\s*$"
)
_MSL_LANE_INIT_RE = re.compile(
    r"\b(?:thread_index_in_simdgroup|simdgroup_index_in_threadgroup|thread_position_in_threadgroup)\b"
    r"|\b(?:lane|tid)\s*&\s*(?:31|15|7|3)u?\b"
    r"|\b(?:tid)\s*>>\s*5u?\b"
)
_MSL_FOR_INT_RE = re.compile(
    r"\bfor\s*\(\s*(?:int|int32_t)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);\s*\1\s*<=?\s*([A-Za-z_]\w*|\d+)\s*;"
)
_MSL_SUBSCRIPT_START_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\[")
_MSL_SUBSCRIPT_SKIP_KW = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "switch",
        "return",
        "sizeof",
        "alignof",
        "decltype",
        "case",
        "threadgroup",
        "device",
        "constant",
    }
)
_MSL_IDENT_RE = re.compile(r"\b[A-Za-z_]\w*\b")
_MSL_INT_LIT_RE = re.compile(r"^\(?([+-]?(?:0[xX][0-9a-fA-F]+|\d+))[uUlL]*\)?$")
_MSL_WIDE_CAST_SUFFIX_RE = re.compile(
    r"\b(?:size_t|ulong|uint64_t|int64_t|long|ptrdiff_t)\s*[)>]\s*$"
)
_MSL_CAST_TYPE_KW = frozenset(
    {
        "int",
        "int32_t",
        "uint",
        "uint32_t",
        "short",
        "ushort",
        "char",
        "uchar",
        "float",
        "half",
        "bfloat",
        "static_cast",
        "reinterpret_cast",
        "const_cast",
        "bool",
        "true",
        "false",
    }
)


def _parse_msl_int_lit(term: str) -> int | None:
    """Parse an integer literal term (stripping simple enclosing parens and U/L suffixes)."""
    s = term.strip()
    while s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if "(" in inner or ")" in inner:
            break
        s = inner
    m = _MSL_INT_LIT_RE.match(s)
    if m is None:
        return None
    try:
        return int(m.group(1), 0)
    except ValueError:
        return None


def _find_msl_stmt_end(clean_src: str, pos: int) -> int:
    """Return end index (exclusive) of the MSL statement or brace block starting at `pos`."""
    n = len(clean_src)
    while pos < n and clean_src[pos] in " \t\r\n":
        pos += 1
    if pos >= n:
        return n
    if clean_src[pos] == "{":
        depth = 0
        k = pos
        while k < n:
            if clean_src[k] == "{":
                depth += 1
            elif clean_src[k] == "}":
                depth -= 1
                if depth == 0:
                    return k + 1
            k += 1
        return n
    if clean_src.startswith("#pragma", pos):
        nl = clean_src.find("\n", pos)
        if nl != -1:
            return _find_msl_stmt_end(clean_src, nl + 1)
    for kw in ("for", "if", "while"):
        kw_end = pos + len(kw)
        if clean_src.startswith(kw, pos) and kw_end < n and not (clean_src[kw_end].isalnum() or clean_src[kw_end] == "_"):
            p = kw_end
            while p < n and clean_src[p] in " \t\r\n":
                p += 1
            if p < n and clean_src[p] == "(":
                res = _extract_balanced_parens(clean_src, p)
                if res is not None:
                    return _find_msl_stmt_end(clean_src, res[1] + 1)
    semi = clean_src.find(";", pos)
    return (semi + 1) if semi != -1 else n


def _extract_msl_scalar_decls(
    clean_src: str,
    type_re: re.Pattern[str],
    *,
    exclude_constexpr: bool = False,
    exclude_int_modifiers: bool = False,
) -> list[tuple[int, str, str]]:
    """Return `[(decl_pos, var_name, init_expr), ...]` for MSL scalar declarations matching `type_re`."""
    out: list[tuple[int, str, str]] = []
    n = len(clean_src)
    for m in type_re.finditer(clean_src):
        pre = clean_src[max(0, m.start() - 16) : m.start()]
        if exclude_int_modifiers and re.search(r"\b(?:unsigned|signed|long|short)\s+$", pre):
            continue
        if exclude_constexpr and re.search(r"\bconstexpr\s+$", pre):
            continue
        pre64 = clean_src[max(0, m.start() - 64) : m.start()]
        if re.search(r"\btemplate\s*<[^>;{}]*$", pre64):
            continue
        pos = m.end()
        while pos < n and clean_src[pos] in " \t\r\n":
            pos += 1
        if pos >= n or clean_src[pos] in "*&":
            continue
        if not (clean_src[pos].isalpha() or clean_src[pos] == "_"):
            continue
        dp = db = dc = 0
        chunks: list[tuple[int, str]] = []
        chunk_start = pos
        k = pos
        while k < n:
            ch = clean_src[k]
            if ch == "(":
                dp += 1
            elif ch == ")":
                if dp == 0:
                    break
                dp -= 1
            elif ch == "[":
                db += 1
            elif ch == "]":
                db = max(0, db - 1)
            elif ch == "{":
                dc += 1
            elif ch == "}":
                if dc == 0:
                    break
                dc -= 1
            elif dp == 0 and db == 0 and dc == 0:
                if ch == ";":
                    break
                if ch == ",":
                    chunks.append((chunk_start, clean_src[chunk_start:k]))
                    chunk_start = k + 1
            k += 1
        chunks.append((chunk_start, clean_src[chunk_start:k]))
        for idx, (cpos, ch_s) in enumerate(chunks):
            c = ch_s.lstrip(" \t\r\n")
            if not c or c[0] in "*&":
                continue
            if idx > 0 and _MSL_PARAM_TYPE_START_RE.match(c):
                break
            vm = re.match(r"([A-Za-z_]\w*)", c)
            if vm is None:
                continue
            vname = vm.group(1)
            rest = c[vm.end() :].lstrip()
            if rest.startswith(("(", "[")):
                continue
            init_expr = rest[1:].strip() if rest.startswith("=") else ""
            out.append((cpos, vname, init_expr))
    return out


def _extract_mul_operand_left(expr: str, star_idx: int) -> tuple[str, int]:
    """Scan backward from `*` at `star_idx` to extract the immediate multiplicative LHS and its start index."""
    j = star_idx - 1
    while j >= 0 and expr[j] in " \t\r\n":
        j -= 1
    if j < 0:
        return "", star_idx
    end = j + 1
    if expr[j] == ")":
        depth = 0
        while j >= 0:
            if expr[j] == ")":
                depth += 1
            elif expr[j] == "(":
                depth -= 1
                if depth == 0:
                    break
            j -= 1
        if j < 0:
            return "", star_idx
        p = j - 1
        while p >= 0 and expr[p] in " \t":
            p -= 1
        # Include C++ template cast prefix e.g. `static_cast<size_t>(x)`
        if p >= 0 and expr[p] == ">":
            ad = 0
            q = p
            while q >= 0:
                if expr[q] == ">":
                    ad += 1
                elif expr[q] == "<":
                    ad -= 1
                    if ad == 0:
                        break
                q -= 1
            if q >= 0:
                w = q - 1
                while w >= 0 and expr[w] in " \t":
                    w -= 1
                if w >= 0 and (expr[w].isalnum() or expr[w] == "_"):
                    while w >= 0 and (expr[w].isalnum() or expr[w] == "_"):
                        w -= 1
                    return expr[w + 1 : end], w + 1
        # Include function-style cast prefix e.g. `size_t(...)`, `int(...)`
        if p >= 0 and (expr[p].isalnum() or expr[p] == "_"):
            w = p
            while w >= 0 and (expr[w].isalnum() or expr[w] == "_"):
                w -= 1
            return expr[w + 1 : end], w + 1
        return expr[j:end], j
    if expr[j] == "]":
        depth = 0
        while j >= 0:
            if expr[j] == "]":
                depth += 1
            elif expr[j] == "[":
                depth -= 1
                if depth == 0:
                    break
            j -= 1
        if j < 0:
            return "", star_idx
        p = j - 1
        while p >= 0 and expr[p] in " \t":
            p -= 1
        while p >= 0 and (expr[p].isalnum() or expr[p] in "_."):
            p -= 1
        return expr[p + 1 : end], p + 1
    while j >= 0 and (expr[j].isalnum() or expr[j] in "_."):
        j -= 1
    return expr[j + 1 : end], j + 1


def _extract_mul_operand_right(expr: str, star_idx: int) -> tuple[str, int]:
    """Scan forward from `*` at `star_idx` to extract the immediate multiplicative RHS and its end index."""
    n = len(expr)
    j = star_idx + 1
    while j < n and expr[j] in " \t\r\n":
        j += 1
    if j >= n:
        return "", star_idx + 1
    start = j
    # Optional C-style cast prefix `(size_t)x` / `(int)x`
    if expr[j] == "(":
        res = _extract_balanced_parens(expr, j)
        if res is None:
            return "", star_idx + 1
        inner, close_idx = res
        k = close_idx + 1
        while k < n and expr[k] in " \t":
            k += 1
        if k < n and (expr[k].isalnum() or expr[k] == "_" or expr[k] == "(") and re.fullmatch(
            r"[A-Za-z_][\w\s:*]*", inner.strip()
        ):
            if expr[k] == "(":
                res2 = _extract_balanced_parens(expr, k)
                if res2 is not None:
                    return expr[start : res2[1] + 1], res2[1] + 1
            else:
                e = k
                while e < n and (expr[e].isalnum() or expr[e] in "_."):
                    e += 1
                if e < n and expr[e] == "[":
                    db = 0
                    while e < n:
                        if expr[e] == "[":
                            db += 1
                        elif expr[e] == "]":
                            db -= 1
                            if db == 0:
                                e += 1
                                break
                        e += 1
                elif e < n and expr[e] == "(":
                    res2 = _extract_balanced_parens(expr, e)
                    if res2 is not None:
                        e = res2[1] + 1
                return expr[start:e], e
        return expr[start : close_idx + 1], close_idx + 1
    e = j
    while e < n and (expr[e].isalnum() or expr[e] in "_."):
        e += 1
    # C++ template cast `static_cast<size_t>(x)`
    k = e
    while k < n and expr[k] in " \t":
        k += 1
    if k < n and expr[k] == "<":
        ad = 0
        q = k
        while q < n:
            if expr[q] == "<":
                ad += 1
            elif expr[q] == ">":
                ad -= 1
                if ad == 0:
                    break
            q += 1
        if q < n and expr[q] == ">":
            p = q + 1
            while p < n and expr[p] in " \t":
                p += 1
            if p < n and expr[p] == "(":
                res = _extract_balanced_parens(expr, p)
                if res is not None:
                    return expr[start : res[1] + 1], res[1] + 1
    # Function-style cast or call `size_t(x)` / `int(x)`
    if e < n and expr[e] == "(":
        res = _extract_balanced_parens(expr, e)
        if res is not None:
            return expr[start : res[1] + 1], res[1] + 1
    # Subscript operand `B_shape[0]`
    if e < n and expr[e] == "[":
        db = 0
        while e < n:
            if expr[e] == "[":
                db += 1
            elif expr[e] == "]":
                db -= 1
                if db == 0:
                    e += 1
                    break
            e += 1
    return expr[start:e], e


def _extract_mul_chain_prefix(expr: str, end_pos: int) -> str:
    """Scan backward at paren/bracket depth 0 to the start of the enclosing multiplicative term."""
    dp = db = 0
    k = end_pos - 1
    while k >= 0:
        ch = expr[k]
        if ch == ")":
            dp += 1
        elif ch == "(":
            if dp == 0:
                break
            dp -= 1
        elif ch == "]":
            db += 1
        elif ch == "[":
            if db == 0:
                break
            db -= 1
        elif dp == 0 and db == 0 and ch in "+-,?:=;":
            break
        k -= 1
    return expr[k + 1 : end_pos]


def _iter_balanced_subscripts(clean_src: str) -> Iterable[tuple[int, str, str]]:
    """Yield `(start_pos, arr_name, inner_expr)` for every non-declaration subscript `arr[inner_expr]`."""
    n = len(clean_src)
    for m in _MSL_SUBSCRIPT_START_RE.finditer(clean_src):
        arr = m.group(1)
        if arr in _MSL_SUBSCRIPT_SKIP_KW:
            continue
        br = m.end() - 1
        if br + 1 < n and clean_src[br + 1] == "[":
            continue
        pre = clean_src[max(0, m.start() - 32) : m.start()]
        if _MSL_DECL_BEFORE_ARR_RE.search(pre):
            continue
        depth = 0
        k = br
        closed = -1
        while k < n:
            ch = clean_src[k]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    closed = k
                    break
            elif ch == ";":
                break
            k += 1
        if closed != -1:
            yield m.start(), arr, clean_src[br + 1 : closed]


def _find_msl_int32_index_wraps(clean_src: str) -> list[tuple[int, str]]:
    """Detect signed 32-bit `int`/`int32_t` multiplicative pointer offsets without 64-bit widening (`TV-ADDR-WIDTH`)."""
    if _MSL_CPP_HOST_RE.search(clean_src) or not _MSL_INDEX_CTX_RE.search(clean_src):
        return []
    int_decl_list = _extract_msl_scalar_decls(
        clean_src, _MSL_SIGNED_INT32_DECL_RE, exclude_constexpr=True, exclude_int_modifiers=True
    )
    if not int_decl_list:
        return []

    constexpr_decls = {
        vn: vi
        for _, vn, vi in _extract_msl_scalar_decls(
            clean_src, _MSL_CONSTEXPR_INT32_DECL_RE, exclude_int_modifiers=True
        )
    }
    uint_decl_list = _extract_msl_scalar_decls(clean_src, _MSL_UINT32_DECL_RE)
    uint_vars = {vn for _, vn, _ in uint_decl_list}
    wide_vars = {vn for _, vn, _ in _extract_msl_scalar_decls(clean_src, _MSL_WIDE_DECL_RE)}
    float_vars = {vn for _, vn, _ in _extract_msl_scalar_decls(clean_src, _MSL_FLOAT_DECL_RE)}
    bool_vars = {vn for _, vn, _ in _extract_msl_scalar_decls(clean_src, _MSL_BOOL_DECL_RE)}

    local_arrays: set[str] = set()
    for lm in _MSL_LOCAL_ARR_RE.finditer(clean_src):
        local_arrays.add(lm.group(1) or lm.group(2))

    known_ptrs = set(_MSL_KNOWN_PTR_DECL_RE.findall(clean_src))
    subscripts = list(_iter_balanced_subscripts(clean_src))
    subscripted_vars = {arr for _, arr, _ in subscripts}
    deref_vars = set(_MSL_DEREF_PTR_RE.findall(clean_src))
    ptr_used_vars = subscripted_vars | deref_vars

    small_consts: set[str] = set()
    for cn, cinit in constexpr_decls.items():
        lit = _parse_msl_int_lit(cinit)
        if lit is not None and 0 <= lit <= 64:
            small_consts.add(cn)
        elif re.fullmatch(r"[A-Za-z_]\w*\s*/\s*(?:8|16|32|64)", cinit):
            small_consts.add(cn)
    # Recognize compile-time `static_assert` upper bounds (`X <= 64`, `X == 8 || X == 16 || X == 32`).
    for sam in re.finditer(r"\bstatic_assert\s*\(", clean_src):
        res = _extract_balanced_parens(clean_src, sam.end() - 1)
        if res is None:
            continue
        cond = res[0].split(",", 1)[0].strip()
        if "||" in cond and "&&" not in cond:
            eq_matches = [
                re.fullmatch(r"\(?\s*([A-Za-z_]\w*)\s*==\s*(\d+)\s*\)?", part.strip())
                for part in cond.split("||")
            ]
            if eq_matches and all(m is not None for m in eq_matches):
                names = {m.group(1) for m in eq_matches if m is not None}
                vals = [int(m.group(2)) for m in eq_matches if m is not None]
                if len(names) == 1 and all(0 <= v <= 64 for v in vals):
                    small_consts.update(names)
        else:
            for part in cond.split("&&"):
                bm = re.fullmatch(r"\(?\s*([A-Za-z_]\w*)\s*(<=?)\s*(\d+)\s*\)?", part.strip())
                if bm is not None and int(bm.group(3)) <= 64:
                    small_consts.add(bm.group(1))

    small_vars: set[str] = {
        "lane",
        "lane_id",
        "lane_in_row",
        "lane_in_sg",
        "sg",
        "sg_id",
        "simd_id",
        "sub",
        "sub2",
        "tap",
    }
    for _, vn, vinit in int_decl_list + uint_decl_list:
        if _MSL_LANE_INIT_RE.search(vinit):
            small_vars.add(vn)

    # Span-scoped small `for` loops (bound <= 64, bound in small_consts, or preceded by `#pragma unroll`).
    # Scoping prevents a small inner loop `for (int r = 0; r < 4; ++r)` from poisoning an outer dynamic `int r`.
    small_for_spans: list[tuple[int, int, str]] = []
    small_for_hdr_spans: list[tuple[int, int, str]] = []
    for fm in _MSL_FOR_INT_RE.finditer(clean_src):
        v, bound = fm.group(1), fm.group(3)
        pre_lines = clean_src[max(0, fm.start() - 80) : fm.start()].rstrip()
        has_unroll = bool(re.search(r"#pragma\s+unroll(?:\s*\(\s*\d+\s*\))?\s*$", pre_lines))
        is_small_bound = (bound.isdigit() and int(bound) <= 64) or (bound in small_consts) or has_unroll
        if not is_small_bound:
            continue
        lp = clean_src.find("(", fm.start())
        res = _extract_balanced_parens(clean_src, lp)
        if res is None:
            continue
        hdr_end = res[1] + 1
        body_end = _find_msl_stmt_end(clean_src, hdr_end)
        small_for_spans.append((fm.start(), body_end, v))
        small_for_hdr_spans.append((fm.start(), hdr_end, v))

    def _local_small_at(pos: int) -> set[str]:
        loc = set(small_vars)
        for s, e, v in small_for_spans:
            if s <= pos < e:
                loc.add(v)
        return loc

    non_small_int_decls: list[tuple[int, str, str]] = []
    derived_small_spans: list[tuple[int, int, str]] = []
    for dpos, vn, vinit in int_decl_list:
        if any(s <= dpos < e and v == vn for s, e, v in small_for_hdr_spans):
            continue
        loc_small = _local_small_at(dpos)
        if vn in loc_small:
            continue
        # Propagate bounded smallness for locals computed purely from small vars/consts & small literals <= 64.
        if vinit:
            ids = set(_MSL_IDENT_RE.findall(vinit)) - _MSL_CAST_TYPE_KW
            nums = [int(x, 0) for x in re.findall(r"\b(?:0[xX][0-9a-fA-F]+|\d+)\b", vinit)]
            if ids and ids <= (loc_small | small_consts) and all(x <= 64 for x in nums):
                enclosing = [(s, e) for s, e, _ in small_for_spans if s <= dpos < e]
                if enclosing:
                    s, e = min(enclosing, key=lambda se: se[1] - se[0])
                    derived_small_spans.append((s, e, vn))
                else:
                    small_vars.add(vn)
                continue
        non_small_int_decls.append((dpos, vn, vinit))
    small_for_spans.extend(derived_small_spans)

    dynamic_int_vars_all = {vn for _, vn, _ in non_small_int_decls}
    if not dynamic_int_vars_all:
        return []

    all_scalar_vars = (
        {vn for _, vn, _ in int_decl_list}
        | set(constexpr_decls.keys())
        | uint_vars
        | wide_vars
        | float_vars
        | bool_vars
        | small_vars
    )

    def _has_wide_in_term(term: str) -> bool:
        if _MSL_WIDE_TYPE_RE.search(term):
            return True
        for tok in _MSL_IDENT_RE.findall(term):
            if tok in wide_vars:
                return True
        return False

    def _check_mul_expr(
        expr: str,
        pos_in_src: int,
        *,
        skip_subtracted: bool = False,
        min_lit: int = 16,
    ) -> str | None:
        if "*" not in expr:
            return None
        loc_small = _local_small_at(pos_in_src)
        loc_dyn = dynamic_int_vars_all - loc_small
        pos = 0
        while True:
            star = expr.find("*", pos)
            if star == -1:
                return None
            pos = star + 1
            lhs, lhs_start = _extract_mul_operand_left(expr, star)
            rhs, rhs_end = _extract_mul_operand_right(expr, star)
            if not lhs or not rhs:
                continue
            pre = expr[:lhs_start].rstrip()
            if skip_subtracted and pre.endswith("-"):
                # Remainder idiom `idx - q * N` is bounded by `idx`, not an expanding stride offset
                continue
            if _MSL_WIDE_CAST_SUFFIX_RE.search(pre):
                continue
            if _has_wide_in_term(lhs) or _has_wide_in_term(rhs):
                continue
            # Check earlier factor in chained product `(size_t(x) + 1) * y * z` at depth 0
            if pre.endswith("*"):
                chain_pre = _extract_mul_chain_prefix(expr, lhs_start)
                if _has_wide_in_term(chain_pre):
                    continue
            # Ignore floating-point multiplications (`i * scale`, `n * 0.5f`)
            if _MSL_FLOAT_EXPR_RE.search(lhs) or _MSL_FLOAT_EXPR_RE.search(rhs):
                continue
            lhs_ids = set(_MSL_IDENT_RE.findall(lhs)) - _MSL_CAST_TYPE_KW
            rhs_ids = set(_MSL_IDENT_RE.findall(rhs)) - _MSL_CAST_TYPE_KW
            if (lhs_ids & float_vars) or (rhs_ids & float_vars):
                continue
            lhs_lit = _parse_msl_int_lit(lhs) if not lhs_ids else None
            rhs_lit = _parse_msl_int_lit(rhs) if not rhs_ids else None
            if not lhs_ids and (lhs_lit is None or abs(lhs_lit) < min_lit):
                continue
            if not rhs_ids and (rhs_lit is None or abs(rhs_lit) < min_lit):
                continue
            if not lhs_ids and not rhs_ids:
                continue
            if lhs_ids and lhs_ids <= (small_consts | loc_small):
                continue
            if rhs_ids and rhs_ids <= (small_consts | loc_small):
                continue
            if not ((lhs_ids & loc_dyn) or (rhs_ids & loc_dyn)):
                continue
            if (lhs_ids & uint_vars) or (rhs_ids & uint_vars):
                continue
            return expr[lhs_start:rhs_end].strip()

    # Collect signed int32 offset temporaries `int off = r * N + c;` (excluding subtraction remainders)
    bad_off_vars: dict[str, str] = {}
    for dpos, vn, vinit in non_small_int_decls:
        if not vinit or "*" not in vinit:
            continue
        bad = _check_mul_expr(vinit, dpos, skip_subtracted=True, min_lit=16)
        if bad is not None:
            bad_off_vars[vn] = bad

    # Linear-time scan of pointer declarations (`auto p = buf + ...;`, `device T *p = buf + ...;`)
    ptr_add_stmts: list[tuple[int, str, str]] = []
    for pm in _MSL_PTR_INIT_HEAD_RE.finditer(clean_src):
        is_auto = pm.group(1) is not None
        pname = pm.group(2)
        semi = clean_src.find(";", pm.end())
        if semi == -1:
            continue
        rhs = clean_src[pm.end() : semi]
        if "+" not in rhs:
            continue
        am = _MSL_PTR_ADD_RHS_RE.match(rhs)
        if am is None:
            continue
        base, offset_expr = am.group(1), am.group(2).strip()
        if is_auto:
            if base in all_scalar_vars:
                continue
            if pname not in ptr_used_vars and base not in known_ptrs and base not in subscripted_vars:
                continue
        ptr_add_stmts.append((pm.start(), base, offset_expr))

    hits: list[tuple[int, str]] = []
    seen_lines: set[int] = set()

    # 1. Balanced-bracket scan over array/pointer subscripts `buf[expr]`
    for spos, arr, expr in subscripts:
        if arr in local_arrays:
            continue
        bad = _check_mul_expr(expr, spos)
        if bad is not None:
            rel = clean_src.count("\n", 0, spos)
            if rel not in seen_lines:
                seen_lines.add(rel)
                hits.append(
                    (
                        rel,
                        f"Signed 32-bit pointer offset `{arr}[{expr.strip()}]` computes `{bad}` in `int32` and wraps/UBs above 2^31 elements; widen index arithmetic to `size_t` / `uint64_t` / `ulong`.",
                    )
                )
            continue
        if bad_off_vars:
            for tok in _MSL_IDENT_RE.findall(expr):
                if tok in bad_off_vars:
                    rel = clean_src.count("\n", 0, spos)
                    if rel not in seen_lines:
                        seen_lines.add(rel)
                        hits.append(
                            (
                                rel,
                                f"Signed 32-bit offset variable `{tok}` (from `{bad_off_vars[tok]}`) indexes `{arr}[{expr.strip()}]` and wraps above 2^31 elements; widen offset computation to `size_t` / `uint64_t` / `ulong`.",
                            )
                        )
                    break

    # 2. Pointer declaration offset `auto p = buf + r * N;` / `device T *p = buf + off;`
    for pos_start, arr, rhs_expr in ptr_add_stmts:
        if arr in local_arrays:
            continue
        bad = _check_mul_expr(rhs_expr, pos_start)
        if bad is not None:
            rel = clean_src.count("\n", 0, pos_start)
            if rel not in seen_lines:
                seen_lines.add(rel)
                hits.append(
                    (
                        rel,
                        f"Signed 32-bit pointer arithmetic `{arr} + {rhs_expr}` computes `{bad}` in `int32` and wraps above 2^31 elements; widen pointer offset to `size_t` / `uint64_t` / `ulong`.",
                    )
                )
            continue
        if bad_off_vars:
            for tok in _MSL_IDENT_RE.findall(rhs_expr):
                if tok in bad_off_vars:
                    rel = clean_src.count("\n", 0, pos_start)
                    if rel not in seen_lines:
                        seen_lines.add(rel)
                        hits.append(
                            (
                                rel,
                                f"Signed 32-bit offset variable `{tok}` (from `{bad_off_vars[tok]}`) offsets pointer `{arr} + {rhs_expr}` and wraps above 2^31 elements; widen offset computation to `size_t` / `uint64_t` / `ulong`.",
                            )
                        )
                    break

    return hits


def _flatten_mult_factors(node: ast.AST) -> list[ast.AST]:
    """Flatten nested `a * b * c` binary multiplications into a list of multiplicative factors."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _flatten_mult_factors(node.left) + _flatten_mult_factors(node.right)
    return [node]


def _strip_reshape_or_subscript(node: ast.AST) -> ast.AST:
    cur = node
    while True:
        if isinstance(cur, ast.Subscript):
            cur = cur.value
            continue
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and cur.func.attr in ("reshape", "astype", "squeeze"):
            cur = cur.func.value
            continue
        return cur


def _is_curvature_var_expr(node: ast.AST | None) -> bool:
    if node is None:
        return False
    base = _strip_reshape_or_subscript(node)
    if isinstance(base, ast.Name):
        return bool(_CURVATURE_VAR_RE.match(base.id))
    return False


def _extract_sum_inner(node: ast.AST | None) -> ast.AST | None:
    """Return the summed expression if `node` is `mx.sum(x, ...)` / `np.sum(x, ...)` / `x.sum(...)`."""
    if not isinstance(node, ast.Call):
        return None
    chain = _attr_chain(node.func)
    if chain in ("mx.sum", "np.sum", "torch.sum"):
        return _kw_arg(node, "a", 0) or _kw_arg(node, "x", 0) or (node.args[0] if node.args else None)
    if isinstance(node.func, ast.Attribute) and node.func.attr == "sum":
        return node.func.value
    return None


def _is_residual_expr(node: ast.AST | None) -> bool:
    """Return True if `node` is a difference/residual expression like `(w - w_hat)` or `abs(w - w_hat)`."""
    if node is None:
        return False
    base = _strip_reshape_or_subscript(node)
    if isinstance(base, ast.BinOp) and isinstance(base.op, ast.Sub):
        return True
    if isinstance(base, ast.Call) and _attr_chain(base.func) in ("mx.abs", "np.abs", "torch.abs", "abs"):
        return bool(base.args and _is_residual_expr(base.args[0]))
    return False


def _is_curv_weighted_wsq_sum(node: ast.AST | None) -> bool:
    """Return True if `node` computes `sum(om * w^2)` / `sum(om * w * w)` with curvature weight `om`.

    Rejects difference/residual bases like `(w - w_hat) ** 2` so weighted RMSE evaluation metrics do not false-trigger.
    """
    inner = _extract_sum_inner(node)
    if inner is None:
        return False
    factors = _flatten_mult_factors(inner)
    if len(factors) < 2:
        return False
    has_curv = False
    has_w_sq = False
    non_curv_dumps: list[str] = []
    for fac in factors:
        if _is_curvature_var_expr(fac):
            has_curv = True
            continue
        if isinstance(fac, ast.BinOp) and isinstance(fac.op, ast.Pow):
            if (
                isinstance(fac.right, ast.Constant)
                and fac.right.value in (2, 2.0)
                and not _is_curvature_var_expr(fac.left)
                and not _is_residual_expr(fac.left)
            ):
                has_w_sq = True
                continue
        if isinstance(fac, ast.Call) and _attr_chain(fac.func) in ("mx.square", "np.square", "torch.square"):
            if fac.args and not _is_curvature_var_expr(fac.args[0]) and not _is_residual_expr(fac.args[0]):
                has_w_sq = True
                continue
        if not _is_residual_expr(fac):
            non_curv_dumps.append(ast.dump(fac, include_attributes=False))
    if not has_w_sq and len(non_curv_dumps) >= 2:
        seen_d: set[str] = set()
        for d in non_curv_dumps:
            if d in seen_d:
                has_w_sq = True
                break
            seen_d.add(d)
    return has_curv and has_w_sq


def _is_curv_sum_expr(node: ast.AST | None, curv_sum_vars: set[str]) -> bool:
    """Return True if `node` represents `sum(om)` (optionally wrapped in `maximum(..., eps)` / `+ eps`)."""
    if node is None:
        return False
    if isinstance(node, ast.Name):
        return node.id in curv_sum_vars or bool(_CURVATURE_SUM_VAR_RE.match(node.id))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_curv_sum_expr(node.left, curv_sum_vars) or _is_curv_sum_expr(node.right, curv_sum_vars)
    if isinstance(node, ast.Call):
        inner = _extract_sum_inner(node)
        if inner is not None and _is_curvature_var_expr(inner):
            return True
        chain = _attr_chain(node.func)
        if chain in ("mx.maximum", "np.maximum", "torch.maximum", "mx.clip", "np.clip", "max"):
            return any(_is_curv_sum_expr(a, curv_sum_vars) for a in node.args)
    return False


def _unwrap_sqrt_div(node: ast.AST | None) -> tuple[ast.AST, ast.AST] | None:
    """Extract `(num, den)` from `num / den`, `num / den + eps`, or `maximum(num / den, eps)`."""
    if node is None:
        return None
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Div):
            return node.left, node.right
        if isinstance(node.op, ast.Add):
            return _unwrap_sqrt_div(node.left) or _unwrap_sqrt_div(node.right)
    if isinstance(node, ast.Call):
        chain = _attr_chain(node.func)
        if chain in ("mx.maximum", "np.maximum", "torch.maximum", "mx.clip", "np.clip"):
            for arg in node.args:
                res = _unwrap_sqrt_div(arg)
                if res is not None:
                    return res
    return None


def _metal_const_device_ptr_bind(src_text: str, iname: str) -> tuple[bool, bool]:
    """Return `(has_reinterpret_cast, has_any_const_device_bind)` for Metal input `iname`.

    MLX promotes `<= 4 KiB` inputs (including dynamic `N=1` single-row buffers) to `constant`
    address space, causing Metal compilation to fail on both `const device T* p = iname...`
    and `reinterpret_cast<const device T*>(iname...)`.
    """
    esc = re.escape(iname)
    has_rc = bool(
        re.search(
            rf"\breinterpret_cast\s*<\s*(?:const\s+device|device\s+const)\s+[^>*]+\*\s*>\s*\(\s*{esc}\b",
            src_text,
        )
    )
    if has_rc:
        return True, True
    has_cc = bool(
        re.search(
            rf"\(\s*(?:const\s+device|device\s+const)\s+[^)*]+\*\s*\)\s*\(?\s*{esc}\b",
            src_text,
        )
    )
    if has_cc:
        return False, True
    has_init = bool(
        re.search(
            rf"\b(?:const\s+device|device\s+const)\s+[\w:]+\s*\*\s*\w+\s*=\s*(?:(?:reinterpret_cast|static_cast)\s*<[^>]+>\s*\(\s*|\([^)]+\)\s*\(?\s*)?{esc}\b",
            src_text,
        )
    )
    return False, has_init


def _is_dynamic_small_row_expr(node: ast.AST | None) -> bool:
    """Return True if `node` builds or slices a dynamic buffer that can be `<= 4 KiB` (e.g. `(1, D)`, `(N, 2)`, `x[0:1]`)."""
    if node is None:
        return False
    if isinstance(node, ast.Call):
        chain = _attr_chain(node.func)
        if chain == "mx.contiguous" and node.args:
            return _is_dynamic_small_row_expr(node.args[0])
        if chain in ("mx.ones", "mx.zeros", "mx.empty", "mx.full", "np.ones", "np.zeros", "np.empty", "np.full"):
            shape_arg = _kw_arg(node, "shape", 0)
            if isinstance(shape_arg, (ast.Tuple, ast.List)) and len(shape_arg.elts) >= 2:
                first = shape_arg.elts[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, int) and not isinstance(first.value, bool):
                    if first.value <= 4:
                        return True
                if len(shape_arg.elts) == 2:
                    last = shape_arg.elts[-1]
                    if isinstance(last, ast.Constant) and isinstance(last.value, int) and not isinstance(last.value, bool):
                        if last.value <= 2:
                            return True
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("astype", "reshape"):
            return _is_dynamic_small_row_expr(node.func.value)
        return False
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        sl = node.slice
        lo = sl.lower
        hi = sl.upper
        if (
            (lo is None or (isinstance(lo, ast.Constant) and isinstance(lo.value, int) and not isinstance(lo.value, bool)))
            and isinstance(hi, ast.Constant)
            and isinstance(hi.value, int)
            and not isinstance(hi.value, bool)
        ):
            lo_val = 0 if lo is None else int(lo.value)
            if 0 < (int(hi.value) - lo_val) <= 4:
                return True
        if (
            isinstance(lo, ast.Name)
            and isinstance(hi, ast.BinOp)
            and isinstance(hi.op, ast.Add)
            and isinstance(hi.left, ast.Name)
            and hi.left.id == lo.id
            and isinstance(hi.right, ast.Constant)
            and isinstance(hi.right.value, int)
            and not isinstance(hi.right.value, bool)
            and 0 < int(hi.right.value) <= 4
        ):
            return True
    return False


def _is_const_qualified_ptr(src_text: str, device_pos: int, match_text: str) -> bool:
    """Return True only for genuinely read-only `const device T*` / `device const T*`.

    `const_cast<device float*>(...)` strips `const` and MUST NOT be ignored.
    """
    prefix = src_text[max(0, device_pos - 24) : device_pos]
    if re.search(r"\bconst_cast\s*<\s*$", prefix):
        return False
    if re.search(r"\bconst\s+$", prefix):
        return True
    if re.search(r"\bdevice\s+const\s+", match_text):
        return True
    return False


def _is_const_qualified_tensor(match_text: str) -> bool:
    """Return True when a Metal 4 `tensor<...>` declaration is explicitly const-qualified."""
    return bool(re.search(r"<\s*const\s+device\b|\bdevice\s+const\b", match_text))


@dataclass(frozen=True)
class GuardFinding:
    rule_id: str
    severity: Severity
    file: str
    line: int
    symbol: str
    message: str

    def format(self) -> str:
        return f"[{self.severity.upper()}] {self.rule_id} {self.file}:{self.line} ({self.symbol}): {self.message}"


@dataclass
class GuardReport:
    findings: list[GuardFinding] = field(default_factory=list)

    @property
    def errors(self) -> list[GuardFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[GuardFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def extend(self, other: "GuardReport") -> None:
        self.findings.extend(other.findings)


def _attr_chain(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _mx_dtype_from_node(node: ast.AST | None, sym_dtypes: dict[str, str] | None = None) -> str | None:
    if node is None:
        return None
    chain = _attr_chain(node)
    if chain is not None:
        mapping = {
            "mx.float16": "float16",
            "mx.bfloat16": "bfloat16",
            "mx.float32": "float32",
            "mx.int8": "int8",
            "mx.int16": "int16",
            "mx.int32": "int32",
            "mx.int64": "int64",
            "mx.uint8": "uint8",
            "mx.uint16": "uint16",
            "mx.uint32": "uint32",
            "mx.uint64": "uint64",
            "mx.bool_": "bool",
            "np.float16": "float16",
            "np.float32": "float32",
            "np.int32": "int32",
            "np.int64": "int64",
            "np.bool_": "bool",
        }
        if chain in mapping:
            return mapping[chain]
        if sym_dtypes and chain in sym_dtypes:
            return sym_dtypes[chain]
        if chain.endswith(".dtype") and sym_dtypes:
            base = chain[: -len(".dtype")]
            return sym_dtypes.get(base)
    if isinstance(node, ast.Name) and sym_dtypes:
        return sym_dtypes.get(node.id)
    return None


def _kw_arg(call: ast.Call, name: str, pos_idx: int | None = None) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    if pos_idx is not None and pos_idx < len(call.args):
        return call.args[pos_idx]
    return None


def _is_explicit_cast(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "astype"


def _extract_const_str(node: ast.AST, str_consts: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in str_consts:
        return str_consts[node.id]
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            elif isinstance(val, ast.FormattedValue):
                parts.append("{expr}")
        return "".join(parts)
    return None


def _extract_str_list(
    node: ast.AST | None,
    str_consts: dict[str, str],
    list_consts: dict[str, list[str]] | None = None,
) -> list[str]:
    if node is None:
        return []
    if isinstance(node, ast.Name) and list_consts and node.id in list_consts:
        return list(list_consts[node.id])
    if isinstance(node, ast.IfExp):
        b_list = _extract_str_list(node.body, str_consts, list_consts)
        o_list = _extract_str_list(node.orelse, str_consts, list_consts)
        return o_list if len(o_list) >= len(b_list) else b_list
    if not isinstance(node, (ast.List, ast.Tuple)):
        return []
    out: list[str] = []
    for elt in node.elts:
        s = _extract_const_str(elt, str_consts)
        if s is not None:
            out.append(s)
    return out


def _extract_static_int_shape(node: ast.AST | None) -> tuple[int, ...] | None:
    """Extract a static integer shape tuple from `(16, 48)` or `mx.ones((16, 48))` / `np.zeros((...))`."""
    if node is None:
        return None
    if isinstance(node, (ast.Tuple, ast.List)):
        dims: list[int] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, int) and not isinstance(elt.value, bool):
                dims.append(int(elt.value))
            else:
                return None
        return tuple(dims)
    if isinstance(node, ast.Call):
        chain = _attr_chain(node.func)
        if chain == "mx.contiguous" and node.args:
            return _extract_static_int_shape(node.args[0])
        if chain in ("mx.ones", "mx.zeros", "mx.empty", "mx.full", "np.ones", "np.zeros", "np.empty", "np.full"):
            shape_arg = _kw_arg(node, "shape", 0)
            return _extract_static_int_shape(shape_arg)
        if chain in ("mx.array", "np.array") and node.args:
            arg0 = node.args[0]
            if isinstance(arg0, (ast.List, ast.Tuple)) and len(arg0.elts) >= 1:
                if all(not isinstance(e, (ast.List, ast.Tuple)) for e in arg0.elts):
                    return (len(arg0.elts),)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "reshape" and node.args:
            if len(node.args) == 1 and isinstance(node.args[0], (ast.Tuple, ast.List)):
                return _extract_static_int_shape(node.args[0])
            return _extract_static_int_shape(ast.Tuple(elts=list(node.args), ctx=ast.Load()))
        if isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
            return _extract_static_int_shape(node.func.value)
    return None


def _is_empty_tuple(node: ast.AST) -> bool:
    return isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 0


def _has_coreml_indicators(source: str, filename: str) -> bool:
    """Return True when a module appears to build or configure CoreML/CoreAI ANE graphs."""
    fname = Path(filename).name.lower()
    if "ane" in fname or "coreml" in fname or "coreai" in fname:
        return True
    return any(tok in source for tok in ("coremltools", "coreai", "mb.program", "mb.conv", "mb.matmul", "mb.rsqrt", "mb.clip", "mb.layer_norm", "mb.const", "mb.add", "mb.mul", "mb.maximum"))


def _decorator_mb_program_info(decorators: Sequence[ast.expr]) -> tuple[bool, bool]:
    """Inspect `@mb.program(...)` decorators; return `(is_mb_program, is_fp32_only)`."""
    for dec in decorators:
        call = dec if isinstance(dec, ast.Call) else None
        chain = _attr_chain(call.func if call is not None else dec)
        if chain != "mb.program":
            continue
        if call is None:
            return True, False
        has_fp32 = False
        has_fp16 = False
        for sub in ast.walk(call):
            if isinstance(sub, ast.Call):
                sub_chain = _attr_chain(sub.func)
                if sub_chain and sub_chain.endswith("TensorSpec"):
                    dt_node = _kw_arg(sub, "dtype")
                    dt_chain = _attr_chain(dt_node) if dt_node is not None else None
                    if dt_chain and dt_chain.endswith(".fp32"):
                        has_fp32 = True
                    elif dt_chain and (dt_chain.endswith(".fp16") or dt_chain.endswith(".bf16")):
                        has_fp16 = True
        return True, bool(has_fp32 and not has_fp16)
    return False, False


def _iter_direct_returns(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Return]:
    """Collect `ast.Return` nodes belonging directly to `fn_node`, skipping nested defs/classes."""
    returns: list[ast.Return] = []
    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Return):
            returns.append(cur)
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return returns


def _is_explicit_np_fp32_expr(node: ast.AST | None, explicit_fp32_vars: set[str] | None = None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Name) and explicit_fp32_vars and node.id in explicit_fp32_vars:
        return True
    if isinstance(node, ast.Call):
        chain = _attr_chain(node.func)
        if chain in ("np.float32", "np.float64", "torch.float32"):
            return True
        if chain == "mb.const":
            return _is_explicit_np_fp32_expr(_kw_arg(node, "val", 0), explicit_fp32_vars)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
            dt_chain = _attr_chain(_kw_arg(node, "dtype", 0))
            if dt_chain in ("np.float32", "np.float64", "mx.float32"):
                return True
        dt_kw = _kw_arg(node, "dtype")
        if dt_kw is not None:
            dt_chain = _attr_chain(dt_kw)
            if dt_chain in ("np.float32", "np.float64", "mx.float32", "torch.float32"):
                return True
    return False


def _is_explicit_np_fp16_dtype_node(node: ast.AST | None) -> bool:
    if node is None:
        return False
    chain = _attr_chain(node)
    return chain in ("np.float16", "mx.float16", "torch.float16")


def _is_tril_triu_expr(node: ast.AST | None, mil_const_vars: dict[str, str] | None = None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Name):
        if mil_const_vars and mil_const_vars.get(node.id) == "triu_tril":
            return True
        return bool(_TRIL_TRIU_VAR_RE.search(node.id))
    if isinstance(node, ast.Subscript):
        return _is_tril_triu_expr(node.value, mil_const_vars)
    if isinstance(node, ast.UnaryOp):
        return _is_tril_triu_expr(node.operand, mil_const_vars)
    if isinstance(node, ast.Call):
        chain = _attr_chain(node.func)
        if chain in ("np.triu", "np.tril", "np.eye", "torch.triu", "torch.tril", "torch.eye"):
            return True
        if chain == "mb.const":
            return _is_tril_triu_expr(_kw_arg(node, "val", 0), mil_const_vars)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("astype", "reshape", "copy"):
            return _is_tril_triu_expr(node.func.value, mil_const_vars)
        if node.args and _is_tril_triu_expr(node.args[0], mil_const_vars):
            return True
    return False


class _MlxAstChecker(ast.NodeVisitor):
    def __init__(
        self,
        *,
        filename: str,
        source: str,
        flag_bool_sdpa_as_error: bool = False,
        check_loop_hazards: bool = True,
        expected_act_dtype: str | None = None,
        check_coreml_ast: bool = False,
    ) -> None:
        self.filename = filename
        self.source = source
        self.lines = source.splitlines()
        self.flag_bool_sdpa_as_error = flag_bool_sdpa_as_error
        self.check_loop_hazards = check_loop_hazards
        self.expected_act_dtype = expected_act_dtype
        self.check_coreml_ast = check_coreml_ast
        self.findings: list[GuardFinding] = []
        self._emitted_keys: set[tuple[str, int]] = set()

        self.scope_stack: list[str] = ["<module>"]
        self.dtype_stack: list[dict[str, str]] = [{}]
        self.class_attrs_stack: list[dict[str, str]] = []
        self.zero_d_stack: list[set[str]] = [set()]
        self.noncontig_stack: list[set[str]] = [set()]
        self.list_consts_stack: list[dict[str, list[str]]] = [{}]
        self.str_consts: dict[str, str] = {}
        self.str_consts_stack: list[dict[str, str]] = [{}]
        self._dyn_small_row_stack: list[set[str]] = [set()]
        self.metal_kernels: dict[str, dict[str, Any]] = {}
        self.metal_kernel_factories: dict[str, dict[str, Any]] = {}
        self._checked_metal_defs: set[int] = set()
        self._assign_lhs_names: dict[int, list[str]] = {}
        self._skip_msl_str_ids: set[int] = set()
        self._test_fixture_vars: set[str] = set()
        self._curv_wsq_sum_stack: list[set[str]] = [set()]
        self._curv_sum_stack: list[set[str]] = [set()]
        self._in_viterbi_fn_stack: list[bool] = [bool(_VITERBI_CONTEXT_RE.search(filename))]
        self.loop_stack: list[ast.AST] = []
        self._loop_iter_src_cache: dict[int, str] = {}
        self._layer_loop_cache: dict[int, bool] = {}

        # CoreML / ANE static AST tracking stacks
        self._file_uses_coreml: bool = _has_coreml_indicators(source, filename)
        self._fp32_scope_stack: list[bool] = [False]
        self._mil_var_stack: list[set[str]] = [set()]
        self._mil_const_var_stack: list[dict[str, str]] = [{}]
        self._mil_dynamic_fn_stack: list[set[str]] = [set()]
        self._mil_const_fn_stack: list[set[str]] = [set()]
        self._mil_f16_scalar_fn_stack: list[set[str]] = [set()]
        self._float_const_stack: list[dict[str, float]] = [{}]
        self._explicit_fp32_var_stack: list[set[str]] = [set()]
        self._raw_py_float_var_stack: list[set[str]] = [set()]
        self._mil_add_eps_stack: list[dict[str, tuple[float, bool]]] = [{}]
        self._mask_overflow_var_stack: list[dict[str, float]] = [{}]
        self._shape_stack: list[dict[str, tuple[int, ...]]] = [{}]

    @property
    def _cur_symbol(self) -> str:
        return ".".join(self.scope_stack)

    @property
    def _dtypes(self) -> dict[str, str]:
        return self.dtype_stack[-1]

    @property
    def _zero_d(self) -> set[str]:
        return self.zero_d_stack[-1]

    @property
    def _noncontig(self) -> set[str]:
        return self.noncontig_stack[-1]

    @property
    def _list_consts(self) -> dict[str, list[str]]:
        return self.list_consts_stack[-1]

    def _cur_sym_dtypes(self) -> dict[str, str]:
        merged = dict(self._dtypes)
        if self.class_attrs_stack:
            merged.update(self.class_attrs_stack[-1])
        return merged

    def _cur_act_dtype(self) -> str | None:
        if self.class_attrs_stack and "self.act_dtype" in self.class_attrs_stack[-1]:
            return self.class_attrs_stack[-1]["self.act_dtype"]
        return self.expected_act_dtype

    def _line_has_ignore(self, lineno: int, tag: str) -> bool:
        if 1 <= lineno <= len(self.lines):
            txt = self.lines[lineno - 1]
            return ("guard: allow-" + tag) in txt or "guard: ignore" in txt
        return False

    def _emit(self, rule_id: str, severity: Severity, lineno: int, message: str) -> None:
        self.findings.append(
            GuardFinding(
                rule_id=rule_id,
                severity=severity,
                file=self.filename,
                line=lineno,
                symbol=self._cur_symbol,
                message=message,
            )
        )

    def _emit_coreml_once(self, rule_id: str, severity: Severity, lineno: int, message: str) -> None:
        key = (rule_id, lineno)
        if key in self._emitted_keys:
            return
        self._emitted_keys.add(key)
        self._emit(rule_id, severity, lineno, message)

    def _emit_once(self, rule_id: str, severity: Severity, lineno: int, message: str) -> None:
        key = (rule_id, lineno)
        if key in self._emitted_keys:
            return
        self._emitted_keys.add(key)
        self._emit(rule_id, severity, lineno, message)

    @property
    def _curv_wsq_sum_vars(self) -> set[str]:
        return self._curv_wsq_sum_stack[-1]

    @property
    def _curv_sum_vars(self) -> set[str]:
        return self._curv_sum_stack[-1]

    def _mark_subtree_skip_msl(self, node: ast.AST | None) -> None:
        if node is None:
            return
        for sub in ast.walk(node):
            if isinstance(sub, (ast.Constant, ast.JoinedStr)):
                self._skip_msl_str_ids.add(id(sub))

    def _mark_body_docstring(self, body: Sequence[ast.stmt]) -> None:
        if body and isinstance(body[0], ast.Expr):
            val = body[0].value
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                self._skip_msl_str_ids.add(id(val))

    def _check_msl_safety_text(self, text: str, base_lineno: int, end_lineno: int | None = None) -> None:
        """Run consolidated MSL safety rules (`fs-xh68`) on a Metal shader string or fragment."""
        if not text or _EMBEDDED_PYTHON_FIXTURE_RE.search(text):
            return
        if not _MSL_SYNTAX_HINT_RE.search(text):
            return
        clean = _strip_msl_comments(text)
        max_ln = end_lineno if (end_lineno is not None and end_lineno >= base_lineno) else None

        def _eff_line(rel: int) -> int:
            ln = base_lineno + rel
            return min(ln, max_ln) if max_ln is not None else ln

        if "simd_shuffle" in clean or "simd_broadcast" in clean:
            for rel, msg in _find_msl_divergent_simd_shuffles(clean):
                ln = _eff_line(rel)
                if not (self._line_has_ignore(ln, "simd-shuffle") or self._line_has_ignore(base_lineno, "simd-shuffle")):
                    self._emit_once("METAL_DIVERGENT_SIMD_SHUFFLE", "error", ln, msg)

        if "float" in clean and "." in clean and ("+" in clean or "-" in clean):
            for rel, msg in _find_msl_half_hadd_overflows(clean):
                ln = _eff_line(rel)
                if not (self._line_has_ignore(ln, "half-hadd") or self._line_has_ignore(base_lineno, "half-hadd")):
                    self._emit_once("METAL_HALF_HADD_OVERFLOW", "error", ln, msg)

        if "*" in clean and any(tok in clean for tok in ("mask", "valid", "gv", "1.0")):
            for rel, msg in _find_msl_inactive_lane_zero_mul(clean):
                ln = _eff_line(rel)
                if not (
                    self._line_has_ignore(ln, "inactive-lane-mul")
                    or self._line_has_ignore(base_lineno, "inactive-lane-mul")
                ):
                    self._emit_once("METAL_INACTIVE_LANE_ZERO_MUL", "error", ln, msg)

        if "a_buf" in clean or ("threadgroup" in clean and "half" in clean):
            for rel, msg in _find_msl_fp16_viterbi_state0_shift(clean):
                ln = _eff_line(rel)
                if not (
                    self._line_has_ignore(ln, "fp16-viterbi-shift")
                    or self._line_has_ignore(base_lineno, "fp16-viterbi-shift")
                ):
                    self._emit_once("METAL_FP16_VITERBI_STATE0_SHIFT", "error", ln, msg)

        if "*" in clean and ("[" in clean or "+" in clean) and ("int " in clean or "int32_t " in clean):
            for rel, msg in _find_msl_int32_index_wraps(clean):
                ln = _eff_line(rel)
                if not (
                    self._line_has_ignore(ln, "int32-index")
                    or self._line_has_ignore(base_lineno, "int32-index")
                ):
                    self._emit_once("MSL_INT32_INDEX_WRAP", "error", ln, msg)

    @property
    def _mil_vars(self) -> set[str]:
        return self._mil_var_stack[-1]

    @property
    def _mil_const_vars(self) -> dict[str, str]:
        return self._mil_const_var_stack[-1]

    @property
    def _mil_dynamic_fns(self) -> set[str]:
        return self._mil_dynamic_fn_stack[-1]

    @property
    def _mil_const_fns(self) -> set[str]:
        return self._mil_const_fn_stack[-1]

    @property
    def _mil_f16_scalar_fns(self) -> set[str]:
        return self._mil_f16_scalar_fn_stack[-1]

    @property
    def _float_consts(self) -> dict[str, float]:
        return self._float_const_stack[-1]

    @property
    def _explicit_fp32_vars(self) -> set[str]:
        return self._explicit_fp32_var_stack[-1]

    @property
    def _raw_py_float_vars(self) -> set[str]:
        return self._raw_py_float_var_stack[-1]

    @property
    def _mil_add_eps(self) -> dict[str, tuple[float, bool]]:
        return self._mil_add_eps_stack[-1]

    @property
    def _mask_overflow_vars(self) -> dict[str, float]:
        return self._mask_overflow_var_stack[-1]

    @property
    def _shapes(self) -> dict[str, tuple[int, ...]]:
        return self._shape_stack[-1]

    def _cur_str_consts(self) -> dict[str, str]:
        merged = dict(self.str_consts)
        merged.update(self.str_consts_stack[-1])
        return merged

    def _is_dyn_small_row_expr(self, node: ast.AST | None) -> bool:
        if node is None:
            return False
        if isinstance(node, ast.Name):
            return node.id in self._dyn_small_row_stack[-1]
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            if chain == "mx.contiguous" and node.args:
                return self._is_dyn_small_row_expr(node.args[0])
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("astype", "reshape"):
                if self._is_dyn_small_row_expr(node.func.value):
                    return True
        return _is_dynamic_small_row_expr(node)

    def _infer_static_shape(self, node: ast.AST | None) -> tuple[int, ...] | None:
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return self._shapes.get(node.id)
        if isinstance(node, ast.Call):
            if _attr_chain(node.func) == "mx.contiguous" and node.args:
                return self._infer_static_shape(node.args[0])
            if isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
                return self._infer_static_shape(node.func.value)
        return _extract_static_int_shape(node)

    def _is_non_ane_fp32_scope(self) -> bool:
        return self._fp32_scope_stack[-1]

    def _eval_static_float(self, node: ast.AST | None, _depth: int = 0) -> float | None:
        if node is None or _depth > 10:
            return None
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            return None
        if isinstance(node, ast.Name):
            return self._float_consts.get(node.id)
        if isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            if chain in ("np.inf", "math.inf", "torch.inf"):
                return math.inf
            if node.attr == "tiny" and isinstance(node.value, ast.Call):
                vchain = _attr_chain(node.value.func)
                if vchain in ("np.finfo", "torch.finfo") and node.value.args:
                    if _is_explicit_np_fp16_dtype_node(node.value.args[0]):
                        return _FP16_MIN_NORMAL
            return None
        if isinstance(node, ast.UnaryOp):
            val = self._eval_static_float(node.operand, _depth + 1)
            if val is None:
                return None
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            return None
        if isinstance(node, ast.BinOp):
            lv = self._eval_static_float(node.left, _depth + 1)
            rv = self._eval_static_float(node.right, _depth + 1)
            if lv is None or rv is None:
                return None
            try:
                if isinstance(node.op, ast.Add):
                    return lv + rv
                if isinstance(node.op, ast.Sub):
                    return lv - rv
                if isinstance(node.op, ast.Mult):
                    return lv * rv
                if isinstance(node.op, ast.Div) and rv != 0.0:
                    return lv / rv
                if isinstance(node.op, ast.Pow) and abs(rv) <= 100.0:
                    return float(lv**rv)
            except (OverflowError, ZeroDivisionError, ValueError):
                return None
            return None
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in _SAFE_CLAMP_EPS_CALLS:
                    return None
                if fname == "float" and len(node.args) == 1:
                    a0 = node.args[0]
                    if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                        try:
                            return float(a0.value)
                        except ValueError:
                            return None
                    return self._eval_static_float(a0, _depth + 1)
                if fname == "max" and len(node.args) == 2:
                    a = self._eval_static_float(node.args[0], _depth + 1)
                    b = self._eval_static_float(node.args[1], _depth + 1)
                    if a is not None and b is not None:
                        return max(a, b)
                    return None
                if fname in self._mil_f16_scalar_fns and node.args:
                    return self._eval_static_float(node.args[0], _depth + 1)
            if chain in ("np.float16", "np.float32", "np.float64"):
                if node.args:
                    a0 = node.args[0]
                    if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                        try:
                            return float(a0.value)
                        except ValueError:
                            return None
                    return self._eval_static_float(a0, _depth + 1)
            if chain in ("np.ldexp", "math.ldexp") and len(node.args) == 2:
                a = self._eval_static_float(node.args[0], _depth + 1)
                b = self._eval_static_float(node.args[1], _depth + 1)
                if a is not None and b is not None and math.isfinite(b) and abs(b) <= 100.0:
                    return float(math.ldexp(a, int(b)))
            if chain == "mb.const":
                return self._eval_static_float(_kw_arg(node, "val", 0), _depth + 1)
        return None

    def _is_mil_dynamic_expr(self, node: ast.AST | None, _depth: int = 0) -> bool:
        if node is None or _depth > 8:
            return False
        if isinstance(node, ast.Name):
            return node.id in self._mil_vars
        if isinstance(node, ast.Subscript):
            return self._is_mil_dynamic_expr(node.value, _depth + 1)
        if isinstance(node, ast.IfExp):
            return self._is_mil_dynamic_expr(node.body, _depth + 1) or self._is_mil_dynamic_expr(
                node.orelse, _depth + 1
            )
        if isinstance(node, (ast.List, ast.Tuple)):
            return any(self._is_mil_dynamic_expr(elt, _depth + 1) for elt in node.elts)
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            if chain and chain.startswith("mb.") and chain != "mb.const":
                return True
            if isinstance(node.func, ast.Name):
                if node.func.id in self._mil_dynamic_fns:
                    return True
                if node.func.id == "list" and node.args:
                    return self._is_mil_dynamic_expr(node.args[0], _depth + 1)
        return False

    def _is_uncast_python_float_expr(self, node: ast.AST | None, _depth: int = 0) -> bool:
        """Return True if `node` evaluates to an uncast Python `float` (which MIL promotes to `fp32`)."""
        if node is None or _depth > 8:
            return False
        if isinstance(node, ast.Constant):
            return isinstance(node.value, float)
        if isinstance(node, ast.Name):
            return node.id in self._raw_py_float_vars
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self._is_uncast_python_float_expr(node.operand, _depth + 1)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                return True
            return False
        if isinstance(node, ast.BinOp):
            l_fl = self._is_uncast_python_float_expr(node.left, _depth + 1)
            r_fl = self._is_uncast_python_float_expr(node.right, _depth + 1)
            l_int = (
                isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, int)
                and not isinstance(node.left.value, bool)
            ) or (
                isinstance(node.left, ast.Name)
                and node.left.id in self._float_consts
                and not self._is_mil_dynamic_expr(node.left)
            )
            r_int = (
                isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, int)
                and not isinstance(node.right.value, bool)
            ) or (
                isinstance(node.right, ast.Name)
                and node.right.id in self._float_consts
                and not self._is_mil_dynamic_expr(node.right)
            )
            if (l_fl and (r_fl or r_int)) or (r_fl and (l_fl or l_int)):
                return True
            if isinstance(node.op, ast.Div) and l_int and r_int:
                return True
        return False

    def _extract_mask_overflow_val(self, node: ast.AST | None, _depth: int = 0) -> float | None:
        """Return a negative constant `< -65504.0` (including `-inf`) from a mask/scalar expression, or None."""
        if node is None or _depth > 8:
            return None
        if _is_explicit_np_fp32_expr(node, self._explicit_fp32_vars):
            return None
        if isinstance(node, ast.Name):
            if node.id in self._mask_overflow_vars:
                return self._mask_overflow_vars[node.id]
            val = self._float_consts.get(node.id)
            if val is not None and val < -_FP16_MAX_FINITE:
                return val
            return None
        val = self._eval_static_float(node)
        if val is not None:
            return val if val < -_FP16_MAX_FINITE else None
        if isinstance(node, ast.Subscript):
            return self._extract_mask_overflow_val(node.value, _depth + 1)
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            if chain in ("np.where", "torch.where"):
                for idx in (1, 2):
                    if idx < len(node.args):
                        ov = self._extract_mask_overflow_val(node.args[idx], _depth + 1)
                        if ov is not None:
                            return ov
                return None
            if chain in ("np.full", "torch.full"):
                fv = _kw_arg(node, "fill_value", 1)
                return self._extract_mask_overflow_val(fv, _depth + 1)
            if chain == "mb.const":
                return self._extract_mask_overflow_val(_kw_arg(node, "val", 0), _depth + 1)
            if chain in ("np.ascontiguousarray", "np.asarray", "np.array") and node.args:
                return self._extract_mask_overflow_val(node.args[0], _depth + 1)
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("astype", "reshape", "copy"):
                return self._extract_mask_overflow_val(node.func.value, _depth + 1)
            if isinstance(node.func, ast.Name) and node.func.id in (self._mil_const_fns | self._mil_f16_scalar_fns):
                if node.args:
                    return self._extract_mask_overflow_val(node.args[0], _depth + 1)
        return None

    def _extract_mil_add_eps(self, node: ast.AST | None) -> tuple[float, bool] | None:
        """If `node` is `mb.add(x=..., y=<const>)` (or a var holding one), return `(val, is_explicit_fp32)`."""
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return self._mil_add_eps.get(node.id)
        if isinstance(node, ast.Call) and _attr_chain(node.func) == "mb.add":
            for kw_name, pos_idx in (("y", 1), ("x", 0)):
                arg = _kw_arg(node, kw_name, pos_idx)
                if arg is None or self._is_mil_dynamic_expr(arg):
                    continue
                val = self._eval_static_float(arg)
                if val is not None:
                    is_f32 = _is_explicit_np_fp32_expr(arg, self._explicit_fp32_vars)
                    return (val, is_f32)
        return None

    def _check_coreml_call(self, node: ast.Call, chain: str | None) -> None:
        """Run high-precision CoreML/ANE FP16 AST guards when `--coreml` is active."""
        if self._is_non_ane_fp32_scope():
            return

        # A. Refined `mb.matmul` / `mb.linear` ANE fallback warning:
        #    Ignore dynamic activation-by-activation matmuls (e.g. Q@K^T, P@V, GDN recurrence)
        #    and intentional 2D/4D triangular/cumsum helper matmuls (e.g. `_cumsum_tril`),
        #    while flagging static-weight linear projections that should use 4D NCHW `mb.conv`.
        if chain in ("mb.matmul", "mb.linear") and not self._line_has_ignore(node.lineno, "coreml-matmul"):
            if not Path(self.filename).name.startswith("test_"):
                if chain == "mb.linear":
                    self._emit_coreml_once(
                        "COREML_PY_MATMUL_ANE",
                        "warning",
                        node.lineno,
                        "`mb.linear` frequently falls back or runs below peak on ANE; prefer 4D NCHW `mb.conv` (1x1) on static buckets for ANE saturation.",
                    )
                else:
                    x_arg = _kw_arg(node, "x", 0)
                    y_arg = _kw_arg(node, "y", 1)
                    both_dynamic = self._is_mil_dynamic_expr(x_arg) and self._is_mil_dynamic_expr(y_arg)
                    in_tril_scope = bool(_TRIL_TRIU_HELPER_RE.search(self.scope_stack[-1]))
                    is_tril_op = in_tril_scope or _is_tril_triu_expr(x_arg, self._mil_const_vars) or _is_tril_triu_expr(
                        y_arg, self._mil_const_vars
                    )
                    if not both_dynamic and not is_tril_op:
                        self._emit_coreml_once(
                            "COREML_PY_MATMUL_ANE",
                            "warning",
                            node.lineno,
                            "`mb.matmul` with static weights frequently falls back or runs below peak on ANE; prefer 4D NCHW `mb.conv` (1x1) on static buckets for ANE saturation.",
                        )

        # B. CoreML/ANE FP16 subnormal floor (`< 2^-14 = 6.103515625e-5`) on `rsqrt`, `clip`, `maximum`, `layer_norm`, `clamp`
        if not self._line_has_ignore(node.lineno, "coreml-eps"):
            if chain == "mb.rsqrt":
                eps_info = self._extract_mil_add_eps(_kw_arg(node, "x", 0))
                if eps_info is not None:
                    eps_val, is_f32 = eps_info
                    if not is_f32 and 0.0 <= eps_val < _FP16_MIN_NORMAL:
                        self._emit_coreml_once(
                            "COREML_ANE_SUBNORMAL_EPS",
                            "error",
                            node.lineno,
                            f"`mb.rsqrt` adds subnormal FP16 epsilon `{eps_val:g}` (< 2^-14 = {_FP16_MIN_NORMAL:g}); ANE FTZ flushes `< 2^-14` to 0 (`rsqrt(0) = inf`). Use `>= float(np.finfo(np.float16).tiny)`.",
                        )
            elif chain == "mb.clip":
                alpha_arg = _kw_arg(node, "alpha", 1)
                if alpha_arg is not None and not _is_explicit_np_fp32_expr(alpha_arg, self._explicit_fp32_vars):
                    val = self._eval_static_float(alpha_arg)
                    if val is not None and 0.0 < val < _FP16_MIN_NORMAL:
                        self._emit_coreml_once(
                            "COREML_ANE_SUBNORMAL_EPS",
                            "error",
                            node.lineno,
                            f"`mb.clip` lower bound `alpha={val:g}` is below ANE FP16 normal floor `2^-14` ({_FP16_MIN_NORMAL:g}); ANE clamp flushes `< 2^-14` to 0.",
                        )
            elif chain == "mb.maximum":
                for kw_name, pos_idx in (("y", 1), ("x", 0)):
                    arg = _kw_arg(node, kw_name, pos_idx)
                    if arg is None or self._is_mil_dynamic_expr(arg) or _is_explicit_np_fp32_expr(arg, self._explicit_fp32_vars):
                        continue
                    val = self._eval_static_float(arg)
                    if val is not None and 0.0 < val < _FP16_MIN_NORMAL:
                        self._emit_coreml_once(
                            "COREML_ANE_SUBNORMAL_EPS",
                            "error",
                            node.lineno,
                            f"`mb.maximum` floor `{val:g}` is below ANE FP16 normal floor `2^-14` ({_FP16_MIN_NORMAL:g}); ANE flushes subnormal clamps to 0.",
                        )
            elif chain == "mb.layer_norm":
                eps_arg = _kw_arg(node, "epsilon")
                if eps_arg is not None and not _is_explicit_np_fp32_expr(eps_arg, self._explicit_fp32_vars):
                    val = self._eval_static_float(eps_arg)
                    if val is not None and 0.0 <= val < _FP16_MIN_NORMAL:
                        self._emit_coreml_once(
                            "COREML_ANE_SUBNORMAL_EPS",
                            "error",
                            node.lineno,
                            f"`mb.layer_norm` `epsilon={val:g}` is below ANE FP16 normal floor `2^-14` ({_FP16_MIN_NORMAL:g}); clamp to `>= float(np.finfo(np.float16).tiny)`.",
                        )
            elif self._file_uses_coreml and (
                chain == "torch.clamp"
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "clamp")
            ):
                min_arg = _kw_arg(node, "min", 1 if chain == "torch.clamp" else 0)
                if min_arg is not None and not _is_explicit_np_fp32_expr(min_arg, self._explicit_fp32_vars):
                    val = self._eval_static_float(min_arg)
                    if val is not None and 0.0 < val < _FP16_MIN_NORMAL:
                        self._emit_coreml_once(
                            "COREML_ANE_SUBNORMAL_EPS",
                            "error",
                            node.lineno,
                            f"CoreML/ANE `clamp(min={val:g})` is below FP16 normal floor `2^-14` ({_FP16_MIN_NORMAL:g}); ANE clamp returns 0 where clamped.",
                        )

        # C. CoreML FP16 attention mask overflow (`< -65504.0`, e.g. `-1e9`, `-inf`)
        if not self._line_has_ignore(node.lineno, "coreml-mask"):
            if chain in ("mb.const", "mb.fill", "mb.select", "mb.add", "mb.scaled_dot_product_attention", "mb.pad"):
                if chain == "mb.const":
                    cand_args = [_kw_arg(node, "val", 0)]
                elif chain == "mb.fill":
                    cand_args = [_kw_arg(node, "value")]
                elif chain == "mb.select":
                    cand_args = [_kw_arg(node, "a", 1), _kw_arg(node, "b", 2)]
                elif chain == "mb.add":
                    cand_args = [_kw_arg(node, "x", 0), _kw_arg(node, "y", 1)]
                elif chain == "mb.scaled_dot_product_attention":
                    cand_args = [_kw_arg(node, "attn_mask")]
                else:
                    cand_args = [_kw_arg(node, "constant_val")]
                for arg in cand_args:
                    ov = self._extract_mask_overflow_val(arg)
                    if ov is not None:
                        self._emit_coreml_once(
                            "COREML_FP16_MASK_OVERFLOW",
                            "error",
                            node.lineno,
                            f"`{chain}` uses FP16 mask/constant `{ov:g}` < `-65504.0` (overflows to `-inf`, which ANE softmax mishandles); use finite `-40000.0` (or `-10000.0`).",
                        )
                        break
            elif self._file_uses_coreml:
                # Direct `np.float16(-1e9)` / `np.float16("-inf")`
                if chain == "np.float16" and node.args:
                    ov = self._extract_mask_overflow_val(node.args[0])
                    if ov is not None:
                        self._emit_coreml_once(
                            "COREML_FP16_MASK_OVERFLOW",
                            "error",
                            node.lineno,
                            f"`np.float16({ov:g})` overflows FP16 (`< -65504.0`) to `-inf`, which ANE softmax mishandles; use finite `-40000.0` (or `-10000.0`).",
                        )
                # `np.full(..., -1e9, dtype=np.float16)`
                elif chain == "np.full" and _is_explicit_np_fp16_dtype_node(_kw_arg(node, "dtype")):
                    ov = self._extract_mask_overflow_val(_kw_arg(node, "fill_value", 1))
                    if ov is not None:
                        self._emit_coreml_once(
                            "COREML_FP16_MASK_OVERFLOW",
                            "error",
                            node.lineno,
                            f"`np.full(..., {ov:g}, dtype=np.float16)` overflows FP16 (`< -65504.0`) to `-inf`; use finite `-40000.0` (or `-10000.0`) for CoreML/ANE masks.",
                        )
                # `np.ascontiguousarray(np.where(..., -1e9), dtype=np.float16)` / `np.asarray(..., dtype=np.float16)`
                elif chain in ("np.ascontiguousarray", "np.asarray", "np.array") and node.args:
                    if _is_explicit_np_fp16_dtype_node(_kw_arg(node, "dtype")):
                        ov = self._extract_mask_overflow_val(node.args[0])
                        if ov is not None:
                            self._emit_coreml_once(
                                "COREML_FP16_MASK_OVERFLOW",
                                "error",
                                node.lineno,
                                f"`{chain}(..., dtype=np.float16)` casts mask constant `{ov:g}` < `-65504.0` to `-inf`; use finite `-40000.0` (or `-10000.0`) for CoreML/ANE masks.",
                            )
                # `np.where(..., -1e9).astype(np.float16)` / `bias.astype(np.float16)`
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
                    if _is_explicit_np_fp16_dtype_node(_kw_arg(node, "dtype", 0)):
                        ov = self._extract_mask_overflow_val(node.func.value)
                        if ov is not None:
                            self._emit_coreml_once(
                                "COREML_FP16_MASK_OVERFLOW",
                                "error",
                                node.lineno,
                                f"`.astype(np.float16)` casts mask constant `{ov:g}` < `-65504.0` to `-inf`; use finite `-40000.0` (or `-10000.0`) for CoreML/ANE masks.",
                            )
                # PyTorch-traced CoreML/CoreAI builders: `.masked_fill(mask, float("-inf"))` / `torch.where(..., -1e9)`
                elif isinstance(node.func, ast.Attribute) and node.func.attr in ("masked_fill", "masked_fill_"):
                    val_arg = _kw_arg(node, "value", 1)
                    ov = self._extract_mask_overflow_val(val_arg)
                    if ov is not None:
                        self._emit_coreml_once(
                            "COREML_FP16_MASK_OVERFLOW",
                            "error",
                            node.lineno,
                            f"CoreML/ANE `.{node.func.attr}(..., {ov:g})` overflows FP16 (`< -65504.0`) to `-inf`; use finite `-40000.0` (or `-10000.0`).",
                        )

        # D. Uncast Python `float` literals in FP16 MIL builder ops (`mb.*` promotes raw Python float to `fp32`)
        if chain and chain.startswith("mb.") and not self._line_has_ignore(node.lineno, "coreml-float-literal"):
            mil_op = chain[3:]
            arg_specs = _COREML_FLOAT_LITERAL_OP_ARGS.get(mil_op)
            if arg_specs:
                for kw_name, pos_idx in arg_specs:
                    arg = _kw_arg(node, kw_name, pos_idx)
                    if arg is not None and self._is_uncast_python_float_expr(arg):
                        self._emit_coreml_once(
                            "COREML_PY_UNCAST_FLOAT_LITERAL",
                            "error",
                            node.lineno,
                            f"`mb.{mil_op}` receives uncast Python float literal for `{kw_name}`, which MIL promotes to `fp32` and breaks FP16/ANE lowering; wrap with `np.float16(...)` or `mb.const(val=np.float16(...))`.",
                        )
                        break

        # E. Block/group-size divisibility check (`Pattern 7`: non-divisible dims silently skip block quantization)
        if not self._line_has_ignore(node.lineno, "quant-divisibility"):
            if chain == "mx.quantize":
                w_shape = self._infer_static_shape(_kw_arg(node, "w", 0))
                gs_node = _kw_arg(node, "group_size", 1)
                gs_val = self._eval_static_float(gs_node)
                if w_shape and gs_val is not None and math.isfinite(gs_val):
                    gs_int = int(gs_val)
                    last_dim = int(w_shape[-1])
                    if gs_int <= 0 or (last_dim % gs_int != 0):
                        self._emit_coreml_once(
                            "COREML_QUANT_BLOCK_NOT_DIVISIBLE",
                            "error",
                            node.lineno,
                            f"`mx.quantize` last dimension {last_dim} (shape={w_shape}) is not divisible by `group_size={gs_int}`; pad or override to a dividing group size.",
                        )
            elif chain and chain.endswith(_COREML_QUANT_CONFIG_SUFFIXES):
                gran_str = _extract_const_str(_kw_arg(node, "granularity") or ast.Constant(value=""), self.str_consts)
                if gran_str in ("per_block", "per_grouped_channel"):
                    bs_node = _kw_arg(node, "block_size") or _kw_arg(node, "group_size")
                    bs_val = self._eval_static_float(bs_node)
                    if bs_val is not None and (not math.isfinite(bs_val) or int(bs_val) <= 0):
                        self._emit_coreml_once(
                            "COREML_QUANT_BLOCK_NOT_DIVISIBLE",
                            "error",
                            node.lineno,
                            f"`{chain}` with `granularity={gran_str!r}` requires a positive `block_size`/`group_size` (got {bs_val:g}).",
                        )

        # F. Reject ExportBackend.Torch-only quantization formats (`MXINT8`, `INT6`, `UINT6`) on CoreML/Core AI paths
        if chain and chain.endswith(_COREML_QUANT_CONFIG_SUFFIXES) and not self._line_has_ignore(node.lineno, "coreml-quant-dtype"):
            backend_arg = _kw_arg(node, "export_backend")
            backend_str = (
                (_extract_const_str(backend_arg, self.str_consts) or _attr_chain(backend_arg) or "")
                if backend_arg is not None
                else ""
            ).lower()
            if "torch" not in backend_str.split("."):
                for kw_name in ("dtype", "quant_dtype", "weight_dtype"):
                    dt_node = _kw_arg(node, kw_name)
                    if dt_node is None:
                        continue
                    dt_raw = _extract_const_str(dt_node, self.str_consts) or _attr_chain(dt_node) or ""
                    bad_dts = validate_export_quant_dtypes([dt_raw], export_backend="coreml")
                    if bad_dts:
                        self._emit_coreml_once(
                            "COREML_TORCH_ONLY_QUANT_DTYPE",
                            "error",
                            node.lineno,
                            f"`{chain}` specifies ExportBackend.Torch-only format `{bad_dts[0]}` (`MXINT8`/`INT6`/`UINT6` are unsupported on CoreML/Core AI export paths).",
                        )
                        break

    def _infer_expr_dtype(self, node: ast.AST | None) -> str | None:
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return self._dtypes.get(node.id)
        if isinstance(node, ast.Attribute):
            if node.attr == "T":
                return self._infer_expr_dtype(node.value)
            chain = _attr_chain(node)
            if chain:
                if self.class_attrs_stack and chain in self.class_attrs_stack[-1]:
                    return self.class_attrs_stack[-1][chain]
                if chain in self._dtypes:
                    return self._dtypes[chain]
            return None
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, (ast.Name, ast.Attribute, ast.Subscript)):
                return self._infer_expr_dtype(node.value)
            return None
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Invert):
                return "bool"
            return self._infer_expr_dtype(node.operand)
        if isinstance(node, ast.Compare):
            return "bool"
        if isinstance(node, ast.BinOp):
            ld = self._infer_expr_dtype(node.left)
            rd = self._infer_expr_dtype(node.right)
            if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)) and (ld == "bool" or rd == "bool"):
                return "bool"
            if ld is not None and ld == rd:
                return ld
            if ld in _FLOAT_DTYPES and rd in _FLOAT_DTYPES:
                if "float32" in (ld, rd) or ({ld, rd} == {"bfloat16", "float16"}):
                    return "float32"
            return None
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
                dt_node = _kw_arg(node, "dtype", 0)
                return _mx_dtype_from_node(dt_node, self._cur_sym_dtypes())
            chain = _attr_chain(node.func)
            if chain in ("mx.array", "mx.ones", "mx.zeros", "mx.full", "mx.empty", "mx.arange", "np.array", "np.ones", "np.zeros", "np.full", "np.arange"):
                dt_node = _kw_arg(node, "dtype")
                if dt_node is not None:
                    return _mx_dtype_from_node(dt_node, self._cur_sym_dtypes())
                if chain in ("mx.arange", "np.arange"):
                    return "int32"
                if chain in ("mx.array", "np.array") and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, float):
                        return "float32"
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int) and not isinstance(arg0.value, bool):
                        return "int32"
                return None
            if chain in ("mx.where", "np.where"):
                if len(node.args) >= 3:
                    dt1 = self._infer_expr_dtype(node.args[1])
                    dt2 = self._infer_expr_dtype(node.args[2])
                    if isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, float):
                        dt1 = dt1 or "float32"
                    if isinstance(node.args[2], ast.Constant) and isinstance(node.args[2].value, float):
                        dt2 = dt2 or "float32"
                    if isinstance(node.args[1], ast.UnaryOp) and isinstance(node.args[1].operand, ast.Constant):
                        if isinstance(node.args[1].operand.value, float):
                            dt1 = dt1 or "float32"
                    if isinstance(node.args[2], ast.UnaryOp) and isinstance(node.args[2].operand, ast.Constant):
                        if isinstance(node.args[2].operand.value, float):
                            dt2 = dt2 or "float32"
                    if dt1 == dt2:
                        return dt1
                    if "float32" in (dt1, dt2):
                        return "float32"
            if chain in ("mx.contiguous", "mx.transpose", "mx.swapaxes") and node.args:
                return self._infer_expr_dtype(node.args[0])
            if chain in ("mx.matmul", "mx.addmm"):
                args = list(node.args) + [
                    kw.value for kw in node.keywords if kw.arg in ("a", "b", "c")
                ]
                known = [self._infer_expr_dtype(a) for a in args]
                if known and all(dt is not None for dt in known):
                    if len(set(known)) == 1:
                        return known[0]
                    if all(dt in _FLOAT_DTYPES for dt in known) and (
                        "float32" in known or set(known) == {"bfloat16", "float16"}
                    ):
                        return "float32"
                return None
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("reshape", "transpose", "squeeze"):
                return self._infer_expr_dtype(node.func.value)
        return None

    def _is_zero_d_expr(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id in self._zero_d:
            return True
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "reshape" and node.args:
                if _is_empty_tuple(node.args[0]):
                    return True
            chain = _attr_chain(node.func)
            if chain in ("mx.zeros", "mx.ones", "mx.empty", "mx.full") and node.args:
                if _is_empty_tuple(node.args[0]):
                    return True
            if chain == "mx.array" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, (int, float)):
                    return True
                if isinstance(arg0, ast.UnaryOp) and isinstance(arg0.operand, ast.Constant):
                    return True
            if chain == "mx.contiguous" and node.args:
                return self._is_zero_d_expr(node.args[0])
        return False

    def _is_noncontiguous_expr(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id in self._noncontig:
            return True
        if isinstance(node, ast.Attribute) and node.attr == "T":
            return True
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            if chain == "mx.contiguous":
                return False
            if chain in ("mx.transpose", "mx.swapaxes"):
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("transpose", "swapaxes"):
                return True
        return False

    def _record_metal_kernel_def(self, target_name: str, call: ast.Call) -> None:
        str_map = self._cur_str_consts()
        in_names = _extract_str_list(_kw_arg(call, "input_names", 1), str_map, self._list_consts)
        out_names = _extract_str_list(_kw_arg(call, "output_names", 2), str_map, self._list_consts)
        src_node = _kw_arg(call, "source", 3)
        hdr_node = _kw_arg(call, "header", 4)
        src_text = _extract_const_str(src_node, str_map) if src_node is not None else ""
        hdr_text = _extract_const_str(hdr_node, str_map) if hdr_node is not None else ""
        info = {
            "name": target_name,
            "input_names": in_names,
            "output_names": out_names,
            "source": src_text or "",
            "header": hdr_text or "",
            "lineno": call.lineno,
        }
        self.metal_kernels[target_name] = info
        if len(self.scope_stack) >= 2:
            self.metal_kernel_factories[self.scope_stack[-1]] = info
        self._checked_metal_defs.add(id(call))
        self._check_metal_kernel_source(target_name, out_names, src_text or "", hdr_text or "", call.lineno)

    def _check_metal_kernel_source(
        self,
        kern_name: str,
        out_names: list[str],
        src_text: str,
        hdr_text: str,
        lineno: int,
    ) -> None:
        if not src_text or self._line_has_ignore(lineno, "fp32"):
            return
        combined = f"{hdr_text}\n{src_text}" if hdr_text else src_text

        # Check Metal 4 <metal_tensor> header completeness when tensor<device ...> is used
        if (
            ("tensor<device" in src_text or "tensor<const device" in src_text)
            and hdr_text
            and "<metal_tensor>" not in hdr_text
            and not self._line_has_ignore(lineno, "metal-tensor-header")
        ):
            self._emit(
                "METAL_TENSOR_MISSING_HEADER",
                "error",
                lineno,
                f"Metal kernel `{kern_name}` uses Metal 4 `tensor<device ...>` without `#include <metal_tensor>` in `header`.",
            )

        # Flag mutable `device float*` / `device float4*` / `const_cast<device float*>` / `tensor<device float, ...>`
        allowed_non_stats = [o for o in out_names if o not in _ALLOWED_FP32_STATS_OUTPUTS]
        if allowed_non_stats:
            emitted_fp32 = False
            for m in _DEVICE_FP32_PTR_RE.finditer(src_text):
                if not _is_const_qualified_ptr(src_text, m.start(), m.group(0)):
                    self._emit(
                        "METAL_FP32_OUTPUT_PTR",
                        "error",
                        lineno,
                        f"Metal kernel `{kern_name}` uses mutable `{m.group(0).strip()}` pointer for non-stats outputs {allowed_non_stats}; expected `half`/`bfloat`.",
                    )
                    emitted_fp32 = True
                    break
            if not emitted_fp32:
                for m in _TENSOR_FP32_RE.finditer(src_text):
                    if not _is_const_qualified_tensor(m.group(0)):
                        self._emit(
                            "METAL_FP32_OUTPUT_PTR",
                            "error",
                            lineno,
                            f"Metal kernel `{kern_name}` uses mutable Metal 4 `{m.group(0).strip()}` tensor for non-stats outputs {allowed_non_stats}; expected `half`/`bfloat`.",
                        )
                        break

        act_dt = self._cur_act_dtype()
        kname_low = kern_name.lower()
        is_explicit_conv = any(tok in kname_low for tok in ("bf16_to_f16", "f16_to_bf16", "to_f16", "to_fp16", "to_bf16", "cast"))
        if act_dt == "float16" and not is_explicit_conv and not self._line_has_ignore(lineno, "bf16-ptr"):
            emitted_bf16 = False
            for m in _DEVICE_BF16_PTR_RE.finditer(src_text):
                self._emit(
                    "METAL_BF16_PTR_IN_FP16_KERNEL",
                    "error",
                    lineno,
                    f"Metal kernel `{kern_name}` uses `{m.group(0).strip()}` pointer inside FP16 (`float16`) context; expected `half`/`half4`.",
                )
                emitted_bf16 = True
                break
            if not emitted_bf16:
                for m in _TENSOR_BF16_RE.finditer(combined):
                    self._emit(
                        "METAL_BF16_PTR_IN_FP16_KERNEL",
                        "error",
                        lineno,
                        f"Metal kernel `{kern_name}` uses Metal 4 `{m.group(0).strip()}` tensor inside FP16 (`float16`) context; expected `half`.",
                    )
                    break
        elif act_dt == "bfloat16" and not is_explicit_conv and not self._line_has_ignore(lineno, "fp16-ptr"):
            # Only flag explicit `tensor<device half` when no explicit f16 tag in kernel name
            if "f16" not in kname_low and "fp16" not in kname_low:
                for m in _TENSOR_FP16_RE.finditer(src_text):
                    self._emit(
                        "METAL_FP16_PTR_IN_BF16_KERNEL",
                        "error",
                        lineno,
                        f"Metal kernel `{kern_name}` uses Metal 4 `{m.group(0).strip()}` tensor inside BF16 (`bfloat16`) context; expected `bfloat`.",
                    )
                    break

    def _check_metal_kernel_call(self, call: ast.Call, kern_info: dict[str, Any] | None) -> None:
        out_dtypes_node = _kw_arg(call, "output_dtypes")
        out_names = kern_info["output_names"] if kern_info else []
        in_names = kern_info["input_names"] if kern_info else []
        src_text = kern_info["source"] if kern_info else ""
        kname = str(kern_info.get("name", "")) if kern_info else ""
        sym_dtypes = self._cur_sym_dtypes()

        lhs_names = self._assign_lhs_names.get(id(call), [])
        call_out_dts: list[str | None] = []
        if isinstance(out_dtypes_node, (ast.List, ast.Tuple)):
            for idx, elt in enumerate(out_dtypes_node.elts):
                dt = _mx_dtype_from_node(elt, sym_dtypes)
                call_out_dts.append(dt)
                if dt == "float32" and not self._line_has_ignore(call.lineno, "fp32"):
                    oname = (
                        out_names[idx]
                        if idx < len(out_names)
                        else (lhs_names[idx] if idx < len(lhs_names) else f"out[{idx}]")
                    )
                    if oname not in _ALLOWED_FP32_STATS_OUTPUTS:
                        self._emit(
                            "MLX_METAL_FP32_OUTPUT",
                            "error",
                            call.lineno,
                            f"Custom Metal kernel output `{oname}` uses `mx.float32`; use `mx.float16`/`mx.bfloat16` (only log-sum-exp stats outputs like `ml_part` may use `float32`).",
                        )

        inputs_node = _kw_arg(call, "inputs")
        call_in_dts: list[str | None] = []
        if isinstance(inputs_node, (ast.List, ast.Tuple)):
            for elt in inputs_node.elts:
                call_in_dts.append(self._infer_expr_dtype(elt))

        # Cross-check kernel Metal pointer & Metal 4 tensor precision against explicit call `output_dtypes`
        kname_low = kname.lower()
        is_explicit_conv = any(tok in kname_low for tok in ("bf16_to_f16", "f16_to_bf16", "to_f16", "to_fp16", "to_bf16", "cast"))
        if src_text and call_out_dts and not is_explicit_conv and not self._line_has_ignore(call.lineno, "ptr-mismatch"):
            if "float16" in call_out_dts and "bfloat16" not in call_out_dts and self._cur_act_dtype() != "float16":
                has_bf16_in = "bfloat16" in call_in_dts
                is_quant_scale_out = ("int8" in call_out_dts) or ("uint8" in call_out_dts)
                emitted = False
                for m in _DEVICE_BF16_PTR_RE.finditer(src_text):
                    if not (has_bf16_in or is_quant_scale_out) or not _is_const_qualified_ptr(src_text, m.start(), m.group(0)):
                        self._emit(
                            "METAL_BF16_PTR_IN_FP16_KERNEL",
                            "error",
                            call.lineno,
                            f"Metal kernel outputs `float16` `{call_out_dts}` but source uses `{m.group(0).strip()}` pointer.",
                        )
                        emitted = True
                        break
                if not emitted and not has_bf16_in:
                    for m in _TENSOR_BF16_RE.finditer(src_text):
                        self._emit(
                            "METAL_BF16_PTR_IN_FP16_KERNEL",
                            "error",
                            call.lineno,
                            f"Metal kernel outputs `float16` `{call_out_dts}` but source uses Metal 4 `{m.group(0).strip()}` tensor.",
                        )
                        break
            elif "bfloat16" in call_out_dts and "float16" not in call_out_dts:
                has_fp16_in = "float16" in call_in_dts
                emitted = False
                for m in _DEVICE_FP16_PTR_RE.finditer(src_text):
                    if not has_fp16_in or not _is_const_qualified_ptr(src_text, m.start(), m.group(0)):
                        self._emit(
                            "METAL_FP16_PTR_IN_BF16_KERNEL",
                            "error",
                            call.lineno,
                            f"Metal kernel outputs `bfloat16` `{call_out_dts}` but source uses `{m.group(0).strip()}` pointer.",
                        )
                        emitted = True
                        break
                if not emitted and not has_fp16_in:
                    for m in _TENSOR_FP16_RE.finditer(src_text):
                        self._emit(
                            "METAL_FP16_PTR_IN_BF16_KERNEL",
                            "error",
                            call.lineno,
                            f"Metal kernel outputs `bfloat16` `{call_out_dts}` but source uses Metal 4 `{m.group(0).strip()}` tensor.",
                        )
                        break

        if isinstance(inputs_node, (ast.List, ast.Tuple)):
            for idx, elt in enumerate(inputs_node.elts):
                iname = in_names[idx] if idx < len(in_names) else f"input[{idx}]"
                if self._is_zero_d_expr(elt):
                    if not src_text or f"{iname}[0]" in src_text or f"{iname}[" in src_text or "*" in src_text:
                        self._emit(
                            "MLX_METAL_0D_SCALAR",
                            "error",
                            call.lineno,
                            f"0D scalar passed as `{iname}` to Metal kernel; MLX compiles 0D arrays as value scalars rather than `const device T*` (use `.reshape((1,))`).",
                        )
                if self._is_noncontiguous_expr(elt) and not self._line_has_ignore(call.lineno, "noncontiguous"):
                    self._emit(
                        "MLX_METAL_NONCONTIGUOUS_INPUT",
                        "error",
                        call.lineno,
                        f"Transposed/non-contiguous view passed as `{iname}` to `mx.fast.metal_kernel`; materialize with `mx.contiguous(...)` first to avoid stride/copy traps.",
                    )
                if src_text and not self._line_has_ignore(call.lineno, "const-ptr"):
                    has_rc, has_const_dev = _metal_const_device_ptr_bind(src_text, iname)
                    if has_const_dev:
                        shp = self._infer_static_shape(elt)
                        elt_dt = self._infer_expr_dtype(elt)
                        elem_bytes = _METAL_DTYPE_BYTES.get(elt_dt or "", 4)
                        is_static_small = (
                            shp is not None
                            and len(shp) >= 1
                            and (math.prod(shp) * elem_bytes) <= 4096
                        )
                        is_dyn_small = shp is None and (
                            self._is_dyn_small_row_expr(elt)
                            or bool(_SMALL_ROW_BUF_NAME_RE.search(iname))
                        )
                        if is_static_small or (shp is None and has_rc) or is_dyn_small:
                            if is_static_small:
                                desc = f"Small static buffer `{iname}` (shape {shp}, <=4 KiB)"
                            elif has_rc:
                                desc = f"Dynamic buffer `{iname}` cast via `reinterpret_cast<const device ...*>`"
                            else:
                                desc = f"Dynamic small-row buffer `{iname}`"
                            self._emit(
                                "MLX_METAL_SMALL_BUF_DEVICE_PTR",
                                "error",
                                call.lineno,
                                f"{desc} passed to Metal kernel that binds it to `const device T*`; MLX promotes <=4 KiB inputs (including N=1 / single-row buffers) to `constant` address space, causing Metal compile failure. Index `{iname}[...]` directly or use `auto` row pointers.",
                            )

    def _record_coreml_assign_target(self, name: str, value_node: ast.AST) -> None:
        if self._is_mil_dynamic_expr(value_node):
            self._mil_vars.add(name)
        else:
            self._mil_vars.discard(name)

        if _is_tril_triu_expr(value_node, self._mil_const_vars):
            self._mil_const_vars[name] = "triu_tril"
        elif isinstance(value_node, ast.Call) and (
            _attr_chain(value_node.func) == "mb.const"
            or (isinstance(value_node.func, ast.Name) and value_node.func.id in self._mil_const_fns)
        ):
            self._mil_const_vars[name] = "const"
        else:
            self._mil_const_vars.pop(name, None)

        fval = self._eval_static_float(value_node)
        if fval is not None:
            self._float_consts[name] = fval
        else:
            self._float_consts.pop(name, None)

        if _is_explicit_np_fp32_expr(value_node, self._explicit_fp32_vars):
            self._explicit_fp32_vars.add(name)
        else:
            self._explicit_fp32_vars.discard(name)

        if self._is_uncast_python_float_expr(value_node):
            self._raw_py_float_vars.add(name)
        else:
            self._raw_py_float_vars.discard(name)

        add_eps = self._extract_mil_add_eps(value_node)
        if add_eps is not None:
            self._mil_add_eps[name] = add_eps
        else:
            self._mil_add_eps.pop(name, None)

        ov = self._extract_mask_overflow_val(value_node)
        if ov is not None:
            self._mask_overflow_vars[name] = ov
        else:
            self._mask_overflow_vars.pop(name, None)

        shp = self._infer_static_shape(value_node)
        if shp is not None:
            self._shapes[name] = shp
        else:
            self._shapes.pop(name, None)

    def _enter_function_scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope_stack.append(node.name)
        parent_dtypes = dict(self._dtypes)
        self.dtype_stack.append(parent_dtypes)
        self.zero_d_stack.append(set())
        self.noncontig_stack.append(set())
        self.list_consts_stack.append(dict(self._list_consts))
        self.str_consts_stack.append(dict(self.str_consts_stack[-1]))
        self._dyn_small_row_stack.append(set())

        is_mb_prog, is_fp32_prog = _decorator_mb_program_info(node.decorator_list)
        is_fp32_scope = (
            self._fp32_scope_stack[-1]
            or is_fp32_prog
            or bool(_NON_ANE_FP32_SCOPE_RE.search(node.name))
        )
        self._fp32_scope_stack.append(is_fp32_scope)
        self._mil_var_stack.append(set(self._mil_vars))
        self._mil_const_var_stack.append(dict(self._mil_const_vars))
        self._mil_dynamic_fn_stack.append(set(self._mil_dynamic_fns))
        self._mil_const_fn_stack.append(set(self._mil_const_fns))
        self._mil_f16_scalar_fn_stack.append(set(self._mil_f16_scalar_fns))
        self._float_const_stack.append(dict(self._float_consts))
        self._explicit_fp32_var_stack.append(set(self._explicit_fp32_vars))
        self._raw_py_float_var_stack.append(set(self._raw_py_float_vars))
        self._mil_add_eps_stack.append(dict(self._mil_add_eps))
        self._mask_overflow_var_stack.append(dict(self._mask_overflow_vars))
        self._shape_stack.append(dict(self._shapes))
        self._curv_wsq_sum_stack.append(set())
        self._curv_sum_stack.append(set())
        fn_src_viterbi = bool(_VITERBI_CONTEXT_RE.search(node.name)) or any(
            isinstance(sub, ast.Call) and bool(_VITERBI_CONTEXT_RE.search(_attr_chain(sub.func) or ""))
            for sub in ast.walk(node)
        )
        self._in_viterbi_fn_stack.append(self._in_viterbi_fn_stack[-1] or fn_src_viterbi)

        all_pos_args = list(node.args.posonlyargs) + list(node.args.args)
        all_args = all_pos_args + list(node.args.kwonlyargs)
        for arg in all_args:
            # Shadow outer vars with function parameter names
            self._mil_vars.discard(arg.arg)
            self._float_consts.pop(arg.arg, None)
            self._raw_py_float_vars.discard(arg.arg)
            self._explicit_fp32_vars.discard(arg.arg)
            self._mil_add_eps.pop(arg.arg, None)
            self._mask_overflow_vars.pop(arg.arg, None)
            self._shapes.pop(arg.arg, None)
            self._dyn_small_row_stack[-1].discard(arg.arg)
            if is_mb_prog:
                self._mil_vars.add(arg.arg)
            if arg.arg in ("dt", "dtype") and arg.annotation:
                dt = _mx_dtype_from_node(arg.annotation, parent_dtypes)
                if dt:
                    self._dtypes[arg.arg] = dt

        # Bind static default values for parameters (e.g., `eps: float = 1e-6`)
        pos_defaults = list(node.args.defaults)
        if pos_defaults:
            for arg, def_node in zip(all_pos_args[-len(pos_defaults) :], pos_defaults):
                fval = self._eval_static_float(def_node)
                if fval is not None:
                    self._float_consts[arg.arg] = fval
        for arg, def_node in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if def_node is not None:
                fval = self._eval_static_float(def_node)
                if fval is not None:
                    self._float_consts[arg.arg] = fval

    def _exit_function_scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        direct_rets = _iter_direct_returns(node)
        returns_dynamic_mil = any(self._is_mil_dynamic_expr(r.value) for r in direct_rets if r.value is not None)
        returns_mb_const = False
        returns_f16_scalar = False
        for r in direct_rets:
            if isinstance(r.value, ast.Call):
                rchain = _attr_chain(r.value.func)
                if rchain == "mb.const":
                    returns_mb_const = True
                    val_arg = _kw_arg(r.value, "val", 0)
                    if isinstance(val_arg, ast.Call) and _attr_chain(val_arg.func) == "np.float16":
                        returns_f16_scalar = True
                elif rchain == "np.float16":
                    returns_f16_scalar = True

        self._in_viterbi_fn_stack.pop()
        self._curv_sum_stack.pop()
        self._curv_wsq_sum_stack.pop()
        self._shape_stack.pop()
        self._mask_overflow_var_stack.pop()
        self._mil_add_eps_stack.pop()
        self._raw_py_float_var_stack.pop()
        self._explicit_fp32_var_stack.pop()
        self._float_const_stack.pop()
        self._mil_f16_scalar_fn_stack.pop()
        self._mil_const_fn_stack.pop()
        self._mil_dynamic_fn_stack.pop()
        self._mil_const_var_stack.pop()
        self._mil_var_stack.pop()
        self._fp32_scope_stack.pop()

        if returns_dynamic_mil:
            self._mil_dynamic_fns.add(node.name)
        elif returns_mb_const:
            self._mil_const_fns.add(node.name)
        if returns_f16_scalar:
            self._mil_f16_scalar_fns.add(node.name)

        self._dyn_small_row_stack.pop()
        self.str_consts_stack.pop()
        self.list_consts_stack.pop()
        self.noncontig_stack.pop()
        self.zero_d_stack.pop()
        self.dtype_stack.pop()
        self.scope_stack.pop()

    @staticmethod
    def _eval_const_int(expr: ast.AST | None) -> int | None:
        """Evaluate simple constant integer expressions without executing arbitrary code."""
        if expr is None:
            return None
        if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
            return int(expr.value)
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
            inner = _MlxAstChecker._eval_const_int(expr.operand)
            if inner is None:
                return None
            return inner if isinstance(expr.op, ast.UAdd) else -inner
        if isinstance(expr, ast.BinOp) and isinstance(
            expr.op,
            (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.LShift, ast.Pow, ast.BitOr, ast.BitAnd, ast.BitXor),
        ):
            lv = _MlxAstChecker._eval_const_int(expr.left)
            rv = _MlxAstChecker._eval_const_int(expr.right)
            if lv is None or rv is None:
                return None
            if isinstance(expr.op, ast.Add):
                return lv + rv
            if isinstance(expr.op, ast.Sub):
                return lv - rv
            if isinstance(expr.op, ast.Mult):
                return lv * rv
            if isinstance(expr.op, ast.FloorDiv):
                return None if rv == 0 else lv // rv
            if isinstance(expr.op, ast.LShift):
                return (lv << rv) if (0 <= rv <= 64) else None
            if isinstance(expr.op, ast.Pow):
                return int(lv**rv) if (0 <= rv <= 64 and abs(lv) <= 65536) else None
            if isinstance(expr.op, ast.BitOr):
                return lv | rv
            if isinstance(expr.op, ast.BitAnd):
                return lv & rv
            if isinstance(expr.op, ast.BitXor):
                return lv ^ rv
        return None

    @staticmethod
    def _is_trivial_unit_dynamic_range(start: ast.AST, stop: ast.AST) -> bool:
        """Return True if `range(start, stop)` (with step 1) is provably 0 or 1 iterations."""
        start_dump = ast.dump(start, include_attributes=False)
        if ast.dump(stop, include_attributes=False) == start_dump:
            return True
        if isinstance(stop, ast.BinOp) and isinstance(stop.op, ast.Add):
            if ast.dump(stop.left, include_attributes=False) == start_dump:
                rhs = _MlxAstChecker._eval_const_int(stop.right)
                if rhs is not None and rhs <= 1:
                    return True
            if ast.dump(stop.right, include_attributes=False) == start_dump:
                lhs = _MlxAstChecker._eval_const_int(stop.left)
                if lhs is not None and lhs <= 1:
                    return True
        elif isinstance(stop, ast.BinOp) and isinstance(stop.op, ast.Sub):
            if ast.dump(stop.left, include_attributes=False) == start_dump:
                rhs = _MlxAstChecker._eval_const_int(stop.right)
                if rhs is not None and rhs >= -1:
                    return True
        return False

    @staticmethod
    def _const_range_len(start: int, stop: int, step: int) -> int:
        if step > 0:
            return max(0, (stop - start + step - 1) // step)
        if step < 0:
            return max(0, (start - stop - step - 1) // (-step))
        return 0

    @staticmethod
    def _has_dynamic_leaf(expr: ast.AST) -> bool:
        """Return True if `expr` contains a non-constant runtime reference (e.g. Name/Attribute/Call/Subscript)."""
        return any(isinstance(sub, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)) for sub in ast.walk(expr))

    @classmethod
    def _parse_range_iteration_bound(cls, it: ast.AST) -> tuple[bool, int | None, str]:
        """Parse `range(...)` loop iterator into `(should_check, const_iters_or_None, description)`."""
        if not (isinstance(it, ast.Call) and _attr_chain(it.func) == "range" and 1 <= len(it.args) <= 3 and not it.keywords):
            return False, None, ""
        const_args = [cls._eval_const_int(arg) for arg in it.args]
        if all(v is not None for v in const_args):
            if len(const_args) == 1:
                n_val = max(0, int(const_args[0]))  # type: ignore[arg-type]
            elif len(const_args) == 2:
                n_val = max(0, int(const_args[1]) - int(const_args[0]))  # type: ignore[arg-type]
            else:
                step = int(const_args[2])  # type: ignore[arg-type]
                if step == 0:
                    return False, None, ""
                n_val = cls._const_range_len(int(const_args[0]), int(const_args[1]), step)  # type: ignore[arg-type]
            if n_val < 2:
                return False, None, ""
            return True, n_val, f"{n_val} iterations"

        allowed_dynamic = (ast.Name, ast.Attribute, ast.BinOp, ast.UnaryOp, ast.Subscript, ast.Call)
        for arg, cval in zip(it.args, const_args):
            if cval is not None:
                continue
            if not isinstance(arg, allowed_dynamic) or not cls._has_dynamic_leaf(arg):
                return False, None, ""
        if (len(it.args) == 2 or (len(it.args) == 3 and const_args[2] == 1)) and cls._is_trivial_unit_dynamic_range(
            it.args[0], it.args[1]
        ):
            return False, None, ""
        if len(it.args) == 3 and const_args[2] == 0:
            return False, None, ""
        try:
            desc = ast.unparse(it)
        except Exception:
            desc = "range(...)"
        return True, None, desc

    @staticmethod
    def _is_compute_rhs(expr: ast.AST | None) -> bool:
        """Return True when RHS represents a lazy MLX compute expression (call, indexed call, or binop)."""
        cur = expr
        while isinstance(cur, ast.Subscript):
            cur = cur.value
        return isinstance(cur, (ast.Call, ast.BinOp))

    def _collect_overwritten_assigns(
        self,
        stmts: Sequence[ast.stmt],
        loaded_in_body: set[str],
        overwritten: set[str],
    ) -> None:
        """Recursively collect unchained compute assignments inside a loop body, skipping nested defs/classes."""
        for bstmt in stmts:
            if self._line_has_ignore(bstmt.lineno, "dce"):
                continue
            if isinstance(bstmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(bstmt, (ast.With, ast.AsyncWith, ast.If, ast.Try, ast.For, ast.AsyncFor, ast.While)):
                self._collect_overwritten_assigns(bstmt.body, loaded_in_body, overwritten)
                if isinstance(bstmt, (ast.If, ast.Try, ast.For, ast.AsyncFor, ast.While)) and bstmt.orelse:
                    self._collect_overwritten_assigns(bstmt.orelse, loaded_in_body, overwritten)
                if isinstance(bstmt, ast.Try):
                    for h in bstmt.handlers:
                        if not self._line_has_ignore(h.lineno, "dce"):
                            self._collect_overwritten_assigns(h.body, loaded_in_body, overwritten)
                    if bstmt.finalbody:
                        self._collect_overwritten_assigns(bstmt.finalbody, loaded_in_body, overwritten)
                continue
            target_names: list[str] = []
            rhs: ast.AST | None = None
            if isinstance(bstmt, ast.Assign) and len(bstmt.targets) == 1:
                tgt = bstmt.targets[0]
                rhs = bstmt.value
                if isinstance(tgt, ast.Name):
                    target_names = [tgt.id]
                elif isinstance(tgt, (ast.Tuple, ast.List)) and tgt.elts and all(isinstance(e, ast.Name) for e in tgt.elts):
                    target_names = [e.id for e in tgt.elts if isinstance(e, ast.Name)]
            elif isinstance(bstmt, ast.AnnAssign) and isinstance(bstmt.target, ast.Name) and bstmt.value is not None:
                target_names = [bstmt.target.id]
                rhs = bstmt.value
            if target_names and self._is_compute_rhs(rhs):
                # If any target of a tuple/single unpack is loaded in the body (e.g. `q, lse = fn(q)`),
                # the call has a loop-carried dependency and its outputs are not silently DCE'd.
                if not any(name in loaded_in_body for name in target_names):
                    overwritten.update(target_names)

    def _check_unchained_loop_dce(self, stmts: Sequence[ast.stmt]) -> None:
        """Detect `for _ in range(N): out = op(x)` followed by `mx.eval(out)` (silent MLX lazy-DCE)."""
        for idx in range(len(stmts)):
            st = stmts[idx]
            if isinstance(st, (ast.If, ast.With, ast.AsyncWith, ast.Try, ast.For, ast.AsyncFor, ast.While)):
                self._check_unchained_loop_dce(st.body)
                if isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try)) and st.orelse:
                    self._check_unchained_loop_dce(st.orelse)
                if isinstance(st, ast.Try):
                    for h in st.handlers:
                        self._check_unchained_loop_dce(h.body)
                    if st.finalbody:
                        self._check_unchained_loop_dce(st.finalbody)
            if not isinstance(st, ast.For) or idx + 1 >= len(stmts):
                continue
            if self._line_has_ignore(st.lineno, "dce"):
                continue
            should_check, n_val, iter_desc = self._parse_range_iteration_bound(st.iter)
            if not should_check:
                continue
            # Check next statement is `mx.eval(...)` (or simple `if out is not None: mx.eval(out)` guard)
            nxt = stmts[idx + 1]
            eval_stmt: ast.stmt = nxt
            if isinstance(nxt, ast.If) and len(nxt.body) == 1 and not nxt.orelse:
                eval_stmt = nxt.body[0]
            if not (
                isinstance(eval_stmt, ast.Expr)
                and isinstance(eval_stmt.value, ast.Call)
                and _attr_chain(eval_stmt.value.func) in ("mx.eval", "mx.async_eval")
            ):
                continue
            if self._line_has_ignore(nxt.lineno, "dce") or self._line_has_ignore(eval_stmt.lineno, "dce"):
                continue
            eval_vars = {a.id for a in eval_stmt.value.args if isinstance(a, ast.Name)}
            if not eval_vars:
                continue
            # Skip if loop body already evaluates, appends, or references the eval'd var as an input
            body_has_sync_or_collect = False
            overwritten: set[str] = set()
            loaded_in_body: set[str] = set()
            for sub in ast.walk(ast.Module(body=st.body, type_ignores=[])):
                if isinstance(sub, ast.Call):
                    ch = _attr_chain(sub.func)
                    if ch in ("mx.eval", "mx.async_eval", "mx.synchronize"):
                        body_has_sync_or_collect = True
                        break
                    if isinstance(sub.func, ast.Attribute) and sub.func.attr in ("append", "extend", "update"):
                        body_has_sync_or_collect = True
                        break
                elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
                    loaded_in_body.add(sub.target.id)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    loaded_in_body.add(sub.id)
            if body_has_sync_or_collect:
                continue
            self._collect_overwritten_assigns(st.body, loaded_in_body, overwritten)
            dce_vars = sorted((overwritten & eval_vars) - loaded_in_body)
            if dce_vars:
                if n_val is not None:
                    msg = (
                        f"Loop overwrites {dce_vars} across {n_val} iterations without chaining or `mx.eval` inside the loop; "
                        f"MLX lazy evaluation silently drops the first {n_val - 1} iterations. "
                        f"Chain data dependencies across iterations or collect into a list before `mx.eval(*outs)`."
                    )
                else:
                    msg = (
                        f"Loop overwrites {dce_vars} across `{iter_desc}` without chaining or `mx.eval` inside the loop; "
                        f"MLX lazy evaluation silently drops all iterations except the last. "
                        f"Chain data dependencies across iterations, collect into a list before `mx.eval(*outs)`, "
                        f"or annotate `# guard: allow-dce` if single-iteration / intentional."
                    )
                self._emit(
                    "MLX_BENCH_UNCHAINED_LOOP_DCE",
                    "warning",
                    st.lineno,
                    msg,
                )

    def visit_Module(self, node: ast.Module) -> None:
        self._mark_body_docstring(node.body)
        # Pre-collect string fixture variables passed to `check_mlx_source(...)` (e.g. in guard unit tests)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                ch = _attr_chain(sub.func)
                if ch in ("check_mlx_source", "ir_dtype_guard.check_mlx_source") and sub.args:
                    arg0 = sub.args[0]
                    if isinstance(arg0, ast.Name):
                        self._test_fixture_vars.add(arg0.id)
                    self._mark_subtree_skip_msl(arg0)
        self._check_unchained_loop_dce(node.body)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._mark_body_docstring(node.body)
        self._enter_function_scope(node)
        self._check_unchained_loop_dce(node.body)
        self.generic_visit(node)
        self._exit_function_scope(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._mark_body_docstring(node.body)
        self._enter_function_scope(node)
        self._check_unchained_loop_dce(node.body)
        self.generic_visit(node)
        self._exit_function_scope(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._mark_body_docstring(node.body)
        self.scope_stack.append(node.name)
        cls_attrs: dict[str, str] = {}
        if self.expected_act_dtype is not None:
            cls_attrs["self.act_dtype"] = self.expected_act_dtype
        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Attribute):
                        chain = _attr_chain(sub.targets[0])
                        if chain and chain.startswith("self."):
                            dt = _mx_dtype_from_node(sub.value, cls_attrs)
                            if dt is not None:
                                cls_attrs[chain] = dt
        self.class_attrs_stack.append(cls_attrs)
        self.generic_visit(node)
        self.class_attrs_stack.pop()
        self.scope_stack.pop()

    def visit_For(self, node: ast.For) -> None:
        self.loop_stack.append(node)
        self.generic_visit(node)
        self.loop_stack.pop()

    def visit_While(self, node: ast.While) -> None:
        self.loop_stack.append(node)
        self.generic_visit(node)
        self.loop_stack.pop()

    def visit_Compare(self, node: ast.Compare) -> None:
        # String substring comparisons like `assert "* g_mask" not in src` are checks, not Metal shaders.
        if isinstance(node.left, (ast.Constant, ast.JoinedStr)):
            self._mark_subtree_skip_msl(node.left)
        for comp in node.comparators:
            if isinstance(comp, (ast.Constant, ast.JoinedStr)):
                self._mark_subtree_skip_msl(comp)
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        if node.msg is not None:
            self._mark_subtree_skip_msl(node.msg)
        self.generic_visit(node)

    def _check_native_darwin_dead_apis(self, text: str, base_lineno: int, end_lineno: int | None = None) -> None:
        """Flag certified dead-end macOS UMA/NVMe APIs embedded in inline ObjC/C++ source strings."""
        if not text or _EMBEDDED_PYTHON_FIXTURE_RE.search(text):
            return
        if not _NATIVE_C_OBJC_HINT_RE.search(text):
            return
        clean = _strip_msl_comments(text)
        max_ln = end_lineno if (end_lineno is not None and end_lineno >= base_lineno) else None

        def _eff_line(pos: int) -> int:
            ln = base_lineno + clean.count("\n", 0, pos)
            return min(ln, max_ln) if max_ln is not None else ln

        for m in _NATIVE_PURGEABLE_RE.finditer(clean):
            ln = _eff_line(m.start())
            if not (self._line_has_ignore(ln, "uma-purge") or self._line_has_ignore(base_lineno, "uma-purge")):
                self._emit_once(
                    "DARWIN_DEAD_UMA_PURGEABLE",
                    "error",
                    ln,
                    "`MTLPurgeableStateEmpty` / `setPurgeableState:` reclaims 0.0 MiB on macOS 26.6/27.2.1 UMA (Wave 5b); "
                    "use `mmap(MAP_ANON)` + `newBufferWithBytesNoCopy` + `madvise(..., MADV_FREE_REUSABLE)` for "
                    "`phys_footprint`/Jetsam ledger relief (or release the `MTLBuffer` to drop `sys_wired`).",
                )
        for m in _NATIVE_PLAIN_MADV_FREE_RE.finditer(clean):
            ln = _eff_line(m.start())
            if not (self._line_has_ignore(ln, "uma-purge") or self._line_has_ignore(base_lineno, "uma-purge")):
                self._emit_once(
                    "DARWIN_PLAIN_MADV_FREE",
                    "error",
                    ln,
                    "Plain `madvise(..., MADV_FREE)` reclaims 0.0 MiB from macOS `phys_footprint` (Wave 5b); "
                    "use `MADV_FREE_REUSABLE` on `NoCopy` anonymous `mmap` buffers instead.",
                )
        for m in _NATIVE_DEAD_FCNTL_RE.finditer(clean):
            ln = _eff_line(m.start())
            tok = m.group(1)
            if not (self._line_has_ignore(ln, "darwin-io") or self._line_has_ignore(base_lineno, "darwin-io")):
                self._emit_once(
                    "DARWIN_DEAD_COLD_NVME_FCNTL",
                    "error",
                    ln,
                    f"`fcntl(..., {tok})` is a certified Apple Silicon cold-NVMe dead end (Wave 4/5b); "
                    "use `F_NOCACHE=1` + 16 KiB-aligned multi-threaded `pread` (QD=8..16) without `F_RDADVISE*`/`F_NOCACHE_EXT`/`F_BARRIERFSYNC`.",
                )

    def _emit_darwin_dead_api_ident(self, ident: str, lineno: int) -> None:
        if ident in _DEAD_UMA_PURGEABLE_IDENTS:
            if not self._line_has_ignore(lineno, "uma-purge"):
                self._emit_once(
                    "DARWIN_DEAD_UMA_PURGEABLE",
                    "error",
                    lineno,
                    f"`{ident}` reclaims 0.0 MiB on macOS 26.6/27.2.1 UMA (Wave 5b); "
                    "use `mmap(MAP_ANON)` + `newBufferWithBytesNoCopy` + `madvise(..., MADV_FREE_REUSABLE)` for "
                    "`phys_footprint`/Jetsam ledger relief (or release the `MTLBuffer` to drop `sys_wired`).",
                )
        elif ident == _DEAD_PLAIN_MADV_FREE_IDENT:
            if not self._line_has_ignore(lineno, "uma-purge"):
                self._emit_once(
                    "DARWIN_PLAIN_MADV_FREE",
                    "error",
                    lineno,
                    "Plain `MADV_FREE` reclaims 0.0 MiB from macOS `phys_footprint` (Wave 5b); "
                    "use `MADV_FREE_REUSABLE` instead.",
                )
        elif ident in _DEAD_COLD_NVME_FCNTL_IDENTS:
            if not self._line_has_ignore(lineno, "darwin-io"):
                self._emit_once(
                    "DARWIN_DEAD_COLD_NVME_FCNTL",
                    "error",
                    lineno,
                    f"`{ident}` is a certified Apple Silicon cold-NVMe dead end (Wave 4/5b); "
                    "use `F_NOCACHE=1` + 16 KiB-aligned multi-threaded `pread` (QD=8..16) without `F_RDADVISE*`/`F_NOCACHE_EXT`/`F_BARRIERFSYNC`.",
                )

    def visit_Name(self, node: ast.Name) -> None:
        self._emit_darwin_dead_api_ident(node.id, node.lineno)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._emit_darwin_dead_api_ident(node.attr, node.lineno)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and id(node) not in self._skip_msl_str_ids:
            self._check_msl_safety_text(node.value, node.lineno, getattr(node, "end_lineno", None))
            self._check_native_darwin_dead_apis(node.value, node.lineno, getattr(node, "end_lineno", None))

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        # Mark raw constant chunks skipped so we inspect the reconstructed f-string once with full context.
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                self._skip_msl_str_ids.add(id(val))
        if id(node) not in self._skip_msl_str_ids:
            parts: list[str] = []
            for val in node.values:
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    parts.append(val.value)
                elif isinstance(val, ast.FormattedValue):
                    parts.append("_E")
            joined_txt = "".join(parts)
            self._check_msl_safety_text(joined_txt, node.lineno, getattr(node, "end_lineno", None))
            self._check_native_darwin_dead_apis(joined_txt, node.lineno, getattr(node, "end_lineno", None))
        self.generic_visit(node)

    def _record_assign_lhs_call_names(self, value: ast.AST, names: list[str]) -> None:
        if isinstance(value, ast.Call):
            self._assign_lhs_names[id(value)] = names
        elif isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            if isinstance(value.left, ast.Call):
                self._assign_lhs_names[id(value.left)] = names
            if isinstance(value.right, ast.Call):
                self._assign_lhs_names[id(value.right)] = names

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            tgt0 = node.targets[0]
            if isinstance(tgt0, (ast.Tuple, ast.List)) and isinstance(node.value, ast.Call):
                self._assign_lhs_names[id(node.value)] = [
                    elt.id if isinstance(elt, ast.Name) else "" for elt in tgt0.elts
                ]
            elif isinstance(tgt0, ast.Name):
                if tgt0.id in self._test_fixture_vars:
                    self._mark_subtree_skip_msl(node.value)
                self._record_assign_lhs_call_names(node.value, [tgt0.id])
                sl = _extract_str_list(node.value, self._cur_str_consts(), self._list_consts)
                if sl:
                    self._list_consts[tgt0.id] = sl
                if isinstance(node.value, ast.Call) and _attr_chain(node.value.func) == "mx.fast.metal_kernel":
                    self._record_metal_kernel_def(tgt0.id, node.value)
        self.generic_visit(node)
        if len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(node.value, ast.Call):
                if self._is_mil_dynamic_expr(node.value):
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            self._mil_vars.add(elt.id)
                fchain = _attr_chain(node.value.func)
                if fchain == "mx.quantize":
                    # Track unpacked `(wq, scales[, biases]) = mx.quantize(w, ...)` dtypes accurately!
                    w_node = _kw_arg(node.value, "w", 0)
                    w_dt = self._infer_expr_dtype(w_node)
                    mode_node = _kw_arg(node.value, "mode")
                    mode_str = _extract_const_str(mode_node, self.str_consts) if mode_node is not None else None
                    is_e8m0 = bool(mode_str and any(tag in mode_str.lower() for tag in ("mxfp", "nvfp")))
                    for idx, elt in enumerate(tgt.elts):
                        if not isinstance(elt, ast.Name):
                            continue
                        if idx == 0:
                            self._dtypes[elt.id] = "uint32"
                        elif idx == 1:
                            if is_e8m0:
                                self._dtypes[elt.id] = "uint8"
                            elif w_dt is not None:
                                self._dtypes[elt.id] = w_dt
                        elif idx == 2 and w_dt is not None:
                            self._dtypes[elt.id] = w_dt
                    return
                if fchain and fchain in self.metal_kernel_factories:
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            self.metal_kernels[elt.id] = self.metal_kernel_factories[fchain]
                return
            if isinstance(tgt, ast.Name):
                sval = _extract_const_str(node.value, self._cur_str_consts())
                if sval is not None:
                    self.str_consts_stack[-1][tgt.id] = sval
                    if len(self.scope_stack) == 1:
                        self.str_consts[tgt.id] = sval
                if self._is_dyn_small_row_expr(node.value):
                    self._dyn_small_row_stack[-1].add(tgt.id)
                else:
                    self._dyn_small_row_stack[-1].discard(tgt.id)
                dt = self._infer_expr_dtype(node.value)
                if dt is not None:
                    self._dtypes[tgt.id] = dt
                elif tgt.id in self._dtypes:
                    del self._dtypes[tgt.id]
                if self._is_zero_d_expr(node.value):
                    self._zero_d.add(tgt.id)
                else:
                    self._zero_d.discard(tgt.id)
                if self._is_noncontiguous_expr(node.value):
                    self._noncontig.add(tgt.id)
                else:
                    self._noncontig.discard(tgt.id)
                self._record_coreml_assign_target(tgt.id, node.value)
                if _is_curv_weighted_wsq_sum(node.value):
                    self._curv_wsq_sum_vars.add(tgt.id)
                else:
                    self._curv_wsq_sum_vars.discard(tgt.id)
                if _is_curv_sum_expr(node.value, self._curv_sum_vars):
                    self._curv_sum_vars.add(tgt.id)
                else:
                    self._curv_sum_vars.discard(tgt.id)
                if isinstance(node.value, ast.Call):
                    fchain = _attr_chain(node.value.func)
                    if fchain and fchain in self.metal_kernel_factories:
                        self.metal_kernels[tgt.id] = self.metal_kernel_factories[fchain]
            elif isinstance(tgt, ast.Attribute):
                chain = _attr_chain(tgt)
                if chain and chain.startswith("self.") and self.class_attrs_stack:
                    dt = _mx_dtype_from_node(node.value, self._cur_sym_dtypes()) or self._infer_expr_dtype(node.value)
                    if dt is not None:
                        self.class_attrs_stack[-1][chain] = dt

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None and isinstance(node.target, ast.Name):
            if node.target.id in self._test_fixture_vars:
                self._mark_subtree_skip_msl(node.value)
            self._record_assign_lhs_call_names(node.value, [node.target.id])
        self.generic_visit(node)
        if node.value is not None and isinstance(node.target, ast.Name):
            dt = self._infer_expr_dtype(node.value)
            if dt is not None:
                self._dtypes[node.target.id] = dt
            if self._is_zero_d_expr(node.value):
                self._zero_d.add(node.target.id)
            if self._is_noncontiguous_expr(node.value):
                self._noncontig.add(node.target.id)
            else:
                self._noncontig.discard(node.target.id)
            self._record_coreml_assign_target(node.target.id, node.value)
            if _is_curv_weighted_wsq_sum(node.value):
                self._curv_wsq_sum_vars.add(node.target.id)
            else:
                self._curv_wsq_sum_vars.discard(node.target.id)
            if _is_curv_sum_expr(node.value, self._curv_sum_vars):
                self._curv_sum_vars.add(node.target.id)
            else:
                self._curv_sum_vars.discard(node.target.id)
            if self._is_dyn_small_row_expr(node.value):
                self._dyn_small_row_stack[-1].add(node.target.id)
            else:
                self._dyn_small_row_stack[-1].discard(node.target.id)

    def visit_Return(self, node: ast.Return) -> None:
        if (
            isinstance(node.value, ast.Call)
            and _attr_chain(node.value.func) == "mx.fast.metal_kernel"
            and id(node.value) not in self._checked_metal_defs
            and len(self.scope_stack) >= 2
        ):
            self._record_metal_kernel_def(self.scope_stack[-1], node.value)
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self.generic_visit(node)
        if isinstance(node.op, (ast.Mult, ast.Add, ast.Sub, ast.Div, ast.MatMult)):
            if self._line_has_ignore(node.lineno, "mixed-dtype"):
                return
            ld = self._infer_expr_dtype(node.left)
            rd = self._infer_expr_dtype(node.right)
            if ld not in _FLOAT_DTYPES or rd not in _FLOAT_DTYPES:
                return
            if {ld, rd} == {"bfloat16", "float16"}:
                self._emit(
                    "MLX_MIXED_BF16_FP16",
                    "error",
                    node.lineno,
                    "Mixed `bfloat16` and `float16` arithmetic implicitly upcasts to `float32` on Apple Silicon; align both operands to matching native dtype.",
                )
            elif (
                "float32" in (ld, rd)
                and (ld in _LOW_FLOAT_DTYPES or rd in _LOW_FLOAT_DTYPES)
                and not (_is_explicit_cast(node.left) or _is_explicit_cast(node.right))
            ):
                self._emit(
                    "MLX_IMPLICIT_FP32_SCALE_UPCAST",
                    "error",
                    node.lineno,
                    f"Mixing `{ld}` and `{rd}` in binary op causes silent `float32` promotion; cast scales/arrays to matching `{ld if ld in _LOW_FLOAT_DTYPES else rd}`.",
                )

    def _fast_source_segment(self, node: ast.AST) -> str:
        """O(span) slice from pre-split ``self.lines`` avoiding ``ast.get_source_segment``'s O(file) splitlines."""
        lineno = getattr(node, "lineno", None)
        end_lineno = getattr(node, "end_lineno", None)
        col = getattr(node, "col_offset", None)
        end_col = getattr(node, "end_col_offset", None)
        if lineno is None or end_lineno is None or col is None or end_col is None:
            return ""
        n_lines = len(self.lines)
        if lineno < 1 or end_lineno > n_lines or end_lineno < lineno:
            return ""
        if lineno == end_lineno:
            return self.lines[lineno - 1].encode("utf-8")[col:end_col].decode("utf-8", errors="replace")
        parts = [self.lines[lineno - 1].encode("utf-8")[col:].decode("utf-8", errors="replace")]
        for ln in range(lineno, end_lineno - 1):
            parts.append(self.lines[ln])
        parts.append(self.lines[end_lineno - 1].encode("utf-8")[:end_col].decode("utf-8", errors="replace"))
        return "\n".join(parts)

    def _loop_iter_source(self, loop_node: ast.For) -> str:
        key = id(loop_node)
        cached = self._loop_iter_src_cache.get(key)
        if cached is None:
            cached = self._fast_source_segment(loop_node.iter)
            self._loop_iter_src_cache[key] = cached
        return cached

    def _is_layer_loop(self, loop_node: ast.AST) -> bool:
        if not isinstance(loop_node, ast.For):
            return False
        key = id(loop_node)
        cached = self._layer_loop_cache.get(key)
        if cached is None:
            iter_src = self._loop_iter_source(loop_node)
            cached = any(tok in iter_src for tok in ("layers", "NUM_LAYERS", "num_layers", "first_kv_shared"))
            self._layer_loop_cache[key] = cached
        return cached

    def _is_decode_or_chunk_loop(self, loop_node: ast.AST) -> bool:
        if not isinstance(loop_node, ast.For):
            return False
        fn_name = self.scope_stack[-1].lower()
        if any(tok in fn_name for tok in ("train", "qlora", "grpo", "loss", "grad", "export")):
            return False
        tgt_names: set[str] = set()
        if isinstance(loop_node.target, ast.Name):
            tgt_names.add(loop_node.target.id)
        elif isinstance(loop_node.target, (ast.Tuple, ast.List)):
            for elt in loop_node.target.elts:
                if isinstance(elt, ast.Name):
                    tgt_names.add(elt.id)
        iter_src = self._loop_iter_source(loop_node)
        has_decode_tgt = bool(tgt_names & {"_step", "step", "tok_idx", "draft_step", "chunk_idx"})
        has_decode_iter = any(
            tok in iter_src
            for tok in ("max_tokens", "max_steps", "eff_max", "thinking_budget", "draft_steps", "chunk_tokens", "chunk_size")
        )
        return has_decode_tgt or has_decode_iter

    def _is_setup_or_bench_fn(self) -> bool:
        fn_name = self.scope_stack[-1]
        return fn_name.startswith(
            ("attach_", "__init__", "warmup", "make_", "build_", "export_", "main", "bench", "_bench", "measure_", "test_")
        )

    def visit_Call(self, node: ast.Call) -> None:
        chain = _attr_chain(node.func)
        if chain in _SKIP_MSL_CALL_CHAINS:
            for arg in node.args:
                self._mark_subtree_skip_msl(arg)
            for kw in node.keywords:
                self._mark_subtree_skip_msl(kw.value)
        self.generic_visit(node)

        # 0. Optional CoreML / ANE Python builder AST checks (`--coreml`)
        if self.check_coreml_ast:
            self._check_coreml_call(node, chain)

        # 1. SDPA mask & Q/K/V dtype checks
        if chain in ("mx.fast.scaled_dot_product_attention", "scaled_dot_product_attention"):
            q_dt = self._infer_expr_dtype(_kw_arg(node, "q", 0))
            k_dt = self._infer_expr_dtype(_kw_arg(node, "k", 1))
            v_dt = self._infer_expr_dtype(_kw_arg(node, "v", 2))
            qkv_dts = [d for d in (q_dt, k_dt, v_dt) if d in _FLOAT_DTYPES]
            if len(set(qkv_dts)) > 1 and not self._line_has_ignore(node.lineno, "sdpa-dtype"):
                self._emit(
                    "MLX_SDPA_DTYPE_MISMATCH",
                    "error",
                    node.lineno,
                    f"SDPA Q/K/V have mismatched float dtypes ({q_dt}, {k_dt}, {v_dt}), forcing implicit FP32 promotion.",
                )

            mask_node = _kw_arg(node, "mask", 3)
            if mask_node is not None and not (
                isinstance(mask_node, ast.Constant) and (mask_node.value is None or mask_node.value == "causal")
            ):
                mdt = self._infer_expr_dtype(mask_node)
                if mdt in _INT_DTYPES and not self._line_has_ignore(node.lineno, "int-mask"):
                    self._emit(
                        "MLX_SDPA_INT_MASK",
                        "error",
                        node.lineno,
                        f"Integer SDPA mask (`{mdt}`) triggers silent `FP32` SDPA upcast (-36% throughput); use additive FP16 (`-65504.0`) or explicit FP16/BF16 mask.",
                    )
                elif mdt == "float32" and not self._line_has_ignore(node.lineno, "fp32-mask"):
                    self._emit(
                        "MLX_SDPA_FP32_MASK",
                        "error",
                        node.lineno,
                        "FP32 SDPA mask triggers silent `FP32` attention upcast; cast additive mask to `float16` (`-65504.0`) or `bfloat16`.",
                    )
                elif mdt == "bool" and not self._line_has_ignore(node.lineno, "bool-mask"):
                    sev: Severity = "error" if self.flag_bool_sdpa_as_error else "warning"
                    self._emit(
                        "MLX_SDPA_BOOL_MASK",
                        sev,
                        node.lineno,
                        "Boolean SDPA mask detected; prefer additive FP16 (`-65504.0`) or explicit FP16/BF16 mask (verify MLX 0.32.3+ M5 NAX array-mask behavior before keeping bool).",
                    )
                elif (
                    mdt in _LOW_FLOAT_DTYPES
                    and q_dt in _LOW_FLOAT_DTYPES
                    and mdt != q_dt
                    and not self._line_has_ignore(node.lineno, "sdpa-dtype")
                ):
                    self._emit(
                        "MLX_SDPA_DTYPE_MISMATCH",
                        "error",
                        node.lineno,
                        f"SDPA mask dtype (`{mdt}`) mismatches query dtype (`{q_dt}`), causing silent `FP32` upcast.",
                    )

        # 2. Metal kernel definitions and invocations
        if chain == "mx.fast.metal_kernel" and _kw_arg(node, "output_dtypes") is None and id(node) not in self._checked_metal_defs:
            str_map = self._cur_str_consts()
            out_names = _extract_str_list(_kw_arg(node, "output_names", 2), str_map, self._list_consts)
            src_node = _kw_arg(node, "source", 3)
            hdr_node = _kw_arg(node, "header", 4)
            src_text = _extract_const_str(src_node, str_map) if src_node is not None else ""
            hdr_text = _extract_const_str(hdr_node, str_map) if hdr_node is not None else ""
            if src_text and isinstance(node.func, ast.Attribute):
                self._checked_metal_defs.add(id(node))
                self._check_metal_kernel_source("<inline>", out_names, src_text, hdr_text or "", node.lineno)

        if _kw_arg(node, "output_dtypes") is not None and _kw_arg(node, "inputs") is not None:
            kern_info = None
            if isinstance(node.func, ast.Name):
                kern_info = self.metal_kernels.get(node.func.id)
            elif isinstance(node.func, ast.Call) and _attr_chain(node.func.func) == "mx.fast.metal_kernel":
                str_map = self._cur_str_consts()
                kern_info = {
                    "name": "<inline>",
                    "input_names": _extract_str_list(_kw_arg(node.func, "input_names", 1), str_map, self._list_consts),
                    "output_names": _extract_str_list(_kw_arg(node.func, "output_names", 2), str_map, self._list_consts),
                    "source": _extract_const_str(_kw_arg(node.func, "source", 3), str_map) or "",
                    "header": _extract_const_str(_kw_arg(node.func, "header", 4), str_map) or "",
                }
            self._check_metal_kernel_call(node, kern_info)

        # 3. Quantized matmul / gather_qmm mixed dtype (`scales` & `biases`), missing `lhs_indices`, & `sorted_indices`
        if chain in ("mx.gather_qmm", "mx.quantized_matmul"):
            x_dt = self._infer_expr_dtype(_kw_arg(node, "x", 0))
            s_dt = self._infer_expr_dtype(_kw_arg(node, "scales", 2))
            b_dt = self._infer_expr_dtype(_kw_arg(node, "biases", 3))
            if not self._line_has_ignore(node.lineno, "mixed-dtype"):
                for param_label, p_dt in (("scales", s_dt), ("biases", b_dt)):
                    if {x_dt, p_dt} == {"bfloat16", "float16"} or (
                        "float32" in (x_dt, p_dt) and (x_dt in _LOW_FLOAT_DTYPES or p_dt in _LOW_FLOAT_DTYPES)
                    ):
                        self._emit(
                            "MLX_IMPLICIT_FP32_SCALE_UPCAST",
                            "error",
                            node.lineno,
                            f"`{chain}` mixes activation `{x_dt}` and `{param_label}` `{p_dt}`; align scales/biases to activation dtype to prevent silent `FP32` promotion.",
                        )
                        break
            if chain == "mx.gather_qmm" and _kw_arg(node, "rhs_indices") is not None:
                if _kw_arg(node, "lhs_indices") is None and not self._line_has_ignore(node.lineno, "lhs-indices"):
                    self._emit(
                        "MLX_GATHER_QMM_MISSING_LHS",
                        "error",
                        node.lineno,
                        "`mx.gather_qmm` with `rhs_indices` and missing `lhs_indices` silently broadcasts every token across all experts.",
                    )
                sorted_node = _kw_arg(node, "sorted_indices")
                is_unsorted = sorted_node is None or (
                    isinstance(sorted_node, ast.Constant) and sorted_node.value is False
                )
                if is_unsorted and not self._line_has_ignore(node.lineno, "unsorted-qmm"):
                    self._emit(
                        "MLX_GATHER_QMM_UNSORTED_INDICES",
                        "warning",
                        node.lineno,
                        "`mx.gather_qmm` omits `sorted_indices=True`; for M >= 2 batched MoE routing, sort expert indices with `mx.argsort` and pass `sorted_indices=True` (+15-27%).",
                    )

        # 3b. Matrix multiplies (`mx.matmul`, `mx.addmm`) with conflicting known float dtypes
        if chain in ("mx.matmul", "mx.addmm") and not self._line_has_ignore(node.lineno, "mixed-dtype"):
            op_nodes = (
                [_kw_arg(node, "a", 0), _kw_arg(node, "b", 1)]
                if chain == "mx.matmul"
                else [_kw_arg(node, "c", 0), _kw_arg(node, "a", 1), _kw_arg(node, "b", 2)]
            )
            op_dts = [self._infer_expr_dtype(n) for n in op_nodes if n is not None]
            if len(op_dts) >= 2 and all(dt in _FLOAT_DTYPES for dt in op_dts):
                unique_dts = set(op_dts)
                if {"bfloat16", "float16"}.issubset(unique_dts):
                    self._emit(
                        "MLX_MIXED_BF16_FP16",
                        "error",
                        node.lineno,
                        f"`{chain}` mixes `bfloat16` and `float16` operands ({sorted(unique_dts)}), causing silent `FP32` GEMM upcast.",
                    )
                elif "float32" in unique_dts and any(dt in _LOW_FLOAT_DTYPES for dt in unique_dts):
                    f32_explicit = all(
                        _is_explicit_cast(n)
                        for n, dt in zip(op_nodes, op_dts)
                        if dt == "float32" and n is not None
                    )
                    if not f32_explicit:
                        target_dt = next(dt for dt in op_dts if dt in _LOW_FLOAT_DTYPES)
                        self._emit(
                            "MLX_IMPLICIT_FP32_SCALE_UPCAST",
                            "error",
                            node.lineno,
                            f"`{chain}` mixes `float32` and `{target_dt}` operands ({sorted(unique_dts)}); cast operands to matching `{target_dt}`.",
                        )

        # 4. Loop hazards (`mx.compile` inside loop; sync `mx.eval` / implicit host syncs inside loops)
        if self.check_loop_hazards and self.loop_stack:
            is_setup_or_bench = self._is_setup_or_bench_fn()
            if chain == "mx.compile" and not self._line_has_ignore(node.lineno, "compile"):
                self._emit(
                    "MLX_COMPILE_IN_LOOP",
                    "error",
                    node.lineno,
                    "`mx.compile` called inside a loop triggers repeated graph recompilation overhead; hoist outside the loop.",
                )
            elif chain == "mx.eval" and not self._line_has_ignore(node.lineno, "eval"):
                arg_names = [a.id for a in node.args if isinstance(a, ast.Name)]
                if any(a.startswith("off") or a in ("step", "i", "idx") for a in arg_names):
                    self._emit(
                        "MLX_SYNC_EVAL_OFFSET_IN_LOOP",
                        "error",
                        node.lineno,
                        f"Synchronous `mx.eval({', '.join(arg_names)})` on small scalar/offset inside loop introduces host-GPU sync stalls.",
                    )
                elif not is_setup_or_bench and any(self._is_layer_loop(lp) for lp in self.loop_stack):
                    self._emit(
                        "MLX_EVAL_IN_LAYER_LOOP",
                        "error",
                        node.lineno,
                        "Synchronous `mx.eval` inside a per-layer loop breaks graph fusion and introduces per-layer host-GPU sync stalls.",
                    )
                elif not is_setup_or_bench and any(isinstance(lp, ast.While) for lp in self.loop_stack):
                    self._emit(
                        "MLX_SYNC_EVAL_IN_WHILE_LOOP",
                        "warning",
                        node.lineno,
                        "Synchronous `mx.eval` inside `while` loop can stall device pipeline; consider `mx.async_eval` for pipelined decode steps.",
                    )
                elif not is_setup_or_bench and any(self._is_decode_or_chunk_loop(lp) for lp in self.loop_stack):
                    self._emit(
                        "MLX_SYNC_EVAL_IN_FOR_LOOP",
                        "warning",
                        node.lineno,
                        "Synchronous `mx.eval` inside decode/chunk `for` loop can stall device pipeline; pipeline with `mx.async_eval` or annotate `# guard: allow-eval` if host grammar requires sync.",
                    )
            elif not is_setup_or_bench:
                # Implicit host-GPU sync on tracked MLX arrays (`.item()`, `.tolist()`, `float(x)`, `int(x)`, `np.asarray(x)`)
                sync_target: ast.AST | None = None
                sync_desc = ""
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("item", "tolist") and not node.args:
                    sync_target = node.func.value
                    sync_desc = f".{node.func.attr}()"
                elif isinstance(node.func, ast.Name) and node.func.id in ("float", "int") and len(node.args) == 1:
                    sync_target = node.args[0]
                    sync_desc = f"{node.func.id}(...)"
                elif chain in ("np.asarray", "np.array") and node.args:
                    sync_target = node.args[0]
                    sync_desc = f"{chain}(...)"
                if (
                    sync_target is not None
                    and not self._line_has_ignore(node.lineno, "sync")
                    and any(self._is_layer_loop(lp) or isinstance(lp, ast.While) for lp in self.loop_stack)
                    and self._infer_expr_dtype(sync_target) is not None
                ):
                    self._emit(
                        "MLX_IMPLICIT_HOST_SYNC_IN_LOOP",
                        "warning",
                        node.lineno,
                        f"Implicit host-GPU synchronization via `{sync_desc}` on tracked MLX array inside tight loop stalls GPU pipeline.",
                    )

        # 5. Truncated `uint32` RNG in MLX benchmarks (`fs-xh68` / `fs-0bcx`)
        if chain == "mx.random.randint" and not self._line_has_ignore(node.lineno, "uint32-rng"):
            dt_node = _kw_arg(node, "dtype", 3)
            dt = _mx_dtype_from_node(dt_node, self._cur_sym_dtypes())
            if dt == "uint32":
                lo_val = self._eval_const_int(_kw_arg(node, "low", 0))
                hi_val = self._eval_const_int(_kw_arg(node, "high", 1))
                if lo_val is not None and hi_val is not None and 0 <= lo_val < hi_val < (1 << 32):
                    self._emit_once(
                        "MLX_BENCH_TRUNCATED_UINT32_RNG",
                        "error",
                        node.lineno,
                        f"`mx.random.randint({lo_val}, {hi_val}, ..., dtype=mx.uint32)` truncates upper bits (< 2^32) and biases LUT/bitplane benchmarks; use full 32-bit entropy (`mx.random.bits(shape)` or `rng.integers(0, 1 << 32, ..., dtype=np.uint32)`).",
                    )

        # 6. Curvature-weighted pre-Viterbi scale RMS init (`fs-xh68` / `fs-l50b`)
        if chain in ("mx.sqrt", "np.sqrt", "torch.sqrt", "math.sqrt") and not self._line_has_ignore(node.lineno, "ptq-rms"):
            sqrt_arg = node.args[0] if node.args else _kw_arg(node, "x", 0)
            div_pair = _unwrap_sqrt_div(sqrt_arg)
            if div_pair is not None:
                num_node, den_node = div_pair
                if _is_curv_sum_expr(den_node, self._curv_sum_vars):
                    inline_bad = _is_curv_weighted_wsq_sum(num_node)
                    lhs_names = self._assign_lhs_names.get(id(node), [])
                    lhs_is_viterbi_rms = any(
                        "om_weighted" in nm.lower() or "viterbi" in nm.lower() for nm in lhs_names
                    )
                    split_bad = (
                        isinstance(num_node, ast.Name)
                        and num_node.id in self._curv_wsq_sum_vars
                        and (self._in_viterbi_fn_stack[-1] or lhs_is_viterbi_rms)
                    )
                    if inline_bad or split_bad:
                        self._emit_once(
                            "PTQ_CURVATURE_WEIGHTED_PRE_VITERBI_RMS",
                            "error",
                            node.lineno,
                            "Curvature-weighted pre-Viterbi scale init `sqrt(sum(om * w^2) / sum(om))` collapses/inflates `sc0` on extreme-curvature columns (+70% OOD uMSE, +14.75 mnat ALL32 KL in fs-l50b); initialize pre-Viterbi `sc0` from unweighted `sqrt(mean(w^2))`.",
                        )


        # 7. Dynamic `getattr(fcntl|mmap, "F_RDADVISE..."|"MADV_FREE")` dead-end macOS API lookup
        if chain == "getattr" and len(node.args) >= 2:
            mod_arg, attr_arg = node.args[0], node.args[1]
            if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
                mod_name = mod_arg.id if isinstance(mod_arg, ast.Name) else (_attr_chain(mod_arg) or "")
                if mod_name in ("fcntl", "mmap", "os") or attr_arg.value in _DEAD_UMA_PURGEABLE_IDENTS:
                    self._emit_darwin_dead_api_ident(attr_arg.value, node.lineno)


def check_mlx_source(
    source: str,
    *,
    filename: str = "<memory>",
    flag_bool_sdpa_as_error: bool = False,
    check_loop_hazards: bool = True,
    expected_act_dtype: str | None = None,
    check_coreml_ast: bool = False,
) -> GuardReport:
    tree = ast.parse(source, filename=filename)
    checker = _MlxAstChecker(
        filename=filename,
        source=source,
        flag_bool_sdpa_as_error=flag_bool_sdpa_as_error,
        check_loop_hazards=check_loop_hazards,
        expected_act_dtype=expected_act_dtype,
        check_coreml_ast=check_coreml_ast,
    )
    checker.visit(tree)
    return GuardReport(findings=checker.findings)


def check_mlx_file(
    path: str | Path,
    *,
    flag_bool_sdpa_as_error: bool = False,
    check_loop_hazards: bool = True,
    expected_act_dtype: str | None = None,
    check_coreml_ast: bool = False,
) -> GuardReport:
    p = Path(path)
    return check_mlx_source(
        p.read_text(encoding="utf-8"),
        filename=str(p),
        flag_bool_sdpa_as_error=flag_bool_sdpa_as_error,
        check_loop_hazards=check_loop_hazards,
        expected_act_dtype=expected_act_dtype,
        check_coreml_ast=check_coreml_ast,
    )


def check_mlx_paths(
    paths: Sequence[str | Path],
    *,
    flag_bool_sdpa_as_error: bool = False,
    check_loop_hazards: bool = True,
    expected_act_dtype: str | None = None,
    check_coreml_ast: bool = False,
) -> GuardReport:
    report = GuardReport()
    for p in paths:
        path = Path(p)
        if path.suffix == ".mlpackage":
            continue
        if path.is_dir():
            for py in sorted(path.rglob("*.py")):
                report.extend(
                    check_mlx_file(
                        py,
                        flag_bool_sdpa_as_error=flag_bool_sdpa_as_error,
                        check_loop_hazards=check_loop_hazards,
                        expected_act_dtype=expected_act_dtype,
                        check_coreml_ast=check_coreml_ast,
                    )
                )
        else:
            report.extend(
                check_mlx_file(
                    path,
                    flag_bool_sdpa_as_error=flag_bool_sdpa_as_error,
                    check_loop_hazards=check_loop_hazards,
                    expected_act_dtype=expected_act_dtype,
                    check_coreml_ast=check_coreml_ast,
                )
            )
    return report


# ---------------------------------------------------------------------------
# Block / Grouped-Channel Quantization Divisibility Guard (CoreAI Pattern 7)
# ---------------------------------------------------------------------------


def check_divisibility(
    target: Any,
    axis: int,
    block_size: int,
    *,
    min_ndim: int = 2,
) -> dict[str, tuple[int, int]]:
    """Return layers/tensors whose `shape[axis]` is not divisible by `block_size`.

    Prevents CoreAI Pattern 7 silent compression skips (per-block quantization and
    per-grouped-channel palettization silently leave non-divisible layers uncompressed).

    Accepts:
      - a mapping `{name: shape_or_array}` (e.g. safetensors/npz weights dict or shape map),
      - a sequence of `(name, shape_or_array)` pairs, or
      - a module object exposing `.named_modules()` (PyTorch / MLX `nn.Module` style).

    Returns `{name: (offending_dim, block_size)}`.
    """
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    entries: list[tuple[str, tuple[int, ...]]] = []
    if isinstance(target, dict):
        items = list(target.items())
    elif hasattr(target, "named_modules") and callable(target.named_modules):
        items = []
        for name, mod in target.named_modules():
            w = getattr(mod, "weight", None)
            if w is not None and hasattr(w, "shape"):
                items.append((str(name), w))
    else:
        items = list(target)

    for name, obj in items:
        if isinstance(obj, (tuple, list)):
            shp = tuple(int(d) for d in obj)
        elif hasattr(obj, "shape"):
            shp = tuple(int(d) for d in obj.shape)
        else:
            continue
        if len(shp) < min_ndim:
            continue
        entries.append((str(name), shp))

    incompatible: dict[str, tuple[int, int]] = {}
    for name, shp in entries:
        eff_ax = axis if axis >= 0 else len(shp) + axis
        if eff_ax < 0 or eff_ax >= len(shp):
            continue
        dim = int(shp[eff_ax])
        if dim % bs != 0:
            incompatible[name] = (dim, bs)
    return incompatible


def _normalize_quant_format_token(fmt: Any) -> str:
    raw = getattr(fmt, "value", fmt)
    s = str(raw or "").strip().lower()
    if "." in s:
        s = s.rsplit(".", 1)[-1].strip()
    return s


def validate_export_quant_dtypes(
    quant_dtypes: Iterable[Any],
    *,
    export_backend: Any = "coreml",
) -> list[str]:
    """Return any ``ExportBackend.Torch``-only formats (``MXINT8``, ``INT6``, ``UINT6``) disallowed on ``export_backend``."""
    backend_tok = _normalize_quant_format_token(export_backend) or "coreml"
    if "torch" in backend_tok:
        return []
    disallowed = sorted({_normalize_quant_format_token(dt) for dt in quant_dtypes} & _TORCH_ONLY_QUANT_DTYPES)
    return disallowed


# ---------------------------------------------------------------------------
# CoreML MIL Program Static IR Inspector
# ---------------------------------------------------------------------------

def _mil_dtype_str(var: Any) -> str:
    from coremltools.converters.mil.mil import types

    if hasattr(var, "dtype"):
        return str(types.builtin_to_string(var.dtype))
    return ""


def _walk_mil_block(
    block: Any,
    *,
    fn_name: str,
    model_name: str,
    allow_fp32_ops: set[str],
    flag_add_fp16_cast: bool,
    warn_matmul_ane: bool,
    check_block_size: int | None,
    block_axis: int,
    findings: list[GuardFinding],
) -> None:
    for idx, op in enumerate(block.operations):
        op_type = str(getattr(op, "op_type", ""))
        op_name = str(getattr(op, "name", f"op_{idx}"))

        for sub_block in getattr(op, "blocks", ()) or ():
            _walk_mil_block(
                sub_block,
                fn_name=fn_name,
                model_name=model_name,
                allow_fp32_ops=allow_fp32_ops,
                flag_add_fp16_cast=flag_add_fp16_cast,
                warn_matmul_ane=warn_matmul_ane,
                check_block_size=check_block_size,
                block_axis=block_axis,
                findings=findings,
            )

        if op_type == "const":
            continue

        if flag_add_fp16_cast and (op_name.endswith("_cast_fp16") or any(str(o.name).endswith("_to_fp16") for o in op.outputs)):
            findings.append(
                GuardFinding(
                    rule_id="COREML_ADD_FP16_CAST_ARTIFACT",
                    severity="error",
                    file=model_name,
                    line=idx,
                    symbol=f"{fn_name}.{op_name}",
                    message=f"Op `{op_type}` (`{op_name}`) carries `common::add_fp16_cast` pass artifact; build MIL program natively in `types.fp16` or explicitly skip elementwise FP32 ops.",
                )
            )

        if op_type == "cast":
            out_dts = [_mil_dtype_str(o) for o in op.outputs]
            if "fp32" in out_dts:
                consumers_ok = bool(allow_fp32_ops) and all(
                    all(str(c_op.op_type) in allow_fp32_ops for c_op in getattr(o, "child_ops", ()))
                    and len(getattr(o, "child_ops", ())) > 0
                    for o in op.outputs
                )
                if not consumers_ok:
                    findings.append(
                        GuardFinding(
                            rule_id="COREML_UNINTENDED_FP32_CAST",
                            severity="error",
                            file=model_name,
                            line=idx,
                            symbol=f"{fn_name}.{op_name}",
                            message=f"Unexpected `cast(..., dtype='fp32')` on op `{op_name}` forces FP32 compute/CPU fallback.",
                        )
                    )
            elif flag_add_fp16_cast and "fp16" in out_dts and op_name.startswith("cast_"):
                findings.append(
                    GuardFinding(
                        rule_id="COREML_ADD_FP16_CAST_ENTRY",
                        severity="error",
                        file=model_name,
                        line=idx,
                        symbol=f"{fn_name}.{op_name}",
                        message=f"Auto-inserted entry `cast` `{op_name}` -> `fp16` indicates FP32 TensorSpec/program rewritten by `add_fp16_cast`.",
                    )
                )
            continue

        if warn_matmul_ane and op_type == "matmul":
            findings.append(
                GuardFinding(
                    rule_id="COREML_MATMUL_ANE_FALLBACK",
                    severity="warning",
                    file=model_name,
                    line=idx,
                    symbol=f"{fn_name}.{op_name}",
                    message=f"MIL op `matmul` (`{op_name}`) underperforms or falls off ANE; replace with 4D NCHW `conv` (1x1) on static buckets for peak ANE throughput.",
                )
            )

        if op_type not in allow_fp32_ops:
            for o in op.outputs:
                odt = _mil_dtype_str(o)
                if odt == "fp32":
                    findings.append(
                        GuardFinding(
                            rule_id="COREML_FP32_COMPUTE_OP",
                            severity="error",
                            file=model_name,
                            line=idx,
                            symbol=f"{fn_name}.{op_name}",
                            message=f"Compute op `{op_type}` outputs `fp32` tensor `{o.name}` instead of `fp16`/`bf16`.",
                        )
                    )

        if op_type == "scaled_dot_product_attention" and "attn_mask" in op.inputs:
            mdt = _mil_dtype_str(op.inputs["attn_mask"])
            if mdt and mdt not in ("fp16", "bf16"):
                findings.append(
                    GuardFinding(
                        rule_id="COREML_SDPA_MASK_NOT_FP16",
                        severity="error",
                        file=model_name,
                        line=idx,
                        symbol=f"{fn_name}.{op_name}",
                        message=f"CoreML `scaled_dot_product_attention` `attn_mask` has dtype `{mdt}` instead of `fp16`/`bf16`.",
                    )
                )

        # Check FP16/ANE subnormal `< 2^-14` eps/clamp constants on MIL IR ops
        if op_type == "rsqrt" and "x" in op.inputs and _mil_dtype_str(op.inputs["x"]) == "fp16":
            src_op = getattr(op.inputs["x"], "op", None)
            if src_op is not None and str(getattr(src_op, "op_type", "")) == "add":
                for in_key in ("y", "x"):
                    cand = src_op.inputs.get(in_key)
                    cval = getattr(cand, "val", None) if cand is not None else None
                    if cval is not None and _mil_dtype_str(cand) == "fp16":
                        try:
                            flat = [float(cval)] if getattr(cval, "size", 1) == 1 else []
                        except Exception:
                            flat = []
                        if flat and 0.0 <= flat[0] < _FP16_MIN_NORMAL:
                            findings.append(
                                GuardFinding(
                                    rule_id="COREML_ANE_SUBNORMAL_EPS",
                                    severity="error",
                                    file=model_name,
                                    line=idx,
                                    symbol=f"{fn_name}.{op_name}",
                                    message=f"FP16 MIL `rsqrt` (`{op_name}`) adds subnormal epsilon `{flat[0]:g}` (< 2^-14 = {_FP16_MIN_NORMAL:g}); ANE FTZ flushes `< 2^-14` to 0.",
                                )
                            )
                            break
        elif op_type == "clip" and "x" in op.inputs and _mil_dtype_str(op.inputs["x"]) == "fp16":
            alpha_var = op.inputs.get("alpha")
            aval = getattr(alpha_var, "val", None) if alpha_var is not None else None
            if aval is not None:
                try:
                    af = float(aval)
                except Exception:
                    af = None
                if af is not None and 0.0 < af < _FP16_MIN_NORMAL:
                    findings.append(
                        GuardFinding(
                            rule_id="COREML_ANE_SUBNORMAL_EPS",
                            severity="error",
                            file=model_name,
                            line=idx,
                            symbol=f"{fn_name}.{op_name}",
                            message=f"FP16 MIL `clip` (`{op_name}`) lower bound `alpha={af:g}` is below ANE normal floor `2^-14` ({_FP16_MIN_NORMAL:g}).",
                        )
                    )
        elif op_type == "layer_norm" and "x" in op.inputs and _mil_dtype_str(op.inputs["x"]) == "fp16":
            eps_var = op.inputs.get("epsilon")
            eval_v = getattr(eps_var, "val", None) if eps_var is not None else None
            if eval_v is not None:
                try:
                    ef = float(eval_v)
                except Exception:
                    ef = None
                if ef is not None and 0.0 <= ef < _FP16_MIN_NORMAL:
                    findings.append(
                        GuardFinding(
                            rule_id="COREML_ANE_SUBNORMAL_EPS",
                            severity="error",
                            file=model_name,
                            line=idx,
                            symbol=f"{fn_name}.{op_name}",
                            message=f"FP16 MIL `layer_norm` (`{op_name}`) `epsilon={ef:g}` is below ANE normal floor `2^-14` ({_FP16_MIN_NORMAL:g}).",
                        )
                    )

        # Check FP16 `-inf` overflowed attention mask constants in MIL IR ops
        if op_type in ("add", "select", "scaled_dot_product_attention"):
            for in_name, in_var in op.inputs.items():
                cval = getattr(in_var, "val", None)
                if cval is None or _mil_dtype_str(in_var) != "fp16":
                    continue
                try:
                    import numpy as _np

                    arr = _np.asarray(cval, dtype=_np.float32)
                    has_neginf = bool(_np.any(_np.isneginf(arr)))
                except Exception:
                    has_neginf = False
                if has_neginf:
                    findings.append(
                        GuardFinding(
                            rule_id="COREML_FP16_MASK_OVERFLOW",
                            severity="error",
                            file=model_name,
                            line=idx,
                            symbol=f"{fn_name}.{op_name}",
                            message=f"FP16 MIL `{op_type}` (`{op_name}`) input `{in_name}` contains `-inf` (overflowed `< -65504.0`); use finite `-40000.0` (or `-10000.0`) for ANE softmax.",
                        )
                    )
                    break

        # Optional CoreAI Pattern 7 block/group-size divisibility check on static conv/linear/matmul weights
        if check_block_size is not None and op_type in ("conv", "linear", "matmul"):
            w_key = "weight" if "weight" in op.inputs else ("y" if "y" in op.inputs else None)
            w_var = op.inputs.get(w_key) if w_key is not None else None
            w_val = getattr(w_var, "val", None) if w_var is not None else None
            w_op_type = str(getattr(getattr(w_var, "op", None), "op_type", ""))
            is_static_weight = w_val is not None or w_op_type == "const" or w_op_type.startswith("constexpr")
            w_shape = getattr(w_val, "shape", None) if w_val is not None else (getattr(w_var, "shape", None) if is_static_weight else None)
            if w_shape is not None:
                try:
                    shp = tuple(int(d) for d in w_shape)
                except (TypeError, ValueError):
                    shp = ()
                is_depthwise_conv = False
                if op_type == "conv" and len(shp) >= 2 and shp[1] == 1:
                    grp_var = op.inputs.get("groups")
                    grp_val = getattr(grp_var, "val", None) if grp_var is not None else None
                    try:
                        is_depthwise_conv = grp_val is not None and int(grp_val) > 1
                    except (TypeError, ValueError):
                        is_depthwise_conv = False
                if shp and not is_depthwise_conv:
                    if op_type == "matmul" and len(shp) > 2 and w_op_type == "const":
                        # 3D/4D `matmul(..., const)` leading dims are batch/head broadcast dims (e.g. causal tril masks),
                        # not weight channels; only flag if compressed (`constexpr*`) or 2D weight matrix.
                        eff_ax = -1
                        skip_matmul_const_mask = True
                    else:
                        eff_ax = block_axis if block_axis >= 0 else len(shp) + block_axis
                        skip_matmul_const_mask = False
                    if not skip_matmul_const_mask and 0 <= eff_ax < len(shp) and (shp[eff_ax] % int(check_block_size) != 0):
                        findings.append(
                            GuardFinding(
                                rule_id="COREML_QUANT_BLOCK_NOT_DIVISIBLE",
                                severity="error",
                                file=model_name,
                                line=idx,
                                symbol=f"{fn_name}.{op_name}",
                                message=f"MIL `{op_type}` (`{op_name}`) weight shape {shp} axis {block_axis} (dim={shp[eff_ax]}) is not divisible by block_size={check_block_size} (CoreAI Pattern 7 silent compression skip).",
                            )
                        )


def check_coreml_mil_program(
    program: Any,
    *,
    model_name: str = "<mil_program>",
    require_fp16_io: bool = True,
    allow_fp32_ops: Iterable[str] = (),
    flag_add_fp16_cast: bool = True,
    warn_matmul_ane: bool = True,
    check_block_size: int | None = None,
    block_axis: int = 0,
) -> GuardReport:
    """Inspect a `coremltools.converters.mil.Program` for FP32 casts, `add_fp16_cast`, non-FP16 ops, `matmul` ANE warnings, and optional block-size divisibility."""
    findings: list[GuardFinding] = []
    allowed = set(allow_fp32_ops)

    for fn_name, fn in program.functions.items():
        if require_fp16_io:
            for inp_name, inp_var in fn.inputs.items():
                dt = _mil_dtype_str(inp_var)
                if dt == "fp32":
                    findings.append(
                        GuardFinding(
                            rule_id="COREML_NON_FP16_INPUT",
                            severity="error",
                            file=model_name,
                            line=0,
                            symbol=f"{fn_name}.{inp_name}",
                            message=f"MIL function input `{inp_name}` has dtype `fp32`; expected `fp16`/`bf16`.",
                        )
                    )
            for out_var in fn.outputs:
                dt = _mil_dtype_str(out_var)
                if dt == "fp32":
                    findings.append(
                        GuardFinding(
                            rule_id="COREML_NON_FP16_OUTPUT",
                            severity="error",
                            file=model_name,
                            line=0,
                            symbol=f"{fn_name}.{out_var.name}",
                            message=f"MIL function output `{out_var.name}` has dtype `fp32`; expected `fp16`/`bf16`.",
                        )
                    )

        _walk_mil_block(
            fn,
            fn_name=str(fn_name),
            model_name=model_name,
            allow_fp32_ops=allowed,
            flag_add_fp16_cast=flag_add_fp16_cast,
            warn_matmul_ane=warn_matmul_ane,
            check_block_size=check_block_size,
            block_axis=block_axis,
            findings=findings,
        )

    return GuardReport(findings=findings)


def _resolve_mil_program(mlmodel: Any) -> Any:
    """Return `mlmodel._mil_program`, or reconstruct PyMIL from a saved `mlProgram` `.mlpackage`."""
    prog = getattr(mlmodel, "_mil_program", None)
    if prog is not None:
        return prog
    get_spec = getattr(mlmodel, "get_spec", None)
    if callable(get_spec):
        spec = get_spec()
        if spec is not None and spec.WhichOneof("Type") == "mlProgram":
            from coremltools.converters.mil.frontend.milproto import load as milproto_load

            weights_dir = getattr(mlmodel, "weights_dir", None) or ""
            return milproto_load.load(
                spec,
                specification_version=int(spec.specificationVersion),
                file_weights_dir=str(weights_dir),
            )
    return None


def check_coreml_model(
    mlmodel: Any,
    *,
    model_name: str = "<mlmodel>",
    require_fp16_io: bool = True,
    allow_fp32_ops: Iterable[str] = (),
    flag_add_fp16_cast: bool = True,
    warn_matmul_ane: bool = True,
    check_block_size: int | None = None,
    block_axis: int = 0,
) -> GuardReport:
    """Inspect a converted or loaded `ct.models.MLModel` statically without loading onto ANE/GPU."""
    prog = _resolve_mil_program(mlmodel)
    if prog is None:
        raise ValueError("MLModel has no MIL program; convert with `convert_to='mlprogram'` and `skip_model_load=True`.")
    return check_coreml_mil_program(
        prog,
        model_name=model_name,
        require_fp16_io=require_fp16_io,
        allow_fp32_ops=allow_fp32_ops,
        flag_add_fp16_cast=flag_add_fp16_cast,
        warn_matmul_ane=warn_matmul_ane,
        check_block_size=check_block_size,
        block_axis=block_axis,
    )


def check_coreml_paths(
    paths: Sequence[str | Path],
    *,
    require_fp16_io: bool = True,
    allow_fp32_ops: Iterable[str] = (),
    flag_add_fp16_cast: bool = True,
    warn_matmul_ane: bool = True,
    check_block_size: int | None = None,
    block_axis: int = 0,
) -> GuardReport:
    """Scan `.mlpackage` files (or directories containing them) with `check_coreml_model`."""
    report = GuardReport()
    mlpackages: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.suffix == ".mlpackage" and path.exists():
            mlpackages.append(path)
        elif path.is_dir():
            mlpackages.extend(sorted(path.rglob("*.mlpackage")))
    if not mlpackages:
        return report

    try:
        import coremltools as ct
    except ImportError:
        for pkg in mlpackages:
            report.findings.append(
                GuardFinding(
                    rule_id="COREML_TOOLS_MISSING",
                    severity="warning",
                    file=str(pkg),
                    line=0,
                    symbol="<coreml>",
                    message="coremltools is not installed; skipping `.mlpackage` MIL inspection.",
                )
            )
        return report

    for pkg in mlpackages:
        try:
            mlmodel = ct.models.MLModel(str(pkg), skip_model_load=True)
            prog = _resolve_mil_program(mlmodel)
            if prog is not None:
                report.extend(
                    check_coreml_mil_program(
                        prog,
                        model_name=str(pkg),
                        require_fp16_io=require_fp16_io,
                        allow_fp32_ops=allow_fp32_ops,
                        flag_add_fp16_cast=flag_add_fp16_cast,
                        warn_matmul_ane=warn_matmul_ane,
                        check_block_size=check_block_size,
                        block_axis=block_axis,
                    )
                )
        except Exception as exc:
            report.findings.append(
                GuardFinding(
                    rule_id="COREML_LOAD_ERROR",
                    severity="error",
                    file=str(pkg),
                    line=0,
                    symbol="<coreml>",
                    message=f"Failed to inspect `.mlpackage`: {type(exc).__name__}: {exc}",
                )
            )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static MLX / Metal 4 / CoreML MIL IR & dtype regression guard")
    parser.add_argument("paths", nargs="+", help="Python files, directories, or `.mlpackage` bundles to scan")
    parser.add_argument("--strict-bool-mask", action="store_true", help="Treat bool SDPA masks as errors")
    parser.add_argument("--act-dtype", choices=("float16", "bfloat16"), default=None, help="Expected activation dtype")
    parser.add_argument(
        "--coreml",
        action="store_true",
        help="Enable CoreML MIL inspection on `.mlpackage` paths and ANE FP16 AST checks (`mb.matmul`, `<2^-14` eps, `<-65504` masks, uncast float literals)",
    )
    parser.add_argument(
        "--check-block-size",
        type=int,
        default=None,
        help="Require static MIL conv/linear/matmul weights to be divisible by N (Pattern 7 guard).",
    )
    parser.add_argument(
        "--block-axis",
        type=int,
        default=0,
        help="Axis index checked by --check-block-size (default: 0).",
    )
    args = parser.parse_args(argv)

    rep = check_mlx_paths(
        args.paths,
        flag_bool_sdpa_as_error=args.strict_bool_mask,
        expected_act_dtype=args.act_dtype,
        check_coreml_ast=args.coreml,
    )
    if args.coreml:
        rep.extend(
            check_coreml_paths(
                args.paths,
                check_block_size=args.check_block_size,
                block_axis=args.block_axis,
            )
        )

    for f in rep.findings:
        print(f.format())
    print(f"Summary: {len(rep.errors)} errors, {len(rep.warnings)} warnings")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
