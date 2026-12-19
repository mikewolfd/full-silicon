"""Pure-CPU tests for `fs-wrc4`:
- Part A: Byte-bounded `pass_disk_cache` in `FastQwen4RollingEngine` across 16 / 24 / 48 GB profiles.
- Part B: Eager RAM + L2 `PrefixTree` wiring in `Qwen4RollingSlotBackend` (dense & `fs-kbvx` placement-sparse,
  0.0 ULP cold-vs-warm parity, atomic QSA+GDN rollback, `HARD_MAX_PINNED_RATIO`, format fail-closed).
- Part C: `FastQwen3Engine._restore_prefix_into_rolling_slot` + atomic KV+GDN publish in `Qwen3RollingSlotBackend`
  (RAM + L2 disk, 0.0 ULP cold-vs-warm parity, `cache_read_input_tokens`, format fail-closed).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import replace
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("FAST_SILICON_CPU_ONLY", "1")

mx = pytest.importorskip("mlx.core")

from fast_shared.cache_usage import READ_FIELDS, cache_count
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import (
    HARD_MAX_PINNED_RATIO,
    ROOT_KEY,
    PrefixMatch,
    PrefixTree,
    chain_key,
    recommended_prefix_budget_bytes,
)
from fast_shared.rolling_server import (
    ContinuousStreamingDispatcher,
    Qwen3RollingSlotBackend,
    Qwen4RollingSlotBackend,
    _has_active_prefix_tree_writer,
    build_rolling_slot_backend,
)
import fast_shared.sparse_kv as skv
from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SparseKvCapabilities,
    SparseKvPagePool,
)


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    skv.reset_sparse_kv_probe_cache()
    mx.random.seed(41)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)
        skv.reset_sparse_kv_probe_cache()


# ---------------------------------------------------------------------------
# Physical-Page-Accurate CPU Mock for Metal 4 Placement Sparse (`fs-kbvx`)
# ---------------------------------------------------------------------------

_MX_DTYPES = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "uint32": mx.uint32,
    "int8": mx.int8,
    "uint8": mx.uint8,
}
_NP_RAW_DTYPES = {
    "bfloat16": np.uint16,
    "float16": np.uint16,
    "uint32": np.uint32,
    "int8": np.int8,
    "uint8": np.uint8,
}


def _arr_to_raw_bytes(arr: Any, dtype_name: str) -> bytes:
    if dtype_name in ("bfloat16", "float16"):
        u16 = np.asarray(arr.view(mx.uint16))
        return np.ascontiguousarray(u16).tobytes()
    return np.ascontiguousarray(np.asarray(arr)).tobytes()


def _raw_bytes_to_arr(raw: bytes, shape: tuple[int, ...], dtype_name: str) -> Any:
    np_dt = _NP_RAW_DTYPES[dtype_name]
    arr_np = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
    if dtype_name == "bfloat16":
        return mx.array(arr_np, dtype=mx.uint16).view(mx.bfloat16)
    if dtype_name == "float16":
        return mx.array(arr_np, dtype=mx.uint16).view(mx.float16)
    return mx.array(arr_np, dtype=_MX_DTYPES[dtype_name])


class _MlxPhysicalPageMockBackend:
    """Physical-page-accurate CPU mock of `_fast_sparse_kv_ext` for `BatchQSAKVCache`."""

    def __init__(self, *, page_size_bytes: int = 4096) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, Any] = {}
        self.alias_fences = 0
        self.scatter_prefill_calls = 0
        self.scatter_decode_calls = 0

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
        cid = self._next_ctx
        self._next_ctx += 1
        sp = max(1, min(int(slab_pages), max(1, int(max_phys_pages))))
        self._ctxs[cid] = {
            "max_phys_pages": int(max_phys_pages),
            "slab_pages": sp,
            "allocated_slabs": set(),
            "phys_mem": np.zeros(
                (max(1, int(max_phys_pages)), self._page_size_bytes), dtype=np.uint8
            ),
            "vbufs": {},
            "next_buf": 0,
            "destroyed": False,
        }
        return cid

    def destroy_ctx(self, ctx_ptr: int) -> None:
        c = self._ctxs[ctx_ptr]
        c["destroyed"] = True
        c["allocated_slabs"].clear()
        for vb in c["vbufs"].values():
            arr_id = vb.get("arr_id")
            if arr_id is not None:
                self._arr_to_buf.pop(arr_id, None)
                self._keep_arrays.pop(arr_id, None)
        c["vbufs"].clear()

    def destroy_ctx_nosync(self, ctx_ptr: int) -> None:
        self.destroy_ctx(ctx_ptr)

    def supports_placement_sparse(self, ctx_ptr: int) -> bool:
        return True

    def same_as_default_device(self, ctx_ptr: int) -> bool:
        return True

    def page_size_bytes(self, ctx_ptr: int) -> int:
        return self._page_size_bytes

    def allocated_slab_count(self, ctx_ptr: int) -> int:
        return len(self._ctxs[ctx_ptr]["allocated_slabs"])

    def heap_size_bytes(self, ctx_ptr: int) -> int:
        c = self._ctxs[ctx_ptr]
        sp = c["slab_pages"]
        total_pages = sum(
            min(sp, max(0, c["max_phys_pages"] - s * sp)) for s in c["allocated_slabs"]
        )
        return total_pages * self._page_size_bytes

    def release_slab(self, ctx_ptr: int, slab_id: int, sync_reclaim: bool) -> None:
        self._ctxs[ctx_ptr]["allocated_slabs"].discard(int(slab_id))

    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
        return 0

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[ctx_ptr]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {
            "n_pages": int(n_pages),
            "v2p": {},
            "shape": None,
            "dtype_name": None,
            "arr_id": None,
        }
        return bid, 0, 0x200000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        vb = self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)
        if vb is not None and vb.get("arr_id") is not None:
            self._arr_to_buf.pop(vb["arr_id"], None)
            self._keep_arrays.pop(vb["arr_id"], None)

    def _materialize_vbuf(self, ctx_ptr: int, buf_id: int) -> Any:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        n_pages = vb["n_pages"]
        raw = np.zeros((n_pages, self._page_size_bytes), dtype=np.uint8)
        for vp, pp in vb["v2p"].items():
            raw[vp] = c["phys_mem"][pp]
        shape = vb["shape"]
        dtype_name = vb["dtype_name"]
        n_bytes = int(np.prod(shape)) * np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        arr = _raw_bytes_to_arr(raw.reshape(-1)[:n_bytes].tobytes(), shape, dtype_name)
        old_id = vb.get("arr_id")
        if old_id is not None:
            self._arr_to_buf.pop(old_id, None)
            self._keep_arrays.pop(old_id, None)
        new_id = id(arr)
        vb["arr_id"] = new_id
        self._arr_to_buf[new_id] = (ctx_ptr, int(buf_id))
        self._keep_arrays[new_id] = arr
        return arr

    def map_pages(
        self,
        ctx_ptr: int,
        buf_id: int,
        vp: Sequence[int],
        pp: Sequence[int],
        sync_mode: int,
    ) -> None:
        del sync_mode
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            vi, pi = int(v), int(p)
            c["allocated_slabs"].add(pi // sp)
            vb["v2p"][vi] = pi

    def commit_map_fence(self, ctx_ptr: int) -> None:
        del ctx_ptr

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        del ctx_ptr

    def unmap_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int
    ) -> None:
        del sync_mode
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        for v in vp:
            vb["v2p"].pop(int(v), None)

    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: Any,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int] = (),
    ) -> None:
        del src_arr, old_phys_pages
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, dp in zip(src_vpages, dst_phys_pages):
            vpi, dpi = int(vp), int(dp)
            old_p = vb["v2p"][vpi]
            c["allocated_slabs"].add(dpi // sp)
            c["phys_mem"][dpi] = c["phys_mem"][old_p].copy()
            vb["v2p"][vpi] = dpi

    def wrap_sparse_buffer(
        self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
    ) -> Any:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        vb["shape"] = tuple(int(d) for d in shape)
        vb["dtype_name"] = str(dtype_name)
        return self._materialize_vbuf(ctx_ptr, int(buf_id))

    def _scatter_into_buf(
        self,
        dst_arr: Any,
        src_arr: Any,
        slot_ids: Sequence[int],
        pos_ids: Sequence[int],
        valid_lens: Sequence[int] | None,
        *,
        src_is_bthd: bool,
        dst_is_bhtd: bool,
    ) -> Any:
        assert not dst_is_bhtd
        ctx_ptr, buf_id = self._arr_to_buf[id(dst_arr)]
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][buf_id]
        shape = vb["shape"]
        dtype_name = vb["dtype_name"]
        b_slots, cap_aligned, n_kv, d_plane = shape
        itemsize = np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        tok_bytes = n_kv * d_plane * itemsize
        tpp = self._page_size_bytes // tok_bytes
        pages_per_slot = cap_aligned // tpp

        src_bthd = src_arr if src_is_bthd else src_arr.transpose(0, 2, 1, 3)
        s_len = int(src_bthd.shape[1])
        src_bytes = np.frombuffer(
            _arr_to_raw_bytes(src_bthd, dtype_name), dtype=np.uint8
        ).reshape(int(src_bthd.shape[0]), s_len, tok_bytes)

        for r, (sid, p0) in enumerate(zip(slot_ids, pos_ids)):
            vi = s_len if valid_lens is None else int(valid_lens[r])
            assert 0 <= sid < b_slots
            for t in range(vi):
                pos = int(p0) + t
                lp, off_in_page = divmod(pos, tpp)
                vp = sid * pages_per_slot + lp
                assert vp in vb["v2p"], f"Unmapped sparse write at slot={sid} pos={pos} vp={vp}"
                pp = vb["v2p"][vp]
                b0 = off_in_page * tok_bytes
                c["phys_mem"][pp, b0 : b0 + tok_bytes] = src_bytes[r, t]
        return self._materialize_vbuf(ctx_ptr, buf_id)

    def scatter_prefill(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        start_pos: int,
        valid_lens: Any | None = None,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        self.scatter_prefill_calls += 1
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids))]
        vlens = (
            None
            if valid_lens is None
            else [int(x) for x in (valid_lens.tolist() if hasattr(valid_lens, "tolist") else list(valid_lens))]
        )
        pos_ids = [int(start_pos)] * len(sids)
        k_out = self._scatter_into_buf(
            k_dst, k_src, sids, pos_ids, vlens, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        if single_buffer:
            return k_out, None
        v_out = self._scatter_into_buf(
            v_dst, v_src, sids, pos_ids, vlens, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        return k_out, v_out

    def scatter_decode(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        pos_ids: Any,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        self.scatter_decode_calls += 1
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids))]
        pids = [int(x) for x in (pos_ids.tolist() if hasattr(pos_ids, "tolist") else list(pos_ids))]
        k_out = self._scatter_into_buf(
            k_dst, k_src, sids, pids, None, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        if single_buffer:
            return k_out, None
        v_out = self._scatter_into_buf(
            v_dst, v_src, sids, pids, None, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        return k_out, v_out

    def alias_fence(self, ctx_ptr: int, a: Any, b: Any) -> tuple[Any, Any]:
        self.alias_fences += 1
        _, bid_a = self._arr_to_buf[id(a)]
        a_out = self._materialize_vbuf(ctx_ptr, bid_a)
        if a is b:
            return a_out, a_out
        _, bid_b = self._arr_to_buf[id(b)]
        b_out = self._materialize_vbuf(ctx_ptr, bid_b)
        return a_out, b_out


# ---------------------------------------------------------------------------
# Self-Contained Toy Builders for Qwen4 and Qwen3
# ---------------------------------------------------------------------------

class _ToyIntTokenizer:
    """Reversible integer-token tokenizer (`"4 5 6"` <-> `[4, 5, 6]`) with zero external assets."""

    def __init__(self, vocab_size: int = 128, *, eos_token_id: int = 1, bos_token_id: int = 2) -> None:
        self.vocab_size = int(vocab_size)
        self.mapped_vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_token_id)
        self.endoftext_id = int(eos_token_id)
        self.bos_token_id = int(bos_token_id)
        self.stop_token_ids = frozenset({self.eos_token_id})
        self.backend_tokenizer = SimpleNamespace(
            get_vocab_size=lambda with_added_tokens=True: self.vocab_size
        )

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for tok in str(text).split():
            if tok.isdigit():
                out.append(max(2, int(tok) % self.vocab_size))
            else:
                out.append(2 + (sum(ord(c) for c in tok) % (self.vocab_size - 2)))
        return out or [self.bos_token_id]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        parts = []
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t == self.eos_token_id:
                continue
            parts.append(f"t{t} ")
        return "".join(parts)

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = None,
    ) -> list[int]:
        del tokenize, add_generation_prompt, enable_thinking, reasoning_effort, preserve_thinking
        joined = " ".join(str(m.get("content") or "") for m in messages)
        return self.encode(joined)


def _build_toy_qwen4_model(
    *,
    vocab_size: int = 128,
    seed: int = 131,
    with_ple: bool = True,
    layer_types: list[str] | None = None,
) -> Any:
    from fast_qwen4 import Qwen4Config, Qwen4LanguageModel

    mx.random.seed(seed)
    lt = list(layer_types) if layer_types is not None else ["linear_attention", "full_attention"]
    cfg = Qwen4Config(
        hidden_size=64,
        vocab_size=vocab_size,
        num_hidden_layers=len(lt),
        layer_types=lt,
        hc_lowrank=32,
        ple_layer_ids=[0] if with_ple else [],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        eos_token_id=1,
        bos_token_id=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    m = Qwen4LanguageModel(cfg)
    m.apply(lambda w: w.astype(mx.bfloat16))
    mx.eval(m.parameters())
    # Materialize any lazy non-parameter buffers (RoPE/PLE/indexer tables) on loading thread before worker threads run.
    warm_cache = m.make_rolling_cache(16, 1, gdn_state_mode="fp32", kv_mode="bf16")
    warm_out = m.forward_streams(mx.array([[2]], dtype=mx.int32), warm_cache, host_token_ids=np.array([[2]], dtype=np.int32), slot_ids=(0,))
    mx.eval(warm_out)
    return m


def _build_toy_qwen3_model(
    *,
    vocab_size: int = 128,
    seed: int = 61,
    layer_types: list[str] | None = None,
) -> Any:
    from fast_qwen3 import FastQwen3Model, Qwen3Config

    # Default 3 layers so layer 1 is NOT layer-0 FP32-protected and exercises int8_ef4/int8_blk32!
    lt = (
        list(layer_types)
        if layer_types is not None
        else ["linear_attention", "linear_attention", "full_attention"]
    )
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=len(lt),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        layer_types=lt,
        tie_word_embeddings=True,
    )
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def r_w(out_d: int, in_d: int) -> Any:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> Any:
        return (mx.ones((dim,), dtype=mx.float32) + mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16)

    w: dict[str, Any] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": r_n(h),
    }
    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        w[f"{px}.input_layernorm.weight"] = r_n(h)
        w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(
                mx.bfloat16
            )
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)
        mpx = f"{px}.mlp"
        w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.down_proj.weight"] = r_w(h, inter)
    mx.eval(*w.values())
    model = FastQwen3Model(cfg, w)
    # Materialize lazy non-parameter buffers (RoPE inv_freq / GDN constants) on loading thread before worker threads run.
    from fast_qwen3.rolling import RollingHybridCache

    warm_c = RollingHybridCache(model, b_slots=1, cap=16, gdn_state_mode="fp32")
    warm_h = warm_c.prefill_slots([0], [[2]], start_positions=[0])
    mx.eval(warm_h, *warm_c.state_arrays())
    warm_c.close()
    return model


# ---------------------------------------------------------------------------
# Part A: Byte-Bounded `pass_disk_cache` Across 16 / 24 / 48 GB Profiles
# ---------------------------------------------------------------------------

def test_part_a_pass_disk_cache_byte_caps_16_24_48gb_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Part A: Verify `pass_disk_cache` enforces `<= 1` snap on 16 GB and byte caps on 16/24/48 GB."""
    import fast_qwen4.rolling as q4_roll

    tok = _ToyIntTokenizer()
    model = _build_toy_qwen4_model(with_ple=False)

    def _make_match(tag: str, nbytes: int) -> PrefixMatch:
        return PrefixMatch(
            keys=(tag,),
            chunks=(b"x" * (nbytes // 2),),
            snapshot={"blob": b"y" * (nbytes - nbytes // 2)},
            reused_tokens=256,
            disk_tokens=256,
        )

    def _make_rolling_for_host(host_gib: int, *, prefix_budget_bytes: int | None = None) -> q4_roll.FastQwen4RollingEngine:
        host_b = host_gib << 30
        monkeypatch.setattr(q4_roll, "host_phys_memory_bytes", lambda default=0: host_b)
        monkeypatch.setattr(q4_roll, "host_phys_memory_gib", lambda default=0.0: float(host_gib))
        eng = SimpleNamespace(model=model, tokenizer=tok, prefill_chunk_size=256)
        return q4_roll.FastQwen4RollingEngine(
            eng,  # type: ignore[arg-type]
            b_slots=1,
            prefix_budget_bytes=prefix_budget_bytes,
            ple_cache_bytes=0,
            resident_weight_gib=1.0,
        )

    mib = 1 << 20

    # 1) 16 GB host: recommended_prefix_budget_bytes = 128 MiB AND hard cap <= 1 deserialized snap!
    re16 = _make_rolling_for_host(16)
    max_e16, max_b16 = re16._pass_disk_cache_limits()
    assert max_e16 == 1
    assert max_b16 == recommended_prefix_budget_bytes(16 << 30) == 128 * mib

    cache16: OrderedDict[str, PrefixMatch] = OrderedDict()
    bytes16: dict[str, int] = {}
    assert re16._put_pass_disk_match(cache16, bytes16, "k1", _make_match("k1", 40 * mib)) is True
    assert list(cache16.keys()) == ["k1"]
    assert sum(bytes16.values()) == 40 * mib
    # Second 40 MiB snap fits byte budget (80 <= 128 MiB), yet 16 GB hard-caps at <= 1 snap!
    assert re16._put_pass_disk_match(cache16, bytes16, "k2", _make_match("k2", 40 * mib)) is True
    assert list(cache16.keys()) == ["k2"]
    assert len(cache16) == 1 and sum(bytes16.values()) == 40 * mib
    # Oversize 200 MiB 32K snap (> 128 MiB) must NOT be pinned across decode and clears stale snap.
    assert re16._put_pass_disk_match(cache16, bytes16, "k_big", _make_match("k_big", 200 * mib)) is False
    assert len(cache16) == 0 and sum(bytes16.values()) == 0

    # 2) 24 GB host: recommended_prefix_budget_bytes = 128 MiB, up to 4 entries bounded by 128 MiB.
    re24 = _make_rolling_for_host(24)
    max_e24, max_b24 = re24._pass_disk_cache_limits()
    assert max_e24 == 4
    assert max_b24 == recommended_prefix_budget_bytes(24 << 30) == 128 * mib

    cache24: OrderedDict[str, PrefixMatch] = OrderedDict()
    bytes24: dict[str, int] = {}
    assert re24._put_pass_disk_match(cache24, bytes24, "a", _make_match("a", 50 * mib)) is True
    assert re24._put_pass_disk_match(cache24, bytes24, "b", _make_match("b", 50 * mib)) is True
    assert list(cache24.keys()) == ["a", "b"] and sum(bytes24.values()) == 100 * mib
    # Touch 'a' so 'b' becomes LRU, then insert 50 MiB 'c' (150 > 128 MiB -> evicts 'b').
    cache24.move_to_end("a")
    assert re24._put_pass_disk_match(cache24, bytes24, "c", _make_match("c", 50 * mib)) is True
    assert list(cache24.keys()) == ["a", "c"] and sum(bytes24.values()) == 100 * mib <= max_b24
    # Oversize 150 MiB snap rejected cleanly without exceeding 128 MiB.
    assert re24._put_pass_disk_match(cache24, bytes24, "big", _make_match("big", 150 * mib)) is False
    assert sum(bytes24.values()) <= max_b24

    # 3) 48 GB host: recommended_prefix_budget_bytes = 512 MiB, up to 4 entries bounded by 512 MiB.
    re48 = _make_rolling_for_host(48)
    max_e48, max_b48 = re48._pass_disk_cache_limits()
    assert max_e48 == 4
    assert max_b48 == recommended_prefix_budget_bytes(48 << 30) == 512 * mib

    cache48: OrderedDict[str, PrefixMatch] = OrderedDict()
    bytes48: dict[str, int] = {}
    for idx in range(5):
        assert re48._put_pass_disk_match(cache48, bytes48, f"s{idx}", _make_match(f"s{idx}", 100 * mib)) is True
    assert list(cache48.keys()) == ["s1", "s2", "s3", "s4"]
    assert len(cache48) == 4 and sum(bytes48.values()) == 400 * mib <= max_b48

    # Three 200 MiB snaps exceed 512 MiB -> LRU evicted to 2 snaps (400 MiB <= 512 MiB).
    cache48.clear()
    bytes48.clear()
    for idx in range(3):
        assert re48._put_pass_disk_match(cache48, bytes48, f"m{idx}", _make_match(f"m{idx}", 200 * mib)) is True
    assert list(cache48.keys()) == ["m1", "m2"]
    assert sum(bytes48.values()) == 400 * mib <= max_b48

    # 4) Explicit engine `prefix_budget_bytes` overrides host default cleanly.
    re_exp = _make_rolling_for_host(48, prefix_budget_bytes=64 * mib)
    assert re_exp._pass_disk_cache_limits() == (4, 64 * mib)
    cache_exp: OrderedDict[str, PrefixMatch] = OrderedDict()
    bytes_exp: dict[str, int] = {}
    assert re_exp._put_pass_disk_match(cache_exp, bytes_exp, "e1", _make_match("e1", 40 * mib)) is True
    assert re_exp._put_pass_disk_match(cache_exp, bytes_exp, "e2", _make_match("e2", 40 * mib)) is True
    assert list(cache_exp.keys()) == ["e2"] and sum(bytes_exp.values()) == 40 * mib <= 64 * mib

    # 5) Defensive measurement (Finding 6a): scalar metadata + measurable arrays sum cleanly,
    # while opaque unmeasurable objects fail closed (`sys.maxsize`) and are never pinned.
    mixed_match = PrefixMatch(
        keys=("mix",),
        chunks=({"tag": "bf16", "buf": SimpleNamespace(nbytes=12 * mib)},),
        snapshot={"router_profile": b"bf16", "gdn": SimpleNamespace(nbytes=8 * mib)},
        reused_tokens=256,
        disk_tokens=256,
    )
    assert q4_roll._estimate_prefix_match_bytes(mixed_match) == 20 * mib + len(b"bf16")
    opaque_match = PrefixMatch(
        keys=("opaque",),
        chunks=(object(),),
        snapshot=None,
        reused_tokens=256,
        disk_tokens=256,
    )
    assert q4_roll._estimate_prefix_match_bytes(opaque_match) == sys.maxsize
    assert re_exp._put_pass_disk_match(cache_exp, bytes_exp, "opaque", opaque_match) is False
    assert "opaque" not in cache_exp


# ---------------------------------------------------------------------------
# Part B: `Qwen4RollingSlotBackend` Concurrent SSE `PrefixTree` (Dense & Sparse)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_placement_sparse", [False, True])
def test_part_b_qwen4_rolling_sse_ram_and_l2_disk_0ulp_parity_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_placement_sparse: bool,
) -> None:
    """Part B: Qwen4RollingSlotBackend RAM + L2 disk hit, 0.0 ULP greedy parity, READ_FIELDS, & fs-kbvx sparse."""
    from fast_qwen4 import FastQwen4Engine

    mock_backends: list[_MlxPhysicalPageMockBackend] = []
    if use_placement_sparse:
        avail_caps = SparseKvCapabilities(
            available=True,
            platform="darwin/arm64",
            supports_placement_sparse=True,
            same_as_default_device=True,
            page_size_bytes=4096,
            mlx_version="0.31.1",
            reason="ok",
        )
        monkeypatch.setattr("fast_shared.rolling_server.probe_sparse_kv_capabilities", lambda: avail_caps)

        def _pool_factory(*, budget_bytes: int, **kw: Any) -> SparseKvPagePool:
            del kw
            backend = _MlxPhysicalPageMockBackend(page_size_bytes=4096)
            mock_backends.append(backend)
            return SparseKvPagePool(
                budget_bytes=int(budget_bytes),
                page_size_bytes=4096,
                slab_pages=64,
                backend=backend,
            )

        monkeypatch.setattr("fast_shared.rolling_server.SparseKvPagePool", _pool_factory)

    tok = _ToyIntTokenizer(vocab_size=128)
    model_cold = _build_toy_qwen4_model(vocab_size=128, seed=137, with_ple=True)
    model_warm = _build_toy_qwen4_model(vocab_size=128, seed=137, with_ple=True)

    # 1024-tok shared prefix (4 chunks of 256) satisfies PrefixDiskStore.MIN_ALLOWED_DISK_TOKENS=1024.
    prefix_1024 = [((i * 17 + 5) % 120) + 4 for i in range(1024)]
    tail_a = [((i * 23 + 7) % 120) + 4 for i in range(12)]
    tail_b = [((i * 29 + 11) % 120) + 4 for i in range(16)]
    other_1024 = [((i * 31 + 13) % 120) + 4 for i in range(1036)]

    str_a = " ".join(str(t) for t in (prefix_1024 + tail_a))
    str_b = " ".join(str(t) for t in (prefix_1024 + tail_b))
    str_exact = " ".join(str(t) for t in prefix_1024)
    str_other = " ".join(str(t) for t in other_1024)

    # 1) Cold baseline (prefix_cache_mb=0) for exact greedy token parity across all prompts.
    eng_cold = FastQwen4Engine(
        model=model_cold,
        tokenizer=tok,
        kv_mode="bf16",
        indexer_mode="bf16",
        prefill_chunk_size=256,
        gdn_state_mode="fp32",
        load_mtp=False,
        prefix_cache_mb=0,
    )
    be_cold = Qwen4RollingSlotBackend(
        eng_cold,
        max_slots=2,
        doc_cap_full=2048,
        gdn_state_mode="fp32",
        kv_mode="bf16",
        prefill_chunk_size=256,
        host_ram_gib=48.0,
        use_placement_sparse=False,
        use_prefix_tree=False,
    )
    assert be_cold.supports_prefix_tree_write is False
    disp_cold = ContinuousStreamingDispatcher(
        eng_cold,
        backend=be_cold,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        per_stream_mem_gib=0.0,
    )
    expected: dict[str, tuple[str, tuple[int, ...]]] = {}
    try:
        for name, text in (("a", str_a), ("b", str_b), ("exact", str_exact), ("other", str_other)):
            chunks = list(disp_cold.stream_chat(text, max_tokens=6, temperature=0.0, use_chat_template=False))
            txt = "".join(c.get("content", "") for c in chunks)
            tids = tuple(t for c in chunks for t in c.get("token_ids", ()))
            assert len(tids) == 6
            assert all("cache_read_input_tokens" not in c for c in chunks)
            expected[name] = (txt, tids)
    finally:
        disp_cold.close()
        eng_cold.close()

    # 2) Warm engine with eager PrefixTree + L2 PrefixDiskStore (dense OR fs-kbvx placement-sparse).
    disk_dir = tmp_path / f"q4_sse_disk_sparse_{int(use_placement_sparse)}"
    eng = FastQwen4Engine(
        model=model_warm,
        tokenizer=tok,
        kv_mode="bf16",
        indexer_mode="bf16",
        prefill_chunk_size=256,
        gdn_state_mode="fp32",
        load_mtp=False,
        prefix_cache_mb=32,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
    )
    assert eng.prefix_tree is not None and eng.prefix_disk_store is not None
    be = build_rolling_slot_backend(
        eng,
        max_slots=2,
        doc_cap_full=2048,
        gdn_state_mode="fp32",
        kv_mode="bf16",
        prefill_chunk_size=256,
        host_ram_gib=48.0,
        use_placement_sparse=use_placement_sparse,
        sparse_kv_budget_bytes=(32 << 20) if use_placement_sparse else None,
        use_prefix_tree=True,
    )
    assert isinstance(be, Qwen4RollingSlotBackend)
    assert be.supports_prefix_tree_write is True
    assert _has_active_prefix_tree_writer(eng, be) is True

    disp = ContinuousStreamingDispatcher(
        eng,
        backend=be,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        per_stream_mem_gib=0.0,
        enable_radixflow=True,
    )
    try:
        # Turn 1 (cold miss -> publishes 1024-tok QSA+GDN+PLE snapshot chain under pinned session).
        chunks_t1 = list(
            disp.stream_chat(str_a, max_tokens=6, temperature=0.0, use_chat_template=False, session_id="s-q4")
        )
        tids_t1 = tuple(t for c in chunks_t1 for t in c.get("token_ids", ()))
        assert tids_t1 == expected["a"][1]
        assert all("cache_read_input_tokens" not in c for c in chunks_t1)
        assert eng.prefix_tree.node_count >= 1
        assert be.stats()["prefix_published_total"] >= 1
        if use_placement_sparse:
            assert be.stats()["sparse_kv"]["active"] is True
            assert mock_backends
            assert mock_backends[0].scatter_prefill_calls > 0
            assert mock_backends[0].scatter_decode_calls > 0
            # Verify zero MTLResourceStorageModePrivate sparse buffer handles leaked into PrefixTree!
            private_ids = {aid for mb in mock_backends for aid in mb._arr_to_buf}

            checked_arrays = 0

            def _check_detached(obj: Any) -> None:
                nonlocal checked_arrays
                if isinstance(obj, mx.array):
                    checked_arrays += 1
                    assert id(obj) not in private_ids, "Sparse private view leaked into PrefixTree!"
                elif isinstance(obj, dict):
                    for v in obj.values():
                        _check_detached(v)
                elif isinstance(obj, (list, tuple)):
                    for v in obj:
                        _check_detached(v)
                elif hasattr(obj, "__dataclass_fields__"):
                    for fn in obj.__dataclass_fields__:
                        _check_detached(getattr(obj, fn))

            for nd in eng.prefix_tree._nodes.values():
                _check_detached(nd.chunk)
                _check_detached(nd.snapshot)
            assert checked_arrays > 0

        # Turn 2 (RAM warm hit with distinct tail -> 0.0 ULP greedy parity + READ_FIELDS telemetry).
        chunks_t2 = list(
            disp.stream_chat(str_b, max_tokens=6, temperature=0.0, use_chat_template=False, session_id="s-q4")
        )
        tids_t2 = tuple(t for c in chunks_t2 for t in c.get("token_ids", ()))
        assert tids_t2 == expected["b"][1]
        hit_chunks = [c for c in chunks_t2 if c.get("cache_read_input_tokens", 0) > 0]
        assert len(hit_chunks) == 1
        hc = hit_chunks[0]
        assert hc["cache_read_input_tokens"] == 1024
        assert hc["prefix_reused_tokens"] == 1024
        assert hc["prefix_cache_hit"] is True
        assert cache_count(hc, READ_FIELDS) == 1024

        # Exact chunk-multiple prompt (len == 1024) reuses all 1024 tokens + restored last_streams!
        chunks_exact = list(
            disp.stream_chat(str_exact, max_tokens=6, temperature=0.0, use_chat_template=False, session_id="s-q4")
        )
        tids_exact = tuple(t for c in chunks_exact for t in c.get("token_ids", ()))
        assert tids_exact == expected["exact"][1]
        assert any(int(c.get("cache_read_input_tokens", 0)) == 1024 for c in chunks_exact)

        # Mixed concurrent SSE wave (1 warm hit + 1 distinct cold prompt simultaneously).
        bar = threading.Barrier(2)
        conc_out: dict[str, tuple[tuple[int, ...], int]] = {}
        conc_errs: list[BaseException] = []

        def _worker(tag: str, prompt_text: str) -> None:
            try:
                bar.wait(timeout=5.0)
                chs = list(disp.stream_chat(prompt_text, max_tokens=6, temperature=0.0, use_chat_template=False))
                tids_w = tuple(t for c in chs for t in c.get("token_ids", ()))
                read_w = max((cache_count(c) or 0 for c in chs), default=0)
                conc_out[tag] = (tids_w, read_w)
            except BaseException as exc:  # pragma: no cover
                conc_errs.append(exc)

        th0 = threading.Thread(target=_worker, args=("b", str_b))
        th1 = threading.Thread(target=_worker, args=("other", str_other))
        th0.start()
        th1.start()
        th0.join(timeout=15.0)
        th1.join(timeout=15.0)
        assert not conc_errs, f"Concurrent Qwen4 SSE errors: {conc_errs!r}"
        assert conc_out["b"] == (expected["b"][1], 1024)
        assert conc_out["other"] == (expected["other"][1], 0)

        # Critical fs-kbvx detach-copy proof: destroy live cache + sparse pool completely;
        # PrefixTree snapshot must still restore cleanly into a fresh cache/pool with 0.0 ULP parity!
        disp.reset_backend_cache()
        chunks_after_reset = list(
            disp.stream_chat(str_b, max_tokens=6, temperature=0.0, use_chat_template=False)
        )
        assert tuple(t for c in chunks_after_reset for t in c.get("token_ids", ())) == expected["b"][1]
        assert any(int(c.get("cache_read_input_tokens", 0)) == 1024 for c in chunks_after_reset)
        if use_placement_sparse:
            assert len(mock_backends) >= 2

        # Flush to L2 PrefixDiskStore -> wipe RAM PrefixTree -> verify SSD reload & 0.0 ULP parity!
        flushed = eng.prefix_tree.flush_to_disk()
        assert flushed >= 1
        eng.prefix_tree.clear()
        assert eng.prefix_tree.node_count == 0
        hits_before = int(eng.prefix_disk_store.disk_hits)

        chunks_disk = list(
            disp.stream_chat(str_b, max_tokens=6, temperature=0.0, use_chat_template=False)
        )
        assert tuple(t for c in chunks_disk for t in c.get("token_ids", ())) == expected["b"][1]
        assert any(
            c.get("cache_read_input_tokens") == 1024
            and c.get("prefix_reused_tokens") == 1024
            and c.get("prefix_cache_hit") is True
            for c in chunks_disk
        )
        assert int(eng.prefix_disk_store.disk_hits) > hits_before

        # Wait briefly for worker teardown and confirm zero slot leaks.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and disp.stats()["active_slots"] > 0:
            time.sleep(0.01)
        assert disp.stats()["active_slots"] == 0
        assert be.stats()["prefix_hits_total"] >= 4
        assert be.stats()["prefix_reused_tokens_total"] >= 4096
    finally:
        disp.close()
        eng.close()


def test_part_b_qwen4_atomic_rollback_pin_ratio_and_format_fail_closed_cpu() -> None:
    """Part B: Atomic QSA+GDN rollback, HARD_MAX_PINNED_RATIO, supports_prefix_cache, & format fail-closed."""
    from fast_qwen4 import FastQwen4Engine
    from fast_qwen4.rolling import matches_qwen4_prefix_snapshot_format
    from fast_shared.qsa_indexer_32b import QSAIndexer32BSnapshot

    tok = _ToyIntTokenizer(vocab_size=128)
    # 4 layers so layer 2 is an unprotected GDN layer (L0 and L1 stay fp32 under Qwen4 protection `fs-bt2u`).
    model = _build_toy_qwen4_model(
        vocab_size=128,
        seed=149,
        with_ple=True,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    prefix_256 = [((i * 13 + 3) % 120) + 4 for i in range(256)]
    prompt_ids = prefix_256 + [10, 11, 12, 13]
    prompt_text = " ".join(str(t) for t in prompt_ids)

    # Cold reference token 0 via direct backend prefill_slots
    eng_ref = FastQwen4Engine(
        model=model, tokenizer=tok, kv_mode="bf16", indexer_mode="bf16",
        prefill_chunk_size=256, gdn_state_mode="fp32", load_mtp=False, prefix_cache_mb=0,
    )
    be_ref = Qwen4RollingSlotBackend(
        eng_ref, max_slots=1, doc_cap_full=512, gdn_state_mode="fp32", kv_mode="bf16",
        prefill_chunk_size=256, host_ram_gib=48.0, use_prefix_tree=False,
    )
    try:
        req_ref = be_ref.prepare_request(prompt_text, max_tokens=4, temperature=0.0, top_p=1.0, seed=1, kwargs={"use_chat_template": False})
        cold_out = be_ref.prefill_slots([(0, req_ref)])[0]
        assert cold_out.reused_tokens == 0 and cold_out.prefix_cache_hit is False
    finally:
        be_ref.reset_cache()
        eng_ref.close()

    # 1) Atomic QSA+GDN rollback when byte_budget fits neither QSA+GDN nor leaves orphaned QSA nodes.
    # Measure actual snapshot size first via a generous tree, then set budget to strictly between QSA and QSA+GDN!
    eng_big = FastQwen4Engine(
        model=model, tokenizer=tok, kv_mode="bf16", indexer_mode="bf16",
        prefill_chunk_size=256, gdn_state_mode="fp32", load_mtp=False, prefix_cache_mb=16,
    )
    eng_big.prefix_tree = PrefixTree(chunk_tokens=256, byte_budget=16 << 20, admission_min_hits=1)
    be_big = Qwen4RollingSlotBackend(
        eng_big, max_slots=1, doc_cap_full=512, gdn_state_mode="fp32", kv_mode="bf16",
        prefill_chunk_size=256, host_ram_gib=48.0,
    )
    try:
        req_big = be_big.prepare_request(prompt_text, max_tokens=4, temperature=0.0, top_p=1.0, seed=1, kwargs={"use_chat_template": False})
        _ = be_big.prefill_slots([(0, req_big)])
        assert eng_big.prefix_tree.node_count == 1
        only_node = next(iter(eng_big.prefix_tree._nodes.values()))
        qsa_b = int(only_node.chunk_bytes)
        snap_b = int(only_node.snapshot_bytes)
        assert qsa_b > 0 and snap_b > 0

        # Tight budget: fits QSA alone, but NOT QSA + GDN snapshot -> must roll back atomically (0 nodes)!
        tight_budget = qsa_b + max(1, snap_b // 2)
        eng_big.prefix_tree = PrefixTree(chunk_tokens=256, byte_budget=tight_budget, admission_min_hits=1)
        _ = be_big.prefill_slots([(0, req_big)])
        assert eng_big.prefix_tree.node_count == 0
        assert eng_big.prefix_tree.bytes_held == 0
        assert be_big.stats()["prefix_publish_rejected_total"] >= 1

        # 2) HARD_MAX_PINNED_RATIO guard: budget fits 1 snapshot (say 1.2x total),
        # so pin_byte_budget = 0.50 * budget < total -> pin is rejected safely, node stays evictable!
        tot_b = qsa_b + snap_b
        pin_tree = PrefixTree(
            chunk_tokens=256,
            byte_budget=int(tot_b * 1.25),
            admission_min_hits=1,
            max_pinned_ratio=HARD_MAX_PINNED_RATIO,
        )
        eng_big.prefix_tree = pin_tree
        req_pin = be_big.prepare_request(
            prompt_text,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            seed=1,
            kwargs={"use_chat_template": False, "cache_control": {"type": "ephemeral", "ttl": "5m"}},
        )
        _ = be_big.prefill_slots([(0, req_pin)])
        assert pin_tree.node_count == 1
        assert pin_tree.pinned_bytes_held <= pin_tree.pin_byte_budget
        assert pin_tree.pinned_bytes_held == 0  # Exceeded 50% HARD_MAX_PINNED_RATIO -> safely unpinned

        # 3) Format-mismatch fail-closed: kv_mode, indexer_mode, router_profile, gdn_state_mode!
        eng_big.prefix_tree = PrefixTree(chunk_tokens=256, byte_budget=16 << 20, admission_min_hits=1)
        _ = be_big.prefill_slots([(0, req_big)])
        assert eng_big.prefix_tree.node_count == 1
        orig_match = eng_big.prefix_tree.match

        # 3a) kv_mode mismatch (`q4_quarot` snapshot vs `bf16` cache)
        def _bad_kv_match(*args: Any, **kwargs: Any) -> PrefixMatch:
            m = orig_match(*args, **kwargs)
            if not m.is_empty and m.chunks and isinstance(m.chunks[-1], dict):
                bad_qsa = {li: replace(qs, kv_mode="q4_quarot") for li, qs in m.chunks[-1].items()}
                return replace(m, chunks=tuple(m.chunks[:-1]) + (bad_qsa,))
            return m

        eng_big.prefix_tree.match = _bad_kv_match  # type: ignore[method-assign]
        out_bad_kv = be_big.prefill_slots([(0, req_big)])[0]
        assert out_bad_kv.reused_tokens == 0 and out_bad_kv.cache_read_input_tokens == 0
        assert out_bad_kv.token_ids == cold_out.token_ids

        # 3b) indexer_mode mismatch (`rb2_112_32b` snapshot vs `bf16` cache)
        fake_idx32 = QSAIndexer32BSnapshot(
            mode="rb2_112_32b",
            compress_ratio=4,
            jensen_beta=0.0,
            axis_mode="pc1",
            cal_blocks=16,
            seed=1234,
            n_blocks=64,
            calibrated=True,
            keys_u64=mx.zeros((64, 4), dtype=mx.uint64),
        )

        def _bad_idx_match(*args: Any, **kwargs: Any) -> PrefixMatch:
            m = orig_match(*args, **kwargs)
            if not m.is_empty and m.chunks and isinstance(m.chunks[-1], dict):
                bad_qsa = {li: replace(qs, indexer_32b=fake_idx32) for li, qs in m.chunks[-1].items()}
                return replace(m, chunks=tuple(m.chunks[:-1]) + (bad_qsa,))
            return m

        eng_big.prefix_tree.match = _bad_idx_match  # type: ignore[method-assign]
        out_bad_idx = be_big.prefill_slots([(0, req_big)])[0]
        assert out_bad_idx.reused_tokens == 0
        assert out_bad_idx.token_ids == cold_out.token_ids

        # 3b2) indexer_32b n_blocks mismatch even when mode/compress_ratio/seed match (Finding 6b)
        eng_big.prefix_tree.match = orig_match  # type: ignore[method-assign]
        from fast_qwen4.qsa import BatchQSAKVCache
        from fast_qwen4.rolling import FastQwen4RollingEngine

        qsa_idx32 = BatchQSAKVCache(
            1, 512, n_kv_heads=2, head_dim=64, index_head_dim=128, compress_ratio=4,
            kv_mode="bf16", indexer_mode="rb2_112_32b",
        )
        m_plain = orig_match(prompt_ids, limit=256, needs_snapshot=True)
        qsa_sample = next(iter(m_plain.chunks[-1].values()))
        seed_live = int(qsa_idx32._indexer_32b.seed)
        bad_nblocks_idx = QSAIndexer32BSnapshot(
            mode="rb2_112_32b",
            compress_ratio=4,
            jensen_beta=0.0,
            axis_mode="pc1",
            cal_blocks=16,
            seed=seed_live,
            n_blocks=999,  # wrong (expected complete=256//4=64)
            calibrated=True,
            keys_u64=mx.zeros((1, 64, 4), dtype=mx.uint64),
        )
        ok_nblocks_idx = replace(bad_nblocks_idx, n_blocks=64)
        fake_cache_idx32 = SimpleNamespace(layers=[qsa_idx32])
        assert FastQwen4RollingEngine._matches_qsa_cache_format(
            fake_cache_idx32, {0: replace(qsa_sample, indexer_32b=ok_nblocks_idx)}, m_plain.snapshot
        ) is True
        assert FastQwen4RollingEngine._matches_qsa_cache_format(
            fake_cache_idx32, {0: replace(qsa_sample, indexer_32b=bad_nblocks_idx)}, m_plain.snapshot
        ) is False

        # 3c) gdn_state_mode mismatch (`fp32` snapshot vs `int8_ef4` rolling cache on layer 2)
        eng_big.prefix_tree.match = orig_match  # type: ignore[method-assign]
        be_i8 = Qwen4RollingSlotBackend(
            eng_big, max_slots=1, doc_cap_full=512, gdn_state_mode="int8_ef4", kv_mode="bf16",
            prefill_chunk_size=256, host_ram_gib=48.0,
        )
        try:
            cache_i8 = be_i8._ensure_cache(512)
            assert cache_i8.layers[2].state_mode == "int8_ef4"
            m_ok = orig_match(prompt_ids, limit=256, needs_snapshot=True)
            assert matches_qwen4_prefix_snapshot_format(model, cache_i8, m_ok.chunks[-1], m_ok.snapshot) is False
            out_i8 = be_i8.prefill_slots([(0, req_big)])[0]
            assert out_i8.reused_tokens == 0
        finally:
            be_i8.reset_cache()

        # 3c2) router_profile mismatch (`b"wrong_router"` snapshot vs live model profile)
        def _bad_router_match(*args: Any, **kwargs: Any) -> PrefixMatch:
            m = orig_match(*args, **kwargs)
            if not m.is_empty and isinstance(m.snapshot, dict):
                bad_snap = dict(m.snapshot)
                bad_snap["router_profile"] = b"mismatched_router_profile"
                return replace(m, snapshot=bad_snap)
            return m

        eng_big.prefix_tree.match = _bad_router_match  # type: ignore[method-assign]
        out_bad_router = be_big.prefill_slots([(0, req_big)])[0]
        assert out_bad_router.reused_tokens == 0 and out_bad_router.token_ids == cold_out.token_ids
        eng_big.prefix_tree.match = orig_match  # type: ignore[method-assign]

        # 3d) supports_prefix_cache=False and max_tokens=0 fail closed cleanly.
        eng_big.supports_prefix_cache = False
        assert be_big.supports_prefix_tree_write is False
        out_disabled = be_big.prefill_slots([(0, req_big)])[0]
        assert out_disabled.reused_tokens == 0 and out_disabled.token_ids == cold_out.token_ids
        eng_big.supports_prefix_cache = True
        req_zero = be_big.prepare_request(prompt_text, max_tokens=0, temperature=0.0, top_p=1.0, seed=1, kwargs={"use_chat_template": False})
        out_zero = be_big.prefill_slots([(0, req_zero)])[0]
        assert out_zero.done is True and out_zero.reused_tokens == 0
    finally:
        be_big.reset_cache()
        eng_big.close()


def test_part_b_qwen4_disk_extension_no_shadow_multisession_and_q8_int8ef4_cpu(
    tmp_path: Path,
) -> None:
    """Findings 1, 3, 4, 5a: disk ancestor anchoring (no shadowing), multi-session release, & Qwen4 q8+int8_ef4."""
    from fast_qwen4 import FastQwen4Engine

    tok = _ToyIntTokenizer(vocab_size=128)
    # 4 layers so layer 2 runs real `int8_ef4` (L0 & L1 are protected fp32) and layer 3 runs `q8` QSA.
    model = _build_toy_qwen4_model(
        vocab_size=128,
        seed=163,
        with_ple=True,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )

    prefix_1024 = [((i * 17 + 9) % 120) + 4 for i in range(1024)]
    ext_256 = [((i * 23 + 3) % 120) + 4 for i in range(256)]
    tail_1 = [((i * 29 + 5) % 120) + 4 for i in range(10)]
    tail_2 = [((i * 31 + 7) % 120) + 4 for i in range(12)]
    str_1024_a = " ".join(str(t) for t in (prefix_1024 + tail_1))
    str_1024_b = " ".join(str(t) for t in (prefix_1024 + tail_2))
    str_1280_a = " ".join(str(t) for t in (prefix_1024 + ext_256 + tail_1))
    str_1280_b = " ".join(str(t) for t in (prefix_1024 + ext_256 + tail_2))

    # Cold reference for q8 + int8_ef4
    eng_cold = FastQwen4Engine(
        model=model,
        tokenizer=tok,
        kv_mode="q8",
        indexer_mode="bf16",
        prefill_chunk_size=256,
        gdn_state_mode="int8_ef4",
        load_mtp=False,
        prefix_cache_mb=0,
    )
    be_cold = Qwen4RollingSlotBackend(
        eng_cold,
        max_slots=1,
        doc_cap_full=2048,
        gdn_state_mode="int8_ef4",
        kv_mode="q8",
        prefill_chunk_size=256,
        host_ram_gib=48.0,
        use_prefix_tree=False,
    )
    disp_cold = ContinuousStreamingDispatcher(
        eng_cold, backend=be_cold, max_concurrent_streams=1, min_free_mem_gib=0.0, per_stream_mem_gib=0.0
    )
    expected: dict[str, tuple[int, ...]] = {}
    try:
        for name, txt in (("1024b", str_1024_b), ("1280a", str_1280_a), ("1280b", str_1280_b)):
            chs = list(disp_cold.stream_chat(txt, max_tokens=5, temperature=0.0, use_chat_template=False))
            expected[name] = tuple(t for c in chs for t in c.get("token_ids", ()))
            assert len(expected[name]) == 5
    finally:
        disp_cold.close()
        eng_cold.close()

    # Warm engine with q8 + int8_ef4 + L2 PrefixDiskStore
    disk_dir = tmp_path / "q4_ext_disk"
    eng = FastQwen4Engine(
        model=model,
        tokenizer=tok,
        kv_mode="q8",
        indexer_mode="bf16",
        prefill_chunk_size=256,
        gdn_state_mode="int8_ef4",
        load_mtp=False,
        prefix_cache_mb=32,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
    )
    assert eng.prefix_tree is not None and eng.prefix_disk_store is not None
    be = Qwen4RollingSlotBackend(
        eng,
        max_slots=1,
        doc_cap_full=2048,
        gdn_state_mode="int8_ef4",
        kv_mode="q8",
        prefill_chunk_size=256,
        host_ram_gib=48.0,
        use_prefix_tree=True,
    )
    disp = ContinuousStreamingDispatcher(
        eng, backend=be, max_concurrent_streams=1, min_free_mem_gib=0.0, per_stream_mem_gib=0.0
    )
    try:
        # Step 1 (Finding 4): Publish 1024-tok prefix under q8 + real int8_ef4 on layer 2.
        _ = list(
            disp.stream_chat(str_1024_a, max_tokens=5, temperature=0.0, use_chat_template=False, session_id="sess-A")
        )
        assert be._cache is not None
        assert be._cache.layers[2].state_mode == "int8_ef4"
        assert be._cache.layers[3].kv_mode == "q8"

        # Step 2 (Finding 3): Session B hits warm prefix -> release_session("sess-A") MUST preserve it!
        chs_b = list(
            disp.stream_chat(str_1024_b, max_tokens=5, temperature=0.0, use_chat_template=False, session_id="sess-B")
        )
        assert tuple(t for c in chs_b for t in c.get("token_ids", ())) == expected["1024b"]
        assert any(int(c.get("cache_read_input_tokens", 0)) == 1024 for c in chs_b)

        assert eng.prefix_tree.release_session("sess-A", evict=True) == 0
        assert eng.prefix_tree.node_count >= 1
        chs_b2 = list(
            disp.stream_chat(str_1024_b, max_tokens=5, temperature=0.0, use_chat_template=False, session_id="sess-B")
        )
        assert any(int(c.get("cache_read_input_tokens", 0)) == 1024 for c in chs_b2)

        # Step 3 (Finding 1 + 5a): Flush 1024-tok prefix to disk, clear RAM, extend to 1280 tok!
        assert eng.prefix_tree.flush_to_disk() >= 1
        eng.prefix_tree.clear()
        assert eng.prefix_tree.node_count == 0
        ins_before = be.stats()["prefix_inserted_chunks_total"]

        chs_ext = list(
            disp.stream_chat(str_1280_a, max_tokens=5, temperature=0.0, use_chat_template=False, session_id="sess-C")
        )
        assert tuple(t for c in chs_ext for t in c.get("token_ids", ())) == expected["1280a"]
        # Hit 1024 from disk, extended to 1280 by inserting ONLY 1 new RAM node anchored on disk k4!
        assert any(int(c.get("cache_read_input_tokens", 0)) == 1024 for c in chs_ext)
        assert be.stats()["prefix_inserted_chunks_total"] - ins_before == 1
        assert eng.prefix_tree.node_count == 1  # k1..k4 NOT shadowed by empty RAM nodes!

        # Subsequent 1024-tok query MUST still hit 1024 from disk (not shadowed -> reused=0)!
        chs_1024_after = list(
            disp.stream_chat(str_1024_b, max_tokens=5, temperature=0.0, use_chat_template=False)
        )
        assert tuple(t for c in chs_1024_after for t in c.get("token_ids", ())) == expected["1024b"]
        assert any(int(c.get("cache_read_input_tokens", 0)) == 1024 for c in chs_1024_after)

        # Subsequent 1280-tok query hits 1280 cleanly (RAM k5 anchored on disk k4)!
        chs_1280_after = list(
            disp.stream_chat(
                str_1280_b,
                max_tokens=5,
                temperature=0.0,
                use_chat_template=False,
                session_id="sess-C",
            )
        )
        assert tuple(t for c in chs_1280_after for t in c.get("token_ids", ())) == expected["1280b"]
        assert any(int(c.get("cache_read_input_tokens", 0)) == 1280 for c in chs_1280_after)

        # Step 4 (Finding 3): Releasing final RAM session evicts RAM node cleanly.
        assert eng.prefix_tree.release_session("sess-C", evict=True) >= 1
        assert eng.prefix_tree.node_count == 0
    finally:
        disp.close()
        eng.close()


# ---------------------------------------------------------------------------
# Part C: `Qwen3RollingSlotBackend` Ghost Hook + Atomic KV+GDN Publish
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gdn_state_mode", ["fp32", "int8_ef4", "int8_blk32"])
def test_part_c_qwen3_rolling_sse_ram_and_l2_disk_0ulp_parity_cpu(
    tmp_path: Path,
    gdn_state_mode: str,
) -> None:
    """Part C: Qwen3RollingSlotBackend `_restore_prefix_into_rolling_slot` + publish RAM/L2 disk & 0.0 ULP parity."""
    from fast_qwen3 import FastQwen3Engine

    tok = _ToyIntTokenizer(vocab_size=128)
    model = _build_toy_qwen3_model(vocab_size=128, seed=67)

    # 1024-tok shared prefix (4 chunks of 256) satisfies PrefixDiskStore.MIN_ALLOWED_DISK_TOKENS=1024.
    prefix_1024 = [((i * 19 + 5) % 120) + 4 for i in range(1024)]
    tail_a = [((i * 23 + 7) % 120) + 4 for i in range(10)]
    tail_b = [((i * 29 + 11) % 120) + 4 for i in range(14)]
    str_a = " ".join(str(t) for t in (prefix_1024 + tail_a))
    str_b = " ".join(str(t) for t in (prefix_1024 + tail_b))
    str_exact_1024 = " ".join(str(t) for t in prefix_1024)

    # 1) Cold baseline (prefix_cache_mb=0) for exact 0.0 ULP greedy parity
    eng_cold = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        kv_i8="bf16",
        mlx_cache_limit_mb=64,
    )
    be_cold = Qwen3RollingSlotBackend(
        eng_cold,
        max_slots=2,
        doc_cap_full=2048,
        gdn_state_mode=gdn_state_mode,
        use_prefix_tree=False,
    )
    assert be_cold.supports_prefix_tree_write is False
    disp_cold = ContinuousStreamingDispatcher(
        eng_cold,
        backend=be_cold,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        per_stream_mem_gib=0.0,
    )
    expected: dict[str, tuple[int, ...]] = {}
    try:
        for name, text in (("a", str_a), ("b", str_b), ("exact", str_exact_1024)):
            chs = list(disp_cold.stream_chat(text, max_tokens=6, temperature=0.0, use_chat_template=False))
            tids = tuple(t for c in chs for t in c.get("token_ids", ()))
            assert len(tids) == 6
            assert all("cache_read_input_tokens" not in c for c in chs)
            expected[name] = tids
    finally:
        disp_cold.close()
        eng_cold.close()

    # 2) Warm Qwen3 engine with RAM PrefixTree + L2 PrefixDiskStore
    disk_dir = tmp_path / f"q3_sse_disk_{gdn_state_mode}"
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
        max_prefix_cache_entries=0,
        kv_i8="bf16",
        mlx_cache_limit_mb=64,
    )
    assert callable(getattr(eng, "_restore_prefix_into_rolling_slot", None))
    be = build_rolling_slot_backend(
        eng,
        max_slots=2,
        doc_cap_full=2048,
        gdn_state_mode=gdn_state_mode,
        use_prefix_tree=True,
    )
    assert isinstance(be, Qwen3RollingSlotBackend)
    assert be.supports_prefix_tree_write is True
    assert _has_active_prefix_tree_writer(eng, be) is True

    disp = ContinuousStreamingDispatcher(
        eng,
        backend=be,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        per_stream_mem_gib=0.0,
        enable_radixflow=True,
    )
    try:
        # Turn 1 (cold miss -> publishes 1024-tok KV+GDN chain into PrefixTree)
        chs_t1 = list(
            disp.stream_chat(str_a, max_tokens=6, temperature=0.0, use_chat_template=False, session_id="s-q3")
        )
        assert tuple(t for c in chs_t1 for t in c.get("token_ids", ())) == expected["a"]
        assert all("cache_read_input_tokens" not in c for c in chs_t1)
        assert be._cache is not None
        # Layer 1 is NOT layer-0 protected, so it genuinely exercises fp32 / int8_ef4 / int8_blk32!
        assert be._cache.layer_caches[1].state_mode == gdn_state_mode
        assert eng.prefix_tree is not None and eng.prefix_tree.node_count >= 4

        # Turn 2 (RAM warm hit -> restores 1024 tokens with 0.0 ULP greedy parity + READ_FIELDS!)
        chs_t2 = list(
            disp.stream_chat(str_b, max_tokens=6, temperature=0.0, use_chat_template=False, session_id="s-q3")
        )
        assert tuple(t for c in chs_t2 for t in c.get("token_ids", ())) == expected["b"]
        hit_chunks = [c for c in chs_t2 if c.get("cache_read_input_tokens", 0) > 0]
        assert len(hit_chunks) == 1
        assert hit_chunks[0]["cache_read_input_tokens"] == 1024
        assert hit_chunks[0]["prefix_reused_tokens"] == 1024
        assert hit_chunks[0]["prefix_cache_hit"] is True
        assert cache_count(hit_chunks[0], READ_FIELDS) == 1024

        # Exact-multiple prompt (len == 1024) must leave >= 1 token for suffix prefill:
        # fp32 snapshots every 256 tok (reuses 768), while quantized GDN aligns to 512-tok prefill chunks (reuses 512)!
        expected_exact_reuse = 768 if gdn_state_mode == "fp32" else 512
        chs_ex = list(
            disp.stream_chat(str_exact_1024, max_tokens=6, temperature=0.0, use_chat_template=False)
        )
        assert tuple(t for c in chs_ex for t in c.get("token_ids", ())) == expected["exact"]
        assert any(int(c.get("cache_read_input_tokens", 0)) == expected_exact_reuse for c in chs_ex)

        # Concurrent multi-stream Qwen3 SSE sharing warm 1024-tok prefix
        bar = threading.Barrier(2)
        conc: dict[str, tuple[tuple[int, ...], int]] = {}
        errs: list[BaseException] = []

        def _run_q3(tag: str, text: str) -> None:
            try:
                bar.wait(timeout=5.0)
                chs_c = list(disp.stream_chat(text, max_tokens=6, temperature=0.0, use_chat_template=False))
                conc[tag] = (
                    tuple(t for c in chs_c for t in c.get("token_ids", ())),
                    max((cache_count(c) or 0 for c in chs_c), default=0),
                )
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)

        t0 = threading.Thread(target=_run_q3, args=("a", str_a))
        t1 = threading.Thread(target=_run_q3, args=("b", str_b))
        t0.start()
        t1.start()
        t0.join(timeout=15.0)
        t1.join(timeout=15.0)
        assert not errs, f"Concurrent Qwen3 SSE errors: {errs!r}"
        assert conc["a"] == (expected["a"], 1024)
        assert conc["b"] == (expected["b"], 1024)

        # Flush to L2 PrefixDiskStore -> clear RAM -> verify SSD restore + 0.0 ULP parity!
        assert eng.prefix_tree.flush_to_disk() >= 1
        eng.prefix_tree.clear()
        assert eng.prefix_tree.node_count == 0
        hits_before = int(eng.prefix_disk_store.disk_hits)

        chs_disk = list(
            disp.stream_chat(str_b, max_tokens=6, temperature=0.0, use_chat_template=False)
        )
        assert tuple(t for c in chs_disk for t in c.get("token_ids", ())) == expected["b"]
        assert any(
            c.get("cache_read_input_tokens") == 1024
            and c.get("prefix_reused_tokens") == 1024
            and c.get("prefix_cache_hit") is True
            for c in chs_disk
        )
        assert int(eng.prefix_disk_store.disk_hits) > hits_before

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and disp.stats()["active_slots"] > 0:
            time.sleep(0.01)
        assert disp.stats()["active_slots"] == 0
        assert be.stats()["prefix_hits_total"] >= 4
        assert be.stats()["prefix_reused_tokens_total"] >= 4096
    finally:
        disp.close()
        eng.close()


def test_part_c_qwen3_atomic_rollback_and_format_mismatch_fail_closed_cpu() -> None:
    """Part C: Atomic KV+GDN rollback on tight budget + fail-closed on KV/GDN format mismatches."""
    from fast_qwen3 import FastQwen3Engine

    tok = _ToyIntTokenizer(vocab_size=128)
    model = _build_toy_qwen3_model(vocab_size=128, seed=71)
    prompt_ids = [((i * 11 + 3) % 120) + 4 for i in range(264)]
    prompt_text = " ".join(str(t) for t in prompt_ids)

    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=16,
        max_prefix_cache_entries=0,
        kv_i8="bf16",
        mlx_cache_limit_mb=64,
    )
    be = Qwen3RollingSlotBackend(eng, max_slots=1, doc_cap_full=512, gdn_state_mode="fp32")
    try:
        # Measure KV vs GDN bytes via a warm publish first
        eng.prefix_tree = PrefixTree(chunk_tokens=256, byte_budget=16 << 20, admission_min_hits=1)
        req = be.prepare_request(prompt_text, max_tokens=4, temperature=0.0, top_p=1.0, seed=1, kwargs={"use_chat_template": False})
        cold_out = be.prefill_slots([(0, req)])[0]
        assert cold_out.reused_tokens == 0
        assert eng.prefix_tree.node_count == 1
        nd = next(iter(eng.prefix_tree._nodes.values()))
        kv_b = int(nd.chunk_bytes)
        gdn_b = int(nd.snapshot_bytes)
        assert kv_b > 0 and gdn_b > 0

        # 1) Atomic rollback: budget allows KV chunk, rejects GDN snapshot -> 0 orphaned KV nodes
        # AND rollback must NOT inflate `prefix_inserted_chunks_total` (Finding 5b)!
        ins_before_rb = be.stats()["prefix_inserted_chunks_total"]
        eng.prefix_tree = PrefixTree(
            chunk_tokens=256,
            byte_budget=kv_b + max(1, gdn_b // 2),
            admission_min_hits=1,
        )
        _ = be.prefill_slots([(0, req)])
        assert eng.prefix_tree.node_count == 0
        assert eng.prefix_tree.bytes_held == 0
        assert be.stats()["prefix_inserted_chunks_total"] == ins_before_rb

        # 2) Direct `_restore_prefix_into_rolling_slot` format-mismatch fail-closed checks
        eng.prefix_tree = PrefixTree(chunk_tokens=256, byte_budget=16 << 20, admission_min_hits=1)
        _ = be.prefill_slots([(0, req)])
        assert eng.prefix_tree.node_count == 1
        orig_match = eng.prefix_tree.match
        cache = be._ensure_cache(512)

        # 2a) Wrong KV head_dim -> returns 0 and backend falls back cleanly to cold prefill
        def _bad_kv_shape(*args: Any, **kwargs: Any) -> PrefixMatch:
            m = orig_match(*args, **kwargs)
            bad_kv = ((mx.zeros((1, 2, 256, 16), dtype=mx.bfloat16), mx.zeros((1, 2, 256, 16), dtype=mx.bfloat16)),)
            return replace(m, chunks=(bad_kv,))

        eng.prefix_tree.match = _bad_kv_shape  # type: ignore[method-assign]
        assert eng._restore_prefix_into_rolling_slot(cache, 0, prompt_ids) == 0
        out_bad_kv = be.prefill_slots([(0, req)])[0]
        assert out_bad_kv.reused_tokens == 0 and out_bad_kv.token_ids == cold_out.token_ids

        # 2b) Unsupported quantized KV tag -> returns 0 cleanly
        def _bad_kv_tag(*args: Any, **kwargs: Any) -> PrefixMatch:
            m = orig_match(*args, **kwargs)
            z = mx.zeros((1, 2, 256, 32), dtype=mx.bfloat16)
            return replace(m, chunks=(((b"bogus_kv_mode", z, z, z, z, z, z),),))

        eng.prefix_tree.match = _bad_kv_tag  # type: ignore[method-assign]
        assert eng._restore_prefix_into_rolling_slot(cache, 0, prompt_ids) == 0

        # 2c) Wrong GDN layer count / wrong rec shape -> returns 0 cleanly
        def _bad_gdn_shape(*args: Any, **kwargs: Any) -> PrefixMatch:
            m = orig_match(*args, **kwargs)
            return replace(m, snapshot=((mx.zeros((1, 3, 192), dtype=mx.bfloat16), mx.zeros((1, 1, 1, 1), dtype=mx.float32)),))

        eng.prefix_tree.match = _bad_gdn_shape  # type: ignore[method-assign]
        assert eng._restore_prefix_into_rolling_slot(cache, 0, prompt_ids) == 0

        # 2d) supports_prefix_cache=False -> fail closed
        eng.prefix_tree.match = orig_match  # type: ignore[method-assign]
        eng.supports_prefix_cache = False
        assert be.supports_prefix_tree_write is False
        assert eng._restore_prefix_into_rolling_slot(cache, 0, prompt_ids) == 0
        out_off = be.prefill_slots([(0, req)])[0]
        assert out_off.reused_tokens == 0 and out_off.token_ids == cold_out.token_ids
        eng.supports_prefix_cache = True

        # 2e) If publish_fn raises after warm hit, rollback slot AND undo hit/reused telemetry (Finding 5b)!
        hits_before_err = be.stats()["prefix_hits_total"]
        reused_before_err = be.stats()["prefix_reused_tokens_total"]
        orig_pub = eng._advance_and_publish_prefix_for_rolling_slot

        def _boom_pub(*args: Any, **kwargs: Any) -> tuple[int, int]:
            raise RuntimeError("injected publish failure")

        eng._advance_and_publish_prefix_for_rolling_slot = _boom_pub  # type: ignore[method-assign]
        try:
            out_err = be.prefill_slots([(0, req)])[0]
            assert out_err.reused_tokens == 0
            assert out_err.token_ids == cold_out.token_ids
            assert be.stats()["prefix_hits_total"] == hits_before_err
            assert be.stats()["prefix_reused_tokens_total"] == reused_before_err
        finally:
            eng._advance_and_publish_prefix_for_rolling_slot = orig_pub  # type: ignore[method-assign]

        # 2f) Early-return publish_fn on miss still records miss in PrefixTree exactly once (Finding 6d)!
        eng.prefix_tree.clear()
        misses_before_early = eng.prefix_tree.misses

        def _noop_pub(*args: Any, **kwargs: Any) -> tuple[int, int]:
            return 0, 0

        eng._advance_and_publish_prefix_for_rolling_slot = _noop_pub  # type: ignore[method-assign]
        try:
            out_early = be.prefill_slots([(0, req)])[0]
            assert out_early.reused_tokens == 0
            assert eng.prefix_tree.misses == misses_before_early + 1
        finally:
            eng._advance_and_publish_prefix_for_rolling_slot = orig_pub  # type: ignore[method-assign]
    finally:
        be.reset_cache()
        eng.close()


def test_part_c_qwen3_cache_control_multisession_and_tight_ram_disk_spill_cpu(
    tmp_path: Path,
) -> None:
    """Findings 2, 3, 5c: Qwen3 cache_control warm-hit pin/TTL + HARD_MAX_PINNED_RATIO + multi-session + tight-RAM L2 spill."""
    from fast_qwen3 import FastQwen3Engine

    tok = _ToyIntTokenizer(vocab_size=128)
    model = _build_toy_qwen3_model(vocab_size=128, seed=83)
    prefix_1024 = [((i * 13 + 7) % 120) + 4 for i in range(1024)]
    tail_a = [((i * 19 + 3) % 120) + 4 for i in range(8)]
    tail_b = [((i * 23 + 5) % 120) + 4 for i in range(10)]
    str_a = " ".join(str(t) for t in (prefix_1024 + tail_a))
    str_b = " ".join(str(t) for t in (prefix_1024 + tail_b))

    # Cold reference for 0.0 ULP parity
    eng_cold = FastQwen3Engine(
        model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0, max_prefix_cache_entries=0, kv_i8="bf16", mlx_cache_limit_mb=64
    )
    be_cold = Qwen3RollingSlotBackend(eng_cold, max_slots=1, doc_cap_full=2048, gdn_state_mode="fp32", use_prefix_tree=False)
    disp_cold = ContinuousStreamingDispatcher(
        eng_cold, backend=be_cold, max_concurrent_streams=1, min_free_mem_gib=0.0, per_stream_mem_gib=0.0
    )
    try:
        chs_cold_b = list(disp_cold.stream_chat(str_b, max_tokens=5, temperature=0.0, use_chat_template=False))
        expected_b = tuple(t for c in chs_cold_b for t in c.get("token_ids", ()))
    finally:
        disp_cold.close()
        eng_cold.close()

    # 1) Findings 2 & 3: cache_control cold publish + warm hit pin refresh (reused == limit) + multi-session release
    eng = FastQwen3Engine(
        model=model, tokenizer=tok, warmup=False, prefix_cache_mb=32, max_prefix_cache_entries=0, kv_i8="bf16", mlx_cache_limit_mb=64
    )
    eng.prefix_tree = PrefixTree(chunk_tokens=256, byte_budget=32 << 20, admission_min_hits=1)
    be = Qwen3RollingSlotBackend(eng, max_slots=1, doc_cap_full=2048, gdn_state_mode="fp32", use_prefix_tree=True)
    try:
        req_a = be.prepare_request(
            str_a,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            seed=1,
            kwargs={
                "use_chat_template": False,
                "session_id": "sess-A",
                "cache_control": {"type": "ephemeral", "ttl": "5m"},
            },
        )
        _ = be.prefill_slots([(0, req_a)])
        assert eng.prefix_tree.node_count == 4
        assert eng.prefix_tree.pinned_bytes_held > 0
        total_chain_bytes = eng.prefix_tree.bytes_held
        tip_k = ROOT_KEY
        for d_i in range(4):
            tip_k = chain_key(tip_k, prefix_1024[d_i * 256 : (d_i + 1) * 256])

        # Unpin via public API, then hit warm with `reused == limit` (1024) + `cache_control` -> must re-pin on hit!
        assert eng.prefix_tree.unpin_key(tip_k) is True
        assert eng.prefix_tree.pinned_bytes_held == 0
        req_b = be.prepare_request(
            str_b,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            seed=1,
            kwargs={
                "use_chat_template": False,
                "session_id": "sess-B",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            },
        )
        out_b = be.prefill_slots([(0, req_b)])[0]
        assert out_b.reused_tokens == 1024
        assert eng.prefix_tree.pinned_bytes_held > 0  # Re-pinned on warm hit even though publish returned early!

        # Multi-session ownership (Finding 3): releasing sess-A MUST preserve nodes owned by sess-B!
        assert eng.prefix_tree.unpin_key(tip_k) is True
        assert eng.prefix_tree.release_session("sess-A", evict=True) == 0
        assert eng.prefix_tree.node_count == 4
        # Releasing sess-B evicts all 4 nodes cleanly!
        assert eng.prefix_tree.release_session("sess-B", evict=True) == 4
        assert eng.prefix_tree.node_count == 0

        # HARD_MAX_PINNED_RATIO guard on Qwen3: budget = 1.25 * total_chain_bytes -> pin budget = 0.5 * budget < total!
        pin_tree = PrefixTree(
            chunk_tokens=256,
            byte_budget=int(total_chain_bytes * 1.25),
            admission_min_hits=1,
            max_pinned_ratio=HARD_MAX_PINNED_RATIO,
        )
        eng.prefix_tree = pin_tree
        _ = be.prefill_slots([(0, req_a)])
        assert pin_tree.node_count == 4
        assert pin_tree.pinned_bytes_held <= pin_tree.pin_byte_budget
        assert pin_tree.pinned_bytes_held == 0

        # 2) Finding 5c: Tight RAM budget fails at chunk 1 (< n_full_chunks=4) with total_tok=1024,
        # yet finishes prefilling to 1024 and spills full 1024-tok segment directly to L2 PrefixDiskStore!
        disk_dir = tmp_path / "q3_tight_ram_spill"
        ds = PrefixDiskStore(
            disk_dir,
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            admission_min_hits=2,
            pin_session=True,
        )
        eng.prefix_disk_store = ds
        eng.prefix_tree = PrefixTree(
            chunk_tokens=256,
            byte_budget=1024,  # Too small even for 1 KV chunk -> ram_failed at stop_d=1!
            admission_min_hits=1,
            disk_store=ds,
        )
        disp = ContinuousStreamingDispatcher(
            eng, backend=be, max_concurrent_streams=1, min_free_mem_gib=0.0, per_stream_mem_gib=0.0
        )
        try:
            # Turn 1: RAM fails at stop_d=1, finishes prefilling to 1024, spills directly to ds!
            _ = list(
                disp.stream_chat(
                    str_a,
                    max_tokens=5,
                    temperature=0.0,
                    use_chat_template=False,
                    session_id="sess-spill",
                    pin_session=True,
                )
            )
            assert eng.prefix_tree.node_count == 0
            assert ds.entry_count >= 1

            # Turn 2: Restores all 1024 tokens from L2 disk with exact 0.0 ULP greedy parity!
            hits_before = int(ds.disk_hits)
            chs_disk_b = list(
                disp.stream_chat(str_b, max_tokens=5, temperature=0.0, use_chat_template=False)
            )
            assert tuple(t for c in chs_disk_b for t in c.get("token_ids", ())) == expected_b
            assert any(int(c.get("cache_read_input_tokens", 0)) == 1024 for c in chs_disk_b)
            assert int(ds.disk_hits) > hits_before
        finally:
            disp.close()
            ds.close()
    finally:
        be.reset_cache()
        eng.close()
