"""Qwen4-Exp text model, hybrid caches, and optional multi-token prediction."""

from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, fields, replace
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared._codec_trace import current_trace, trace_forward
from fast_shared.cold_head import MMapEmbeddingTable
from fast_shared.exact_linear_kernels import multi_row_gemv_exact_bf16
import fast_shared.gdn_cache as _gdn_cache
from fast_shared.gdn_cache import (
    DeltaSlotCache,
    DeltaSlotSnapshot,
    RESTING_GDN_CODEC_RHT128,
    RollingDeltaSlotCache,
    _COMPRESSED_GDN_SNAPSHOT_KINDS,
    _DECODE_SCRATCH_LOCAL,
    _MAX_THREAD_SCRATCH_ELEMS,
    _RHT128_GROUP_SIZE,
    _RHT128_MIN_KEY_DIM,
    _UNCOMPRESSED_GDN_SNAPSHOT_KINDS,
    _VALID_RESTING_GDN_CODECS,
    _decode_resting_gdn_snapshot_rec,
    _delta_b1_existing_batch_size,
    _detach_or_repeat_mx,
    _encode_resting_gdn_slot_fp32,
    _expected_gdn_snapshot_kind,
    _get_decode_scratch_f32,
    _import_resting_state_codec,
    _is_rht128_fp32_eligible,
    _prepare_delta_b1_restore,
    _validate_b1_mx_tensor,
    _validate_layer_idx,
    _validate_min_snr_db,
    _validate_slot_id,
    resolve_resting_gdn_codec,
    snapshot_nbytes,
)
import fast_shared.gdn_kernels as _gdn_kernels
from fast_shared.gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    GDN_NATIVE_PROTECTED_LAYERS,
    RMSNormGated,
    ReplaySsmRingBuffer,
    fused_gdn_pre_recurrence,
    fused_gdn_pre_recurrence_varlen,
    fused_swiglu,
    gdn_delta_update,
    gdn_delta_update_slot_indexed,
    gdn_delta_update_slot_indexed_varlen,
    gdn_layer_state_mode,
    gdn_replay_ssm_flush,
    gdn_tree_wy_verify,
    normalize_gdn_state_mode,
    resolve_gdn_chunkwise_wy,
    resolve_gdn_native_any_b,
    resolve_replay_ssm_policy,
)
from fast_shared.moe_qmv_metal import (
    DEFAULT_MOE_QMV_MAX_M,
    _apply_glu_act,
    compute_mixed_prefill_split,
    gather_qmm_mixed_prefill,
    moe_qmv_mixed_switch_glu,
    moe_qmv_uniform_switch_glu,
    supports_moe_qmv_metal,
)
from fast_shared.sparse_kv import (
    release_sparse_shared_pins as _release_sparse_shared_pins,
    rollback_sparse_targets as _rollback_sparse_targets,
    snapshot_sparse_targets as _snapshot_sparse_targets,
    unmap_sparse_trailing_pages as _unmap_sparse_trailing_pages,
)

from . import _decode_kernels as b1
from ._head import (
    ACTIVE_VOCAB_SIZE,
    ColdLMHead,
    HeadRows,
    _argmax_bf16_single_pass,
    lm_head_argmax_rows,
)
from .hc import (
    Qwen4GatedResidual,
    Qwen4RMSNorm,
    _exact_linear,
    _linear_rows,
    _pack_into,
    _project,
    clear_qwen4_mpp_pack_states,
    hc_write,
)
from .ple import PLESnapshot, PLEState, _PLESpeculativeState, _host_ints, _slot_ids
from .qsa import (
    BatchQSAKVCache,
    QSASnapshot,
    Qwen4SparseAttention,
    SharedPositionsBuffer,
    _detach_copy,
    _valid_lengths,
    ensure_qwen4_sparse_pages,
)


_BATCH_SLOTS_CACHE: dict[int, mx.array] = {}
_ID_INV_ORDER_CACHE: dict[int, mx.array] = {}


def _batch_slots(batch: int) -> mx.array:
    arr = _BATCH_SLOTS_CACHE.get(batch)
    if arr is None:
        arr = mx.arange(batch, dtype=mx.int32)
        if len(_BATCH_SLOTS_CACHE) < 32:
            _BATCH_SLOTS_CACHE[batch] = arr
    return arr


def _id_inv_order(t_len: int, top_k: int = 8) -> mx.array:
    key = int(t_len) * int(top_k)
    arr = _ID_INV_ORDER_CACHE.get(key)
    if arr is None:
        arr = mx.arange(key, dtype=mx.uint32)
        if len(_ID_INV_ORDER_CACHE) < 16:
            _ID_INV_ORDER_CACHE[key] = arr
    return arr


@dataclass(frozen=True)
class _GdnVerifyRecord:
    """Lazy rollback/commit record for single-scan `fp32` exact GDN verification (or opt-in Tree-WY)."""

    orig_conv: mx.array | None
    orig_rec: mx.array | tuple[mx.array, ...] | None
    conv_window: mx.array
    q: mx.array
    k: mx.array
    v: mx.array
    g: mx.array
    beta: mx.array
    kernel_size: int
    eff_mode: str
    exact_order: bool = True
    parent_ids: mx.array | None = None
    deferred_replay: bool = False
    v_tilde: mx.array | None = None
    log_g: mx.array | None = None


def _default_rope():
    return {
        "mrope_section": [11, 11, 10],
        "rope_theta": 10_000_000,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "type": "default",
    }


@dataclass
class Qwen4Config:
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    full_attention_interval: int = 4
    layer_types: list[str] | None = None
    attention_bias: bool = False
    hc_count: int = 4
    hc_lowrank: int = 256
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    output_gate_type: str = "sigmoid"
    norm_topk_prob: bool = True
    vocab_size: int = 248320
    bos_token_id: int | None = 248044
    eos_token_id: int | list[int] = 248044
    tie_word_embeddings: bool = False
    rms_norm_eps: float = 1e-6
    partial_rotary_factor: float = 0.25
    max_position_embeddings: int = 1_048_576
    rope_parameters: dict = field(default_factory=_default_rope)
    quantization: dict = field(default_factory=dict)
    quantization_config: dict = field(default_factory=dict)
    mixed_bit_experts: dict = field(default_factory=dict)
    omx_xort: dict = field(default_factory=dict)
    bitwoven_lm_head: dict = field(default_factory=dict)
    mmap_embeddings: bool = False
    cold_head_resident: bool | None = None
    mtp: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rope_parameters = {
            **_default_rope(),
            **(self.rope_parameters or {}),
        }
        self.quantization = self.quantization or {}
        self.quantization_config = self.quantization_config or {}
        self.mixed_bit_experts = self.mixed_bit_experts or {}
        self.omx_xort = self.omx_xort or {}
        self.bitwoven_lm_head = self.bitwoven_lm_head or {}
        if not isinstance(self.bitwoven_lm_head, dict):
            raise ValueError("bitwoven_lm_head config must be a JSON object")
        if self.cold_head_resident is not None and not isinstance(
            self.cold_head_resident, bool
        ):
            raise ValueError("cold_head_resident config must be a boolean or null")
        self.mmap_embeddings = bool(self.mmap_embeddings)
        self.mtp = self.mtp or {}
        if self.layer_types is None:
            self.layer_types = [
                "full_attention"
                if (i + 1) % self.full_attention_interval == 0
                else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - {
            "linear_attention",
            "full_attention",
            "qwen_sparse_attention",
        }:
            raise ValueError("layer_types must describe every Qwen4 decoder layer")
        if self.indexer_kv_heads != 1:
            raise ValueError("Qwen4 QSA requires a single indexer KV head")
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            raise ValueError("invalid number of routed experts")

    @property
    def eos_id(self):
        return (
            self.eos_token_id
            if isinstance(self.eos_token_id, int)
            else self.eos_token_id[0]
        )

    @classmethod
    def from_dict(cls, raw):
        values = {**raw, **(raw.get("text_config") or {})}
        rope = dict(values.get("rope_parameters") or {})
        for name in ("rope_theta", "partial_rotary_factor", "mrope_section"):
            if name in values:
                rope.setdefault(name, values[name])
        values["rope_parameters"] = rope
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})

    @classmethod
    def from_model_dir(cls, model_dir):
        return cls.from_dict(json.loads((Path(model_dir) / "config.json").read_text()))


def _is_linear_chain_parents(parent_ids, seq_len: int) -> bool:
    """Return True iff `parent_ids` is `None` or every row equals `[-1, 0, 1, ..., seq_len - 2]`."""
    if parent_ids is None:
        return True
    expected = [-1, *range(int(seq_len) - 1)]
    if isinstance(parent_ids, mx.array):
        p_list = parent_ids.tolist()  # guard: allow-sync
    else:
        p_list = np.asarray(parent_ids, dtype=np.int32).tolist()
    if isinstance(p_list, list) and (not p_list or not isinstance(p_list[0], list)):
        return [int(v) for v in p_list] == expected
    if isinstance(p_list, list) and p_list and isinstance(p_list[0], list):
        return all([int(v) for v in row] == expected for row in p_list)
    return False


_AUTO_RESTING_GDN_CODEC: str = _gdn_cache._AUTO_RESTING_GDN_CODEC
_gdn_cache._register_auto_resting_gdn_codec_hook(lambda: _AUTO_RESTING_GDN_CODEC)

DEFAULT_GDN_FP32_PROTECTED_LAYERS: tuple[int, ...] = (0, 1)


def _normalize_gdn_protected_layers(
    protected_layers: Sequence[int] | AbstractSet[int] | None,
) -> tuple[int, ...]:
    if protected_layers is None:
        return DEFAULT_GDN_FP32_PROTECTED_LAYERS
    if isinstance(protected_layers, (str, bytes)):
        raise TypeError(
            "protected_layers must be a sequence or set of non-negative layer indices"
        )
    return tuple(sorted({_validate_layer_idx(i) for i in protected_layers}))


def resolve_qwen4_gdn_layer_state_mode(
    layer_idx: int,
    gdn_state_mode: str,
    *,
    protected_layers: Sequence[int] | AbstractSet[int] | None = None,
) -> str:
    """Resolve effective Qwen4 GDN recurrent-state storage mode for `layer_idx` (`fs-bt2u`).

    Keeps both `L0` and `L1` in `"fp32"` by default when `gdn_state_mode` is
    quantized or reduced-precision (e.g. `int8_ef4`, `int8_blk32`, `bf16`),
    because Qwen4 L1 reaches `max_g0 = 0.999989 > int8_ef4 c15 g_crit = 0.9997385`
    (`+1.28 MB` at `B=1`, `+5.1 MB` at `B=4`). Pass `protected_layers` explicitly
    to override the exact FP32-protected layer set (e.g. `(0,)` for legacy
    L0-only, `()` for none, or `(0, 1, 34, 37, 38)` for extra high-pole layers).

    Note: per-head FP32 for all 61 non-L0 pole heads (`+2.44 MB` at `B=1` across
    24 layers) requires mixed-precision per-head GDN kernels and remains a
    separate follow-up.
    """
    idx = _validate_layer_idx(layer_idx)
    norm = normalize_gdn_state_mode(gdn_state_mode)
    eff_protected = _normalize_gdn_protected_layers(protected_layers)
    if idx in eff_protected:
        return "fp32"
    if protected_layers is None:
        return gdn_layer_state_mode(norm, idx)
    return norm


def _validate_qsa_attach_shared_prefix(entry: BatchQSAKVCache, snapshot: Any) -> None:
    """Non-mutating Phase-1 validator mirroring `BatchQSAKVCache.attach_shared_prefix`."""
    if not isinstance(snapshot, QSASnapshot):
        raise TypeError(f"QSA snapshot must be a QSASnapshot, got {type(snapshot).__name__}")
    if (
        snapshot.kv_mode != entry.kv_mode
        or snapshot.group_size != entry.group_size
        or snapshot.compress_ratio != entry.compress_ratio
    ):
        raise ValueError("Shared prefix snapshot format does not match target BatchQSAKVCache")
    if any(o > p for o, p in zip(entry.offsets, entry.left_padding)):
        raise ValueError("Cannot attach shared prefix after local suffix tokens were appended")
    if (
        entry._drop_pooled_bf16
        and int(entry.pooled_keys.shape[1]) == 0
        and not entry._transient_bf16_prefill
    ):
        raise ValueError(
            "Cannot attach shared prefix onto a 32B QSA cache without materialized BF16 pooled_keys"
        )
    if not isinstance(snapshot.positions, mx.array) or snapshot.positions.ndim not in (2, 3):
        raise ValueError("Shared prefix snapshot positions layout mismatch")
    if not isinstance(snapshot.pooled_keys, mx.array) or snapshot.pooled_keys.ndim < 2:
        raise ValueError("Shared prefix snapshot pooled_keys layout mismatch")
    l_sys = int(snapshot.positions.shape[1])
    pre_comp = l_sys // entry.compress_ratio
    if pre_comp > 0 and int(snapshot.pooled_keys.shape[1]) != pre_comp:
        raise ValueError(
            f"Shared prefix snapshot requires materialized BF16 pooled_keys of length {pre_comp}, "
            f"got {int(snapshot.pooled_keys.shape[1])}"
        )


def _validate_qsa_restore_slot(
    entry: BatchQSAKVCache,
    slot_id: int,
    snapshot: Any,
    *,
    indexer: Any = None,
) -> None:
    """Non-mutating Phase-1 validator mirroring `BatchQSAKVCache.restore_slot` + `indexer_32b` preconditions."""
    s = _validate_slot_id(slot_id, entry.b_slots)
    if not isinstance(snapshot, QSASnapshot):
        raise TypeError(f"QSA snapshot must be a QSASnapshot, got {type(snapshot).__name__}")
    if (
        snapshot.kv_mode != entry.kv_mode
        or snapshot.group_size != entry.group_size
        or snapshot.compress_ratio != entry.compress_ratio
    ):
        raise ValueError("QSA snapshot format does not match target cache")
    if not isinstance(snapshot.positions, mx.array) or snapshot.positions.ndim not in (2, 3):
        raise ValueError("QSA snapshot index/position/pool layout mismatch")
    if not isinstance(snapshot.index_keys, mx.array) or not isinstance(snapshot.pooled_keys, mx.array):
        raise ValueError("QSA snapshot index/position/pool layout mismatch")
    n = int(snapshot.positions.shape[1])
    pad = entry.left_padding[s]
    if pad + n > entry.cap:
        raise ValueError("QSA snapshot exceeds slot capacity")
    complete = n // entry.compress_ratio
    rem = n % entry.compress_ratio
    k_tail = int(snapshot.index_keys.shape[1]) if snapshot.index_keys.ndim == 3 else -1
    compact_32b_snap = (
        snapshot.indexer_32b is not None
        and snapshot.indexer_32b.n_blocks == complete
        and snapshot.pooled_keys.shape == (1, 0, entry.index_head_dim)
        and snapshot.pooled_keys.dtype == entry.dtype
    )
    if (
        snapshot.index_keys.ndim != 3
        or snapshot.index_keys.shape[0] != 1
        or snapshot.index_keys.shape[2] != entry.index_head_dim
        or k_tail < rem
        or k_tail > n
        or snapshot.index_keys.dtype != entry.dtype
        or snapshot.positions.shape not in ((1, n), (1, n, 3))
        or snapshot.positions.dtype != mx.int32
        or (
            not compact_32b_snap
            and (
                snapshot.pooled_keys.shape != (1, complete, entry.index_head_dim)
                or snapshot.pooled_keys.dtype != entry.dtype
            )
        )
    ):
        raise ValueError("QSA snapshot index/position/pool layout mismatch")
    if entry.kv_mode != "bf16":
        if (
            not isinstance(snapshot.k, tuple)
            or not isinstance(snapshot.v, tuple)
            or len(snapshot.k) != 3
            or len(snapshot.v) != 3
        ):
            raise ValueError(f"{entry.kv_mode} QSA snapshot must contain packed 3-tuples")
        for target_bank, src_bank in ((entry.k_buf, snapshot.k), (entry.v_buf, snapshot.v)):
            for target, part in zip(target_bank, src_bank):
                if (
                    not isinstance(part, mx.array)
                    or part.shape != (1, n, *target.shape[2:])
                    or part.dtype != target.dtype
                ):
                    raise ValueError(f"{entry.kv_mode} QSA snapshot tensor shape/dtype mismatch")
    else:
        if isinstance(snapshot.k, tuple) or isinstance(snapshot.v, tuple):
            raise ValueError("BF16 QSA cache cannot restore packed quantized snapshot")
        want_kv = (1, n, entry.n_kv_heads, entry.head_dim)
        if (
            not isinstance(snapshot.k, mx.array)
            or not isinstance(snapshot.v, mx.array)
            or snapshot.k.shape != want_kv
            or snapshot.v.shape != want_kv
            or snapshot.k.dtype != entry.dtype
            or snapshot.v.dtype != entry.dtype
        ):
            raise ValueError("BF16 QSA snapshot K/V shape/dtype mismatch")
    if indexer is not None:
        if entry._indexer is not None and entry._indexer is not indexer and any(
            o > p for j, (o, p) in enumerate(zip(entry.offsets, entry.left_padding)) if j != s
        ):
            raise ValueError("the same indexer must be used for a live cache")
    if entry._indexer_32b is not None and (entry.indexer_mode == "rb2_112_32b" or s == 0):
        slot_pad_ok = True if entry.indexer_mode == "rb2_112_32b" else (pad == 0)
        if snapshot.indexer_32b is not None:
            from fast_shared.qsa_indexer_32b import QSAIndexer32BSnapshot

            if not isinstance(snapshot.indexer_32b, QSAIndexer32BSnapshot):
                raise TypeError(
                    f"QSA snapshot indexer_32b must be QSAIndexer32BSnapshot, "
                    f"got {type(snapshot.indexer_32b).__name__}"
                )
            if (
                snapshot.indexer_32b.mode == entry.indexer_mode
                and snapshot.indexer_32b.compress_ratio == entry.compress_ratio
                and slot_pad_ok
                and (entry.b_slots == 1 or int(snapshot.indexer_32b.seed) == entry._indexer_32b.seed)
            ):
                if (
                    entry._indexer_32b.b_slots > 1
                    and snapshot.indexer_32b.calibrated
                    and int(snapshot.indexer_32b.seed) != entry._indexer_32b.seed
                ):
                    raise ValueError(
                        f"Cannot restore snapshot with seed={snapshot.indexer_32b.seed} "
                        f"into multi-slot cache with seed={entry._indexer_32b.seed}"
                    )
                if (
                    snapshot.indexer_32b.calibrated
                    and snapshot.indexer_32b.n_blocks > 0
                    and snapshot.indexer_32b.keys_u64 is None
                ):
                    raise ValueError("Calibrated QSAIndexer32BSnapshot with n_blocks > 0 requires keys_u64")


def _validate_ple_restore(
    ple_state: PLEState,
    snapshot: Any,
    *,
    slot_ids: Sequence[int],
) -> None:
    """Non-mutating Phase-1 validator mirroring `PLEState.restore`."""
    if not isinstance(snapshot, PLESnapshot):
        raise TypeError(f"PLE snapshot must be a PLESnapshot, got {type(snapshot).__name__}")
    total_slots = int(ple_state.conv.shape[0])
    for sid in slot_ids:
        _validate_slot_id(sid, total_slots)
    batch = len(slot_ids)
    if not isinstance(snapshot.conv, mx.array):
        raise TypeError(f"PLE snapshot conv must be mx.array, got {type(snapshot.conv).__name__}")
    if not isinstance(snapshot.prev_tokens, np.ndarray):
        raise TypeError(
            f"PLE snapshot prev_tokens must be np.ndarray, got {type(snapshot.prev_tokens).__name__}"
        )
    if (
        snapshot.conv.shape != (batch, *ple_state.conv.shape[1:])
        or snapshot.conv.dtype != ple_state.conv.dtype
        or snapshot.prev_tokens.shape != (batch, ple_state.prev_tokens.shape[1])
    ):
        raise ValueError("PLE snapshot has a different slot layout")


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(
        self,
        config: Qwen4Config,
        layer_idx: int = 0,
        *,
        protected_layers: Sequence[int] | AbstractSet[int] | None = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self._gdn_protected_layers: tuple[int, ...] | None = (
            None
            if protected_layers is None
            else _normalize_gdn_protected_layers(protected_layers)
        )
        self.hk = config.linear_num_key_heads
        self.hv = config.linear_num_value_heads
        self.dk = config.linear_key_head_dim
        self.dv = config.linear_value_head_dim
        self.kernel_size = config.linear_conv_kernel_dim
        self.channels = 2 * self.hk * self.dk + self.hv * self.dv
        self.in_proj_qkv = nn.Linear(config.hidden_size, self.channels, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.hv * self.dv, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.hv, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.hv, bias=False)
        self.out_proj = nn.Linear(self.hv * self.dv, config.hidden_size, bias=False)
        self.conv1d = nn.Conv1d(
            self.channels,
            self.channels,
            self.kernel_size,
            groups=self.channels,
            bias=False,
        )
        self.A_log = mx.zeros((self.hv,))
        self.dt_bias = mx.zeros((self.hv,))
        self.norm = RMSNormGated(
            mx.ones((self.dv,)),
            eps=config.rms_norm_eps,
            activation=config.output_gate_type,
            bf16_exact=True,
        )
        self._packed = None
        self._pre_sources = None
        self.gdn_chunkwise_wy: str | bool = "auto"

    def _pre_params(self, dtype):
        src = self._pre_sources
        if (
            src is None
            or src[0] is not self.conv1d.weight
            or src[1] is not self.A_log
            or src[2] is not self.dt_bias
            or src[3] != dtype
        ):
            cw = self.conv1d.weight[..., 0]
            cw = mx.contiguous(cw if cw.dtype == dtype else cw.astype(dtype))
            alog = (
                self.A_log
                if self.A_log.dtype == mx.float32
                else self.A_log.astype(mx.float32)
            )
            dtb = (
                self.dt_bias
                if self.dt_bias.dtype == mx.float32
                else self.dt_bias.astype(mx.float32)
            )
            object.__setattr__(self, "_pre_cached", (cw, alog, dtb))
            object.__setattr__(
                self,
                "_pre_sources",
                (self.conv1d.weight, self.A_log, self.dt_bias, dtype),
            )
        return self._pre_cached

    def _projections(self):
        return [(n, getattr(self, f"in_proj_{n}")) for n in ("qkv", "z", "b", "a")]

    def pack(self, *, release_sources=False):
        projections = self._projections()
        _pack_into(
            self,
            projections,
            release_sources=release_sources,
            sources=[(self, f"in_proj_{name}") for name, _ in projections],
        )
        return self

    def state_mode(
        self,
        mode,
        *,
        protected_layers: Sequence[int] | AbstractSet[int] | None = None,
    ):
        eff_protected = (
            getattr(self, "_gdn_protected_layers", None)
            if protected_layers is None
            else protected_layers
        )
        return resolve_qwen4_gdn_layer_state_mode(
            self.layer_idx, mode, protected_layers=eff_protected
        )

    def _effective_state_mode(self, cache) -> str:
        if cache is None:
            return "fp32"
        override = getattr(cache, "_gdn_protected_layers", None)
        return self.state_mode(cache.state_mode, protected_layers=override)

    def _is_native_any_b_protected(self, cache) -> bool:
        if self.layer_idx in GDN_NATIVE_PROTECTED_LAYERS:
            return True
        override = getattr(cache, "_gdn_protected_layers", None) if cache is not None else None
        if override is None:
            override = getattr(self, "_gdn_protected_layers", None)
        return override is not None and self.layer_idx in override

    def _allow_native_any_b(
        self,
        *,
        cache,
        batch_size: int,
        t_len: int,
        exact,
        has_mask: bool,
        q: mx.array,
        g: mx.array,
        beta: mx.array,
        fast_b1: bool = False,
    ) -> tuple[bool, bool]:
        """Return `(protected, allow_native_any_b)` matching `gdn_kernels.py` dispatch gates."""
        protected = self._is_native_any_b_protected(cache)
        if protected or fast_b1 or exact is True or has_mask:
            return protected, False
        on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
        if not on_gpu:
            return protected, False
        g_ndim = 3 if (g.ndim == 4 and int(g.shape[-1]) == 1) else g.ndim
        beta_ndim = 3 if (beta.ndim == 4 and int(beta.shape[-1]) == 1) else beta.ndim
        allowed = resolve_gdn_native_any_b(
            batch_size=batch_size,
            t_len=t_len,
            exact_order=False,
            has_mask=has_mask,
            is_nax=_gdn_kernels._host_is_apple10_nax(),
            on_gpu=on_gpu,
            g_ndim=g_ndim,
            beta_ndim=beta_ndim,
            hk=self.hk,
            hv=self.hv,
            dk=self.dk,
            dv=self.dv,
            layer_idx=self.layer_idx,
            in_dtype=q.dtype,
        )
        return protected, allowed

    def _can_use_b1_gdn_rms_gate(self, y: mx.array, z: mx.array) -> bool:
        return (
            y.dtype == mx.bfloat16
            and z.dtype == mx.bfloat16
            and self.norm.weight.dtype == mx.bfloat16
            and self.hv == 32
            and self.dv == 128
            and self.norm.activation == "sigmoid"
            and self.norm.bf16_exact
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )

    def __call__(
        self,
        x,
        cache: DeltaSlotCache | RollingDeltaSlotCache | None = None,
        *,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        fast_b1=False,
        exact=None,
        exact_verify=False,
        gdn_sink=None,
        tree_parent_ids=None,
        verify_exact_order: bool | None = None,
        deferred_replay: bool = False,
    ):
        b, t, _ = x.shape
        if t == 0:
            return x
        eff_verify_exact = (
            bool(verify_exact_order)
            if verify_exact_order is not None
            else not (
                deferred_replay
                or tree_parent_ids is not None
                or isinstance(cache, RollingDeltaSlotCache)
                or b > 1
            )
        )
        if exact_verify and not eff_verify_exact:
            if not (1 <= t <= 32):
                raise ValueError(
                    f"GDN Tree-WY verify requires 1 <= T <= 32; got {(b, t)}"
                )
            p = _project(x, self._projections(), self._packed, exact=(b == 1))
            is_rolling = isinstance(cache, RollingDeltaSlotCache)
            if is_rolling:
                eff_slots = (
                    _slot_ids(slot_ids, b, cache.b_slots)
                    if slot_ids is not None
                    else tuple(range(b))
                )
                s_idx = mx.array(eff_slots, dtype=mx.int32)
                orig_conv = mx.take(cache.conv_state, s_idx, axis=0)
                orig_rec = cache._raw_rec_base(eff_slots)
            else:
                eff_slots = None
                orig_conv = None if cache is None else cache.conv_state
                orig_rec = None if cache is None else cache._raw_rec_base()
            conv_cur = (
                mx.zeros((b, self.kernel_size - 1, self.channels), dtype=p["qkv"].dtype)
                if orig_conv is None
                else orig_conv
            )
            eff_mode = self._effective_state_mode(cache)
            if cache is not None:
                cache._eff_state_mode = eff_mode
            conv_window = mx.concatenate([conv_cur, p["qkv"]], axis=1)
            if tree_parent_ids is not None:
                from fast_shared.gdn_kernels import compute_gdn_gates, normalize_gdn_qk

                hist_len = self.kernel_size - 1
                if isinstance(tree_parent_ids, mx.array):
                    p_arr = (
                        tree_parent_ids
                        if tree_parent_ids.dtype == mx.int32
                        else tree_parent_ids.astype(mx.int32)
                    )
                    p_2d = (
                        mx.broadcast_to(p_arr[None, :], (b, t))
                        if p_arr.ndim == 1
                        else mx.broadcast_to(p_arr, (b, t))
                    )
                else:
                    p_np = np.asarray(tree_parent_ids, dtype=np.int32)
                    if p_np.ndim == 1:
                        p_np = np.broadcast_to(p_np[None, :], (b, t))
                    p_2d = mx.array(np.ascontiguousarray(p_np, dtype=np.int32), dtype=mx.int32)
                w_2d = self.conv1d.weight[..., 0].astype(mx.float32)  # guard: allow-fp32
                cur = mx.broadcast_to(mx.arange(t, dtype=mx.int32)[None, :], (b, t))
                past = mx.zeros((b, t), dtype=mx.int32)
                acc = (
                    mx.take_along_axis(conv_window, (hist_len + cur)[:, :, None], axis=1).astype(
                        mx.float32
                    )  # guard: allow-fp32
                    * w_2d[:, self.kernel_size - 1][None, None, :]
                )
                neg_one = mx.array(-1, dtype=mx.int32)
                zero_i = mx.array(0, dtype=mx.int32)
                for step in range(1, self.kernel_size):
                    in_tree = cur >= 0
                    safe_cur = mx.maximum(cur, zero_i)
                    next_p = mx.take_along_axis(p_2d, safe_cur, axis=1)
                    cur = mx.where(in_tree, next_p, neg_one)
                    past = mx.where(cur < 0, past + 1, zero_i)
                    tap_idx = mx.where(cur >= 0, hist_len + cur, mx.maximum(hist_len - past, zero_i))
                    tap_val = mx.take_along_axis(conv_window, tap_idx[:, :, None], axis=1).astype(
                        mx.float32
                    )  # guard: allow-fp32
                    acc = acc + tap_val * w_2d[:, self.kernel_size - 1 - step][None, None, :]
                cout = nn.silu(acc.astype(conv_window.dtype))
                qr, kr, vr = mx.split(cout, [self.hk * self.dk, 2 * self.hk * self.dk], axis=-1)
                q_all, k_all = normalize_gdn_qk(
                    qr.reshape(b, t, self.hk, self.dk),
                    kr.reshape(b, t, self.hk, self.dk),
                    self.dk**-0.5,
                    1e-6 / self.dk,
                    bf16_exact=True,
                )
                v_all = vr.reshape(b, t, self.hv, self.dv)
                g_all, beta_all = compute_gdn_gates(
                    self.A_log, p["a"], self.dt_bias, p["b"], bf16_exact=True
                )
            elif self.dk == self.dv:
                conv_w, alog, dtb = self._pre_params(p["qkv"].dtype)
                q_all, k_all, v_all, g_all, beta_all, _ = fused_gdn_pre_recurrence(
                    p["qkv"],
                    conv_cur,
                    _batch_slots(b),
                    conv_w,
                    p["a"],
                    p["b"],
                    alog,
                    dtb,
                    hk=self.hk,
                    hv=self.hv,
                    head_dim=self.dk,
                    inv_scale=self.dk**-0.5,
                    rms_eps=1e-6 / self.dk,
                    valid_lengths=None,
                    bf16_exact=True,
                    conv_w_contiguous=True,
                )
            else:
                q_all, k_all, v_all, g_all, beta_all, _ = self._unequal_heads(
                    p, conv_cur, None
                )
            ring_buf = None if cache is None else cache.replay_ring
            if is_rolling and ring_buf is not None and ring_buf.has_pending and eff_slots is not None:
                sliced = ring_buf.slice_slots(eff_slots)
                if sliced is not None:
                    rk_s, rvt_s, rlg_s, rlens_s = sliced
                    y, v_tilde = gdn_tree_wy_verify(
                        q_all,
                        k_all,
                        v_all,
                        g_all,
                        beta_all,
                        orig_rec,
                        tree_parent_ids,
                        state_mode=eff_mode,
                        exact_order=False,
                        ring_k=rk_s,
                        ring_v_tilde=rvt_s,
                        ring_log_g=rlg_s,
                        ring_lengths=rlens_s,
                    )
                else:
                    y, v_tilde = gdn_tree_wy_verify(
                        q_all,
                        k_all,
                        v_all,
                        g_all,
                        beta_all,
                        orig_rec,
                        tree_parent_ids,
                        state_mode=eff_mode,
                        exact_order=False,
                    )
            else:
                y, v_tilde = gdn_tree_wy_verify(
                    q_all,
                    k_all,
                    v_all,
                    g_all,
                    beta_all,
                    orig_rec,
                    tree_parent_ids,
                    state_mode=eff_mode,
                    exact_order=False,
                    ring_buffer=ring_buf,
                )
            if gdn_sink is not None:
                log_g_all = mx.log(
                    mx.maximum(
                        g_all.astype(mx.float32),  # guard: allow-fp32
                        mx.array(1e-30, dtype=mx.float32),  # guard: allow-fp32
                    )
                )
                p_rec = (
                    tree_parent_ids
                    if (tree_parent_ids is None or isinstance(tree_parent_ids, mx.array))
                    else mx.array(np.asarray(tree_parent_ids, dtype=np.int32), dtype=mx.int32)
                )
                gdn_sink[self.layer_idx] = _GdnVerifyRecord(
                    orig_conv=orig_conv,
                    orig_rec=orig_rec,
                    conv_window=conv_window,
                    q=q_all,
                    k=k_all,
                    v=v_all,
                    g=g_all,
                    beta=beta_all,
                    kernel_size=self.kernel_size,
                    eff_mode=eff_mode,
                    exact_order=False,
                    parent_ids=p_rec,
                    deferred_replay=bool(deferred_replay),
                    v_tilde=v_tilde,
                    log_g=log_g_all,
                )
            z = p["z"].reshape(y.shape)
            if b == 1 and self._can_use_b1_gdn_rms_gate(y, z):
                normed = b1.gdn_rms_gate(y, z, self.norm)
            else:
                normed = self.norm(y, z)
            if b == 1:
                return _exact_linear(self.out_proj, normed.reshape(1, t, -1))
            return self.out_proj(normed.reshape(b, t, -1))
        if exact_verify:
            if isinstance(cache, DeltaSlotCache) and cache.replay_ring is not None and cache.replay_ring.has_pending:
                cache.flush_replay_ring(eff_mode=self._effective_state_mode(cache))
            if b != 1 or not (1 <= t <= 5):
                raise ValueError(
                    f"GDN exact_verify requires B == 1 and 1 <= T <= 5; got {(b, t)}"
                )
            if isinstance(cache, RollingDeltaSlotCache):
                raise ValueError("GDN exact_verify requires DeltaSlotCache, not RollingDeltaSlotCache")
            p = _project(x, self._projections(), self._packed, exact=True)
            orig_conv = None if cache is None else cache.conv_state
            orig_rec = None if cache is None else cache.rec_state
            conv_cur = (
                mx.zeros((1, self.kernel_size - 1, self.channels), dtype=p["qkv"].dtype)
                if orig_conv is None
                else orig_conv
            )
            rec_cur = orig_rec
            eff_mode = self._effective_state_mode(cache)
            if t > 1 and eff_mode == "fp32" and self.dk == self.dv == 128:
                # Single-scan exact FP32 GDN: 0.0 ULP identical to T sequential T=1 scans
                # (no inter-step state requantization in fp32), cutting state DRAM traffic
                # from T*(R+W) to 1*(R+W) on full accept and 2*(R+W) on partial accept.
                conv_w, alog, dtb = self._pre_params(p["qkv"].dtype)
                q_all, k_all, v_all, g_all, beta_all, tail_all = fused_gdn_pre_recurrence(
                    p["qkv"],
                    conv_cur,
                    _batch_slots(1),
                    conv_w,
                    p["a"],
                    p["b"],
                    alog,
                    dtb,
                    hk=self.hk,
                    hv=self.hv,
                    head_dim=self.dk,
                    inv_scale=self.dk**-0.5,
                    rms_eps=1e-6 / self.dk,
                    valid_lengths=None,
                    bf16_exact=True,
                    conv_w_contiguous=True,
                )
                y, rec_end = gdn_delta_update(
                    q_all,
                    k_all,
                    v_all,
                    g_all,
                    beta_all,
                    orig_rec,
                    state_mode=eff_mode,
                    exact_order=True,
                    layer_idx=self.layer_idx,
                )
                if cache is not None:
                    cache.conv_state, cache.rec_state = tail_all, rec_end
                if gdn_sink is not None:
                    gdn_sink[self.layer_idx] = _GdnVerifyRecord(
                        orig_conv=orig_conv,
                        orig_rec=orig_rec,
                        conv_window=mx.concatenate([conv_cur, p["qkv"]], axis=1),
                        q=q_all,
                        k=k_all,
                        v=v_all,
                        g=g_all,
                        beta=beta_all,
                        kernel_size=self.kernel_size,
                        eff_mode=eff_mode,
                    )
            else:
                prefix_states = [(orig_conv, orig_rec)]
                y_parts = []
                for j in range(t):
                    p_j = {name: val[:, j : j + 1, :] for name, val in p.items()}
                    if self.dk == self.dv:
                        conv_w, alog, dtb = self._pre_params(p_j["qkv"].dtype)
                        q_j, k_j, v_j, g_j, beta_j, tail_j = fused_gdn_pre_recurrence(
                            p_j["qkv"],
                            conv_cur,
                            _batch_slots(1),
                            conv_w,
                            p_j["a"],
                            p_j["b"],
                            alog,
                            dtb,
                            hk=self.hk,
                            hv=self.hv,
                            head_dim=self.dk,
                            inv_scale=self.dk**-0.5,
                            rms_eps=1e-6 / self.dk,
                            valid_lengths=None,
                            bf16_exact=True,
                            conv_w_contiguous=True,
                        )
                    else:
                        q_j, k_j, v_j, g_j, beta_j, tail_j = self._unequal_heads(
                            p_j, conv_cur, None
                        )
                    y_j, rec_cur = gdn_delta_update(
                        q_j,
                        k_j,
                        v_j,
                        g_j,
                        beta_j,
                        rec_cur,
                        state_mode=eff_mode,
                        exact_order=True,
                        layer_idx=self.layer_idx,
                    )
                    conv_cur = tail_j
                    prefix_states.append((conv_cur, rec_cur))
                    y_parts.append(y_j)
                if cache is not None:
                    cache.conv_state, cache.rec_state = conv_cur, rec_cur
                if gdn_sink is not None:
                    gdn_sink[self.layer_idx] = prefix_states
                y = y_parts[0] if t == 1 else mx.concatenate(y_parts, axis=1)
            z = p["z"].reshape(y.shape)
            if self._can_use_b1_gdn_rms_gate(y, z):
                normed = b1.gdn_rms_gate(y, z, self.norm)
            else:
                normed = self.norm(y, z)
            return _exact_linear(self.out_proj, normed.reshape(1, t, -1))
        if isinstance(cache, RollingDeltaSlotCache):
            if cache.replay_ring is not None and cache.replay_ring.has_pending:
                cache.flush_replay_ring(eff_mode=self._effective_state_mode(cache))
            slots = _slot_ids(slot_ids, b, cache.b_slots)
            eff_lengths = _valid_lengths(valid_lengths, b, t, active_mask)
            active = [i for i, val in enumerate(eff_lengths) if val > 0]
            if len(active) != b:
                out = mx.zeros(x.shape, dtype=x.dtype)
                if active:
                    rows = mx.array(active, dtype=mx.int32)
                    sub_lens = tuple(eff_lengths[i] for i in active)
                    out[rows] = self(
                        x[rows],
                        cache,
                        slot_ids=tuple(slots[i] for i in active),
                        valid_lengths=sub_lens if any(val != t for val in sub_lens) else None,
                        exact=exact,
                    )
                return out
            is_ragged = any(val != t for val in eff_lengths)
            slot_idx = mx.array(slots, dtype=mx.int32)
            v_lens_arr = mx.array(eff_lengths, dtype=mx.int32) if is_ragged else None
            p = _project(x, self._projections(), self._packed)
            if self.dk == self.dv:
                conv, alog, dtb = self._pre_params(p["qkv"].dtype)
                q, k, v, g, beta, tail = fused_gdn_pre_recurrence(
                    p["qkv"],
                    cache.conv_state,
                    slot_idx,
                    conv,
                    p["a"],
                    p["b"],
                    alog,
                    dtb,
                    hk=self.hk,
                    hv=self.hv,
                    head_dim=self.dk,
                    inv_scale=self.dk**-0.5,
                    rms_eps=1e-6 / self.dk,
                    valid_lengths=v_lens_arr,
                    bf16_exact=True,
                    conv_w_contiguous=True,
                )
            else:
                previous = mx.take(cache.conv_state, slot_idx, axis=0)
                q, k, v, g, beta, tail = self._unequal_heads(p, previous, v_lens_arr)
            use_wy_slot = (
                exact is not True
                and not is_ragged
                and resolve_gdn_chunkwise_wy(
                    self.gdn_chunkwise_wy,
                    t_len=t,
                    exact_order=False,
                    has_mask=False,
                    dk=self.dk,
                    dv=self.dv,
                )
            )
            protected_slot, allow_native_any_b_slot = self._allow_native_any_b(
                cache=cache,
                batch_size=b,
                t_len=t,
                exact=exact,
                has_mask=is_ragged,
                q=q,
                g=g,
                beta=beta,
            )
            y, state = gdn_delta_update_slot_indexed(
                q,
                k,
                v,
                g,
                beta,
                slot_idx,
                codes_pool=cache.rec_codes,
                scales_pool=cache.rec_scales,
                ef_pool=cache.rec_ef,
                state_pool=cache.rec_state,
                state_mode=cache.state_mode,
                valid_lengths=v_lens_arr,
                exact_order=(
                    False
                    if (use_wy_slot or allow_native_any_b_slot)
                    else (exact is not False)
                ),
                chunkwise_wy=True if use_wy_slot else "off",
                layer_idx=self.layer_idx,
                native_any_b=False if protected_slot else None,
            )
            cache.conv_state[slot_idx] = (
                tail if tail.dtype == cache.conv_state.dtype else tail.astype(cache.conv_state.dtype)
            )
            cache.write_slots(slot_idx, state)
            z = p["z"].reshape(y.shape)
            if self._can_use_b1_gdn_rms_gate(y, z):
                normed = b1.gdn_rms_gate(y, z, self.norm)
            else:
                normed = self.norm(y, z)
            out = self.out_proj(normed.reshape(b, t, -1))
            if is_ragged and v_lens_arr is not None:
                v_mask = mx.arange(t, dtype=mx.int32)[None, :] < v_lens_arr[:, None]
                out = mx.where(v_mask[..., None], out, 0)
            return out

        if cache is not None and cache.replay_ring is not None and cache.replay_ring.has_pending:
            cache.flush_replay_ring(eff_mode=self._effective_state_mode(cache))
        p = _project(x, self._projections(), self._packed)
        previous = cache.conv_state if cache is not None else None
        if previous is None:
            previous = mx.zeros(
                (b, self.kernel_size - 1, self.channels), dtype=p["qkv"].dtype
            )
        if self.dk == self.dv:
            conv, alog, dtb = self._pre_params(p["qkv"].dtype)
            q, k, v, g, beta, tail = fused_gdn_pre_recurrence(
                p["qkv"],
                previous,
                _batch_slots(b),
                conv,
                p["a"],
                p["b"],
                alog,
                dtb,
                hk=self.hk,
                hv=self.hv,
                head_dim=self.dk,
                inv_scale=self.dk**-0.5,
                rms_eps=1e-6 / self.dk,
                valid_lengths=valid_lengths,
                bf16_exact=True,
                conv_w_contiguous=True,
            )
        else:
            q, k, v, g, beta, tail = self._unequal_heads(p, previous, valid_lengths)
        state = None if cache is None else cache.rec_state
        unmasked = valid_lengths is None and active_mask is None
        use_wy = (
            exact is not True
            and unmasked
            and resolve_gdn_chunkwise_wy(
                self.gdn_chunkwise_wy,
                t_len=t,
                exact_order=False,
                has_mask=not unmasked,
                dk=self.dk,
                dv=self.dv,
            )
        )
        protected_dense, allow_native_any_b = self._allow_native_any_b(
            cache=cache,
            batch_size=b,
            t_len=t,
            exact=exact,
            has_mask=not unmasked,
            q=q,
            g=g,
            beta=beta,
            fast_b1=fast_b1,
        )
        y, state = gdn_delta_update(
            q,
            k,
            v,
            g,
            beta,
            state,
            state_mode=self._effective_state_mode(cache),
            exact_order=(
                False if (use_wy or allow_native_any_b) else (exact is not False)
            ),
            chunkwise_wy=True if use_wy else "off",
            layer_idx=self.layer_idx,
            native_any_b=False if protected_dense else None,
        )
        if cache is not None:
            cache.conv_state, cache.rec_state = tail, state
        z = p["z"].reshape(y.shape)
        if self._can_use_b1_gdn_rms_gate(y, z):
            normed = b1.gdn_rms_gate(y, z, self.norm)
        else:
            normed = self.norm(y, z)
        return self.out_proj(normed.reshape(b, t, -1))

    def _unequal_heads(self, p, previous, lengths):
        from fast_shared.gdn_kernels import compute_gdn_gates, normalize_gdn_qk

        b, t, _ = p["qkv"].shape
        lengths = mx.full((b,), t, dtype=mx.int32) if lengths is None else lengths
        valid = mx.arange(t)[None, :] < lengths[:, None]
        window = mx.concatenate(
            (previous, mx.where(valid[..., None], p["qkv"], 0)), axis=1
        )
        taps = lengths[:, None, None] + mx.arange(self.kernel_size - 1)[None, :, None]
        tail = mx.contiguous(mx.take_along_axis(window, taps, axis=1))
        q, k, v = mx.split(
            nn.silu(self.conv1d(window)),
            [self.hk * self.dk, 2 * self.hk * self.dk],
            axis=-1,
        )
        q, k = normalize_gdn_qk(
            q.reshape(b, t, self.hk, self.dk),
            k.reshape(b, t, self.hk, self.dk),
            self.dk**-0.5,
            1e-6 / self.dk,
            bf16_exact=True,
        )
        g, beta = compute_gdn_gates(
            self.A_log, p["a"], self.dt_bias, p["b"], bf16_exact=True
        )
        return (
            q,
            k,
            v.reshape(b, t, self.hv, self.dv),
            mx.where(valid[..., None], g, 1),
            mx.where(valid[..., None], beta, 0),
            tail,
        )

    def forward_varlen(
        self,
        x: mx.array,
        cache: RollingDeltaSlotCache,
        *,
        slot_ids: Sequence[int],
        step_lens: Sequence[int],
        cu_seqlens: Sequence[int],
        slot_idx: mx.array,
        cu_arr: mx.array,
        tok_row_arr: mx.array,
        tok_off_arr: mx.array,
        max_seq_len: int,
        exact: bool | None = None,
    ) -> mx.array:
        """Zero-pad packed-varlen GDN forward on `(1, n_tok, hidden_size)` reading/updating `cache[slot_ids]`."""
        _, n_tok, _ = x.shape
        b_act = len(slot_ids)
        if n_tok == 0 or b_act == 0:
            return x
        if cache.replay_ring is not None and cache.replay_ring.has_pending:
            cache.flush_replay_ring(eff_mode=self._effective_state_mode(cache))
        slots = _slot_ids(slot_ids, b_act, cache.b_slots)
        p = _project(x, self._projections(), self._packed)
        if self.dk == self.dv:
            conv, alog, dtb = self._pre_params(p["qkv"].dtype)
            q_g, k_g, v_g, g_g, beta_g, tail = fused_gdn_pre_recurrence_varlen(
                p["qkv"][0],
                cache.conv_state,
                slot_idx,
                cu_arr,
                tok_row_arr,
                tok_off_arr,
                conv,
                p["a"][0],
                p["b"][0],
                alog,
                dtb,
                hk=self.hk,
                hv=self.hv,
                head_dim=self.dk,
                inv_scale=self.dk**-0.5,
                rms_eps=1e-6 / self.dk,
                bf16_exact=True,
                conv_w_contiguous=True,
                all_nonempty=True,
            )
        else:
            q_parts: list[mx.array] = []
            k_parts: list[mx.array] = []
            v_parts: list[mx.array] = []
            g_parts: list[mx.array] = []
            b_parts: list[mx.array] = []
            t_parts: list[mx.array] = []
            for r, sid in enumerate(slots):
                s0, s1 = int(cu_seqlens[r]), int(cu_seqlens[r + 1])
                p_r = {name: val[:, s0:s1, :] for name, val in p.items()}
                prev_r = cache.conv_state[sid : sid + 1]
                q_r, k_r, v_r, g_r, b_r, tail_r = self._unequal_heads(p_r, prev_r, None)
                q_parts.append(q_r[0])
                k_parts.append(k_r[0])
                v_parts.append(v_r[0])
                g_parts.append(g_r[0])
                b_parts.append(b_r[0])
                t_parts.append(tail_r[0])
            q_g = q_parts[0] if len(q_parts) == 1 else mx.concatenate(q_parts, axis=0)
            k_g = k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=0)
            v_g = v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=0)
            g_g = g_parts[0] if len(g_parts) == 1 else mx.concatenate(g_parts, axis=0)
            beta_g = b_parts[0] if len(b_parts) == 1 else mx.concatenate(b_parts, axis=0)
            tail = mx.stack(t_parts, axis=0)

        y_g, state = gdn_delta_update_slot_indexed_varlen(
            q_g,
            k_g,
            v_g,
            g_g,
            beta_g,
            slot_idx,
            cu_arr,
            max_seq_len=max_seq_len,
            codes_pool=cache.rec_codes,
            scales_pool=cache.rec_scales,
            ef_pool=cache.rec_ef,
            state_pool=cache.rec_state,
            state_mode=cache.state_mode,
            exact_order=(exact is not False),
        )
        is_contig_full = b_act == cache.b_slots and slots == tuple(range(b_act))
        tail_cast = (
            tail
            if tail.dtype == cache.conv_state.dtype
            else tail.astype(cache.conv_state.dtype)
        )
        if is_contig_full:
            cache.conv_state = tail_cast
            if isinstance(state, tuple):
                cache.rec_codes, cache.rec_scales = state[0], state[1]
                if len(state) > 2:
                    cache.rec_ef = state[2]
            else:
                cache.rec_state = state
        else:
            cache.conv_state[slot_idx] = tail_cast
            cache.write_slots(slot_idx, state)

        y_4d = y_g[None]
        z = p["z"].reshape(y_4d.shape)
        if self._can_use_b1_gdn_rms_gate(y_4d, z):
            normed = b1.gdn_rms_gate(y_4d, z, self.norm)
        else:
            normed = self.norm(y_4d, z)
        return self.out_proj(normed.reshape(1, n_tok, -1))


class _ExpertProjection(nn.Module):
    def __init__(self, experts, out_dim, in_dim):
        super().__init__()
        self.weight = mx.zeros((experts, out_dim, in_dim))
        self.spec = None

    def __call__(self, x, lhs, rhs, *, sorted_indices=True):
        if (trace := current_trace.get()) is not None:
            trace.record(
                self, "native", "cpu" if mx.default_device() == mx.cpu else "mlx",
                "gather_qmm" if self.spec is not None else "gather_mm",
            )
        if self.spec is not None:
            return mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                self.get("biases"),
                lhs_indices=lhs,
                rhs_indices=rhs,
                sorted_indices=sorted_indices,
                **self.spec,
            )
        weight = self.weight.swapaxes(-1, -2)
        out_dtype = mx.result_type(x.dtype, weight.dtype)
        if mx.default_device() == mx.cpu:
            # MLX CPU GatherMM requires FP32. Preserve the projection's output dtype.
            x, weight = x.astype(mx.float32), weight.astype(mx.float32)
        return mx.gather_mm(
            x,
            weight,
            lhs_indices=lhs,
            rhs_indices=rhs,
            sorted_indices=sorted_indices,
        ).astype(out_dtype)


class _SwitchGLU(nn.Module):
    def __init__(self, config, *, num_experts=None):
        super().__init__()
        e = config.num_experts if num_experts is None else int(num_experts)
        h, i = config.hidden_size, config.moe_intermediate_size
        self.gate_up_proj = _ExpertProjection(e, 2 * i, h)
        self.down_proj = _ExpertProjection(e, h, i)
        self._num_experts = int(e)
        self._hidden_size = int(h)
        self._interm_size = int(i)
        self._offload = None
        self._mixed_n_hot: int | None = None
        self._mixed_n_hot_gu: int | None = None
        self._mixed_n_hot_down: int | None = None
        self._deterministic_dispatch: bool = False

    @property
    def is_mixed_bit(self) -> bool:
        return self._mixed_n_hot is not None

    @property
    def n_hot(self) -> int | None:
        return self._mixed_n_hot

    @property
    def n_hot_gu(self) -> int | None:
        return self._mixed_n_hot_gu if self._mixed_n_hot_gu is not None else self._mixed_n_hot

    @property
    def n_hot_down(self) -> int | None:
        return self._mixed_n_hot_down if self._mixed_n_hot_down is not None else self.n_hot_gu

    def configure_mixed_bit(
        self,
        *,
        n_hot: int,
        n_hot_down: int | None = None,
        num_experts: int | None = None,
        gate_up_proj_q4: _ExpertProjection | None = None,
        gate_up_proj_q3: _ExpertProjection | None = None,
        down_proj_q4: _ExpertProjection | None = None,
        down_proj_q3: _ExpertProjection | None = None,
    ) -> "_SwitchGLU":
        """Bind offline-permuted `[0, n_hot_gu) Q4 | [n_hot_gu, E) Q3` (gate_up) and
        `[0, n_hot_down) Q4 | [n_hot_down, E) Q3` (down) projections under one shared perm."""
        if isinstance(n_hot, bool):
            raise ValueError(f"Mixed-bit n_hot must be an int, not bool ({n_hot!r})")
        if n_hot_down is not None and isinstance(n_hot_down, bool):
            raise ValueError(f"Mixed-bit n_hot_down must be an int or None, not bool ({n_hot_down!r})")
        total_e = self._num_experts if num_experts is None else int(num_experts)
        n_hot_gu = int(n_hot)
        n_hot_dn = n_hot_gu if n_hot_down is None else int(n_hot_down)
        if not 0 <= n_hot_gu <= total_e:
            raise ValueError(
                f"Mixed-bit n_hot={n_hot_gu} out of bounds for num_experts={total_e}"
            )
        if not 0 <= n_hot_dn <= total_e:
            raise ValueError(
                f"Mixed-bit n_hot_down={n_hot_dn} out of bounds for num_experts={total_e}"
            )

        def _check_proj(proj_name: str, proj: _ExpertProjection | None, exp_e: int, exp_bits: int) -> _ExpertProjection | None:
            if exp_e <= 0:
                return None
            if proj is None:
                raise ValueError(
                    f"{proj_name} required when expected experts={exp_e} > 0"
                )
            spec = proj.spec or {}
            if (
                spec.get("mode") != "affine"
                or int(spec.get("bits", 0)) != exp_bits
                or int(spec.get("group_size", 0)) != 64
                or proj.get("biases") is None
            ):
                raise ValueError(
                    f"{proj_name} must be affine Q{exp_bits}_g64 with biases, got {spec}"
                )
            if int(proj.weight.shape[0]) != exp_e:
                raise ValueError(
                    f"{proj_name} has {int(proj.weight.shape[0])} experts, expected {exp_e}"
                )
            return proj

        gate_up_proj_q4 = _check_proj("gate_up_proj_q4", gate_up_proj_q4, n_hot_gu, 4)
        gate_up_proj_q3 = _check_proj("gate_up_proj_q3", gate_up_proj_q3, total_e - n_hot_gu, 3)
        down_proj_q4 = _check_proj("down_proj_q4", down_proj_q4, n_hot_dn, 4)
        down_proj_q3 = _check_proj("down_proj_q3", down_proj_q3, total_e - n_hot_dn, 3)

        # Drop placeholder uniform projections so lazy zeros are never materialized.
        self.pop("gate_up_proj", None)
        self.pop("down_proj", None)
        self.pop("gate_up_proj_q4", None)
        self.pop("gate_up_proj_q3", None)
        self.pop("down_proj_q4", None)
        self.pop("down_proj_q3", None)
        if gate_up_proj_q4 is not None:
            self.gate_up_proj_q4 = gate_up_proj_q4
        if down_proj_q4 is not None:
            self.down_proj_q4 = down_proj_q4
        if gate_up_proj_q3 is not None:
            self.gate_up_proj_q3 = gate_up_proj_q3
        if down_proj_q3 is not None:
            self.down_proj_q3 = down_proj_q3
        self._num_experts = int(total_e)
        self._mixed_n_hot = n_hot_gu
        self._mixed_n_hot_gu = n_hot_gu
        self._mixed_n_hot_down = n_hot_dn
        return self

    def _mixed_tuples(self):
        gu_q4 = self.get("gate_up_proj_q4")
        gu_q3 = self.get("gate_up_proj_q3")
        dn_q4 = self.get("down_proj_q4")
        dn_q3 = self.get("down_proj_q3")
        h_gu = (gu_q4.weight, gu_q4.scales, gu_q4.biases) if gu_q4 is not None else None
        c_gu = (gu_q3.weight, gu_q3.scales, gu_q3.biases) if gu_q3 is not None else None
        h_dn = (dn_q4.weight, dn_q4.scales, dn_q4.biases) if dn_q4 is not None else None
        c_dn = (dn_q3.weight, dn_q3.scales, dn_q3.biases) if dn_q3 is not None else None
        return h_gu, c_gu, h_dn, c_dn

    def _can_qmv_metal(self, x, experts, *, exact: bool) -> int | None:
        if exact or self._offload is not None or self._mixed_n_hot is not None:
            return None
        if getattr(self, "_deterministic_dispatch", False):
            return None
        if os.environ.get("FAST_SILICON_DISABLE_MOE_QMV_METAL", "0") == "1":
            return None
        m_tasks = int(experts.size)
        min_m = 1 if os.environ.get("FAST_SILICON_MOE_QMV_B1", "0") == "1" else 16
        if m_tasks < min_m:
            return None
        gu_spec = self.gate_up_proj.spec
        dn_spec = self.down_proj.spec
        if gu_spec is None or dn_spec is None:
            return None
        if gu_spec.get("mode") != "affine" or dn_spec.get("mode") != "affine":
            return None
        bits = int(gu_spec.get("bits", 0))
        if bits != int(dn_spec.get("bits", 0)) or int(gu_spec.get("group_size", 0)) != 64 or int(dn_spec.get("group_size", 0)) != 64:
            return None
        if self.gate_up_proj.get("biases") is None or self.down_proj.get("biases") is None:
            return None
        if not (
            supports_moe_qmv_metal(
                bits=bits,
                group_size=64,
                k_dim=self._hidden_size,
                n_dim=2 * self._interm_size,
                m_tasks=m_tasks,
                dtype=x.dtype,
                num_experts=self._num_experts,
            )
            and supports_moe_qmv_metal(
                bits=bits,
                group_size=64,
                k_dim=self._interm_size,
                n_dim=self._hidden_size,
                m_tasks=m_tasks,
                dtype=x.dtype,
                num_experts=self._num_experts,
            )
        ):
            return None
        return bits

    def _mixed_gather_qmm_sorted(self, x, experts, h_gu, c_gu, h_dn, c_dn):
        m_tasks = int(experts.size)
        nh_gu = self._mixed_n_hot_gu if self._mixed_n_hot_gu is not None else self._mixed_n_hot
        nh_dn = self._mixed_n_hot_down if self._mixed_n_hot_down is not None else nh_gu
        flat_eids = experts.reshape(-1).astype(mx.uint32)
        order = mx.argsort(flat_eids)
        rhs = flat_eids[order]
        lhs = (order // int(experts.shape[-1])).astype(mx.uint32)
        x_flat = mx.contiguous(x.reshape(-1, self._hidden_size))
        split_gu = (
            compute_mixed_prefill_split(rhs, nh_gu)
            if 0 < nh_gu < self._num_experts
            else None
        )
        split_dn = (
            split_gu
            if nh_dn == nh_gu
            else (
                compute_mixed_prefill_split(rhs, nh_dn)
                if 0 < nh_dn < self._num_experts
                else None
            )
        )
        gu = gather_qmm_mixed_prefill(
            x_flat,
            rhs,
            lhs,
            hot_tuple=h_gu,
            cold_tuple=c_gu,
            n_hot=nh_gu,
            num_experts=self._num_experts,
            n_dim=2 * self._interm_size,
            split=split_gu,
        )
        g, u = mx.split(gu, 2, axis=-1)
        mid = _apply_glu_act(g, u, "silu")
        mid_lhs = mx.arange(m_tasks, dtype=mx.uint32)
        down = gather_qmm_mixed_prefill(
            mid,
            rhs,
            mid_lhs,
            hot_tuple=h_dn,
            cold_tuple=c_dn,
            n_hot=nh_dn,
            num_experts=self._num_experts,
            n_dim=self._hidden_size,
            split=split_dn,
        )
        return down[:, None, :], mx.argsort(order).astype(mx.uint32)

    def _can_mixed_qmv_metal(self, x, m_tasks: int, *, exact: bool = False) -> bool:
        if exact or self._mixed_n_hot is None:
            return False
        if (
            os.environ.get("FAST_SILICON_DISABLE_MOE_QMV_METAL", "0") == "1"
            or bool(getattr(self, "_deterministic_dispatch", False))
        ):
            return False
        nh_gu = self._mixed_n_hot_gu if self._mixed_n_hot_gu is not None else self._mixed_n_hot
        nh_dn = self._mixed_n_hot_down if self._mixed_n_hot_down is not None else nh_gu
        gu_bits: int | tuple[int, int] = (
            3 if nh_gu <= 0 else (4 if nh_gu >= self._num_experts else (4, 3))
        )
        dn_bits: int | tuple[int, int] = (
            3 if nh_dn <= 0 else (4 if nh_dn >= self._num_experts else (4, 3))
        )
        return bool(
            m_tasks <= DEFAULT_MOE_QMV_MAX_M
            and supports_moe_qmv_metal(
                bits=gu_bits,
                group_size=64,
                k_dim=self._hidden_size,
                n_dim=2 * self._interm_size,
                m_tasks=m_tasks,
                dtype=x.dtype,
                num_experts=self._num_experts,
            )
            and supports_moe_qmv_metal(
                bits=dn_bits,
                group_size=64,
                k_dim=self._interm_size,
                n_dim=self._hidden_size,
                m_tasks=m_tasks,
                dtype=x.dtype,
                num_experts=self._num_experts,
            )
        )

    def forward_sorted(self, x, experts, *, exact: bool = False):
        if self._offload is not None:
            from .expert_offload import offload_switch_glu_forward_sorted

            return offload_switch_glu_forward_sorted(self, x, experts)
        if self._mixed_n_hot is not None:
            m_tasks = int(experts.size)
            if m_tasks == 0:
                return mx.zeros((0, 1, self._hidden_size), dtype=x.dtype), mx.zeros(
                    (0,), dtype=mx.uint32
                )
            nh_gu = self._mixed_n_hot_gu if self._mixed_n_hot_gu is not None else self._mixed_n_hot
            nh_dn = self._mixed_n_hot_down if self._mixed_n_hot_down is not None else nh_gu
            h_gu, c_gu, h_dn, c_dn = self._mixed_tuples()
            if self._can_mixed_qmv_metal(x, m_tasks, exact=exact):
                out = moe_qmv_mixed_switch_glu(
                    x,
                    *(h_gu if h_gu is not None else (None, None, None)),
                    *(c_gu if c_gu is not None else (None, None, None)),
                    *(h_dn if h_dn is not None else (None, None, None)),
                    *(c_dn if c_dn is not None else (None, None, None)),
                    experts,
                    n_hot=nh_gu,
                    n_hot_down=nh_dn,
                    k_dim=self._hidden_size,
                    interm_dim=self._interm_size,
                    act="silu",
                )
                return out.reshape(m_tasks, 1, self._hidden_size), _id_inv_order(
                    m_tasks, 1
                )
            return self._mixed_gather_qmm_sorted(x, experts, h_gu, c_gu, h_dn, c_dn)
        order = mx.argsort(experts.reshape(-1))
        rhs = experts.reshape(-1)[order]
        lhs = order // experts.shape[-1]
        x_sorted = x[lhs][:, None, :]
        gate, up = mx.split(self.gate_up_proj(x_sorted, None, rhs), 2, axis=-1)
        down = self.down_proj(fused_swiglu(gate, up), None, rhs)
        return down, mx.argsort(order).astype(mx.uint32)

    def __call__(self, x, experts, *, exact=False):
        if self._offload is not None:
            from .expert_offload import offload_switch_glu_call

            return offload_switch_glu_call(self, x, experts, exact=exact)
        if self._mixed_n_hot is not None:
            m_tasks = int(experts.size)
            if m_tasks == 0:
                return mx.zeros((*experts.shape, self._hidden_size), dtype=x.dtype)
            nh_gu = self._mixed_n_hot_gu if self._mixed_n_hot_gu is not None else self._mixed_n_hot
            nh_dn = self._mixed_n_hot_down if self._mixed_n_hot_down is not None else nh_gu
            h_gu, c_gu, h_dn, c_dn = self._mixed_tuples()
            if self._can_mixed_qmv_metal(x, m_tasks, exact=bool(exact)):
                return moe_qmv_mixed_switch_glu(
                    x,
                    *(h_gu if h_gu is not None else (None, None, None)),
                    *(c_gu if c_gu is not None else (None, None, None)),
                    *(h_dn if h_dn is not None else (None, None, None)),
                    *(c_dn if c_dn is not None else (None, None, None)),
                    experts,
                    n_hot=nh_gu,
                    n_hot_down=nh_dn,
                    k_dim=self._hidden_size,
                    interm_dim=self._interm_size,
                    act="silu",
                )
            down_s, inv_order = self._mixed_gather_qmm_sorted(x, experts, h_gu, c_gu, h_dn, c_dn)
            return down_s[inv_order].reshape(*experts.shape, self._hidden_size)
        qmv_bits = self._can_qmv_metal(x, experts, exact=exact)
        if qmv_bits is not None:
            if (trace := current_trace.get()) is not None:
                trace.record(self, "native", "metal", "qmv")
            return moe_qmv_uniform_switch_glu(
                x,
                self.gate_up_proj.weight,
                self.gate_up_proj.scales,
                self.gate_up_proj.biases,
                self.down_proj.weight,
                self.down_proj.scales,
                self.down_proj.biases,
                experts,
                bits=qmv_bits,
                k_dim=self._hidden_size,
                interm_dim=self._interm_size,
                act="silu",
            )
        if exact or experts.size < 64:
            gate, up = mx.split(
                self.gate_up_proj(
                    x[:, None, None, :], None, experts, sorted_indices=False
                ),
                2,
                axis=-1,
            )
            down = self.down_proj(
                fused_swiglu(gate, up), None, experts, sorted_indices=False
            )
            return down.squeeze(-2)
        order = mx.argsort(experts.reshape(-1))
        rhs = experts.reshape(-1)[order]
        lhs = order // experts.shape[-1]
        x_sorted = x[lhs][:, None, :]
        gate, up = mx.split(self.gate_up_proj(x_sorted, None, rhs), 2, axis=-1)
        down = self.down_proj(fused_swiglu(gate, up), None, rhs)
        return down[mx.argsort(order)].reshape(*experts.shape, x.shape[-1])


class _SharedExpert(nn.Module):
    def __init__(self, h, i):
        super().__init__()
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)
        self._packed = None

    def _projections(self):
        return [("gate", self.gate_proj), ("up", self.up_proj)]

    def pack(self, *, release_sources=False):
        _pack_into(
            self,
            self._projections(),
            release_sources=release_sources,
            sources=[(self, "gate_proj"), (self, "up_proj")],
        )
        return self

    def __call__(self, x, *, exact=False):
        p = _project(x, self._projections(), self._packed, exact=exact)
        mid = fused_swiglu(p["gate"], p["up"])
        return _exact_linear(self.down_proj, mid) if exact else self.down_proj(mid)


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen4Config, *, fp32_router: bool = False):
        super().__init__()
        h = config.hidden_size
        self.gate = nn.Linear(h, config.num_experts, bias=False)
        self.switch_mlp = _SwitchGLU(config)
        self.shared_expert = _SharedExpert(h, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(h, 1, bias=False)
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.fp32_router = bool(fp32_router)
        object.__setattr__(self, "_sg_w_bf16", None)
        object.__setattr__(self, "_sg_w_bf16_key", None)

    def pack(self, *, release_sources=False):
        self.shared_expert.pack(release_sources=release_sources)
        # Pre-dequantize quantized `shared_expert_gate` into a private BF16 sidecar (+4 KiB/layer = +160 KiB)
        # without mutating `self.shared_expert_gate` so module-tree / 0.0 ULP pack() invariants hold
        # while fused `b1.moe_route_b1` / `b1.moe_route_b1_fp32` unlocks on all mlx-community checkpoints.
        sg = self.shared_expert_gate
        if type(sg) is nn.QuantizedLinear and sg.get("bias") is None:
            w_deq = mx.dequantize(
                sg.weight,
                sg.scales,
                sg.get("biases"),
                group_size=sg.group_size,
                bits=sg.bits,
                mode=sg.mode,
                dtype=mx.bfloat16,
            )
            mx.eval(w_deq)  # guard: allow-eval
            object.__setattr__(self, "_sg_w_bf16", w_deq)
            object.__setattr__(self, "_sg_w_bf16_key", (sg, sg.weight, sg.scales, sg.get("biases")))
        else:
            object.__setattr__(self, "_sg_w_bf16", None)
            object.__setattr__(self, "_sg_w_bf16_key", None)
        return self

    def route(self, x, *, exact=False):
        det_route = bool(getattr(self, "_deterministic_dispatch", False))
        if self.fp32_router or det_route:
            flat = x.reshape(-1, x.shape[-1])
            if self._can_fast_fp32_route(flat):
                sg_w = self._fast_sg_weight()
                logits_f32 = b1.moe_gate_logits_fp32(flat, self.gate.weight)
                indices, scores, _ = b1.moe_route_fp32(logits_f32, flat, sg_w)
                return (
                    indices.reshape(*x.shape[:-1], self.top_k),
                    scores.reshape(*x.shape[:-1], self.top_k),
                )
            if self._can_fast_fp32_gate(flat):
                logits = b1.moe_gate_logits_fp32(
                    flat, self.gate.weight, bias=self.gate.get("bias")
                ).reshape(*x.shape[:-1], int(self.gate.weight.shape[0]))
            else:
                weight = self.gate.weight
                if isinstance(self.gate, nn.QuantizedLinear):
                    weight = mx.dequantize(
                        weight,
                        self.gate.scales,
                        self.gate.get("biases"),
                        group_size=self.gate.group_size,
                        bits=self.gate.bits,
                        mode=self.gate.mode,
                        dtype=mx.float32,
                    )
                bias = self.gate.get("bias")
                supported = (mx.bfloat16, mx.float16, mx.float32)
                if (
                    flat.ndim == 2
                    and flat.dtype in supported
                    and weight.ndim == 2
                    and weight.shape[1] == flat.shape[1]
                    and weight.dtype in supported
                    and (
                        bias is None
                        or (bias.ndim == 1 and bias.shape[0] == weight.shape[0] and bias.dtype in supported)
                    )
                ):
                    logits = b1.moe_gate_logits_fp32(flat, weight, bias=bias).reshape(
                        *x.shape[:-1], int(weight.shape[0])
                    )
                else:
                    w_t = weight.astype(mx.float32).T
                    if (exact or det_route) and x.size > x.shape[-1]:
                        flat_f32 = flat.astype(mx.float32)
                        logits = mx.concatenate(
                            [flat_f32[j : j + 1] @ w_t for j in range(int(flat_f32.shape[0]))],
                            axis=0,
                        ).reshape(*x.shape[:-1], int(w_t.shape[-1]))
                    else:
                        logits = x.astype(mx.float32) @ w_t
                    if bias is not None:
                        logits = logits + bias.astype(mx.float32)
        elif isinstance(self.gate, nn.QuantizedLinear):
            x_bf = x.astype(mx.bfloat16)
            logits = (
                _exact_linear(self.gate, x_bf).astype(mx.bfloat16)
                if exact
                else self.gate(x_bf).astype(mx.bfloat16)
            )
        else:
            x_bf = x.astype(mx.bfloat16)
            w_bf = self.gate.weight.astype(mx.bfloat16)
            if exact and x_bf.size > x_bf.shape[-1]:
                x_3d = x_bf.reshape(1, -1, x_bf.shape[-1]) if x_bf.ndim != 3 else x_bf
                logits_3d = multi_row_gemv_exact_bf16(x_3d, w_bf)
                if logits_3d is not None:
                    logits = logits_3d.reshape(*x.shape[:-1], int(w_bf.shape[0]))
                else:
                    flat = x_bf.reshape(-1, x_bf.shape[-1])
                    w_t = w_bf.T
                    logits = mx.concatenate(
                        [flat[j : j + 1] @ w_t for j in range(int(flat.shape[0]))],
                        axis=0,
                    ).reshape(*x.shape[:-1], int(w_bf.shape[0]))
            else:
                logits = x_bf @ w_bf.T
            if self.gate.get("bias") is not None:
                logits = logits + self.gate.bias.astype(mx.bfloat16)
        probs = mx.softmax(logits, axis=-1, precise=True)
        if det_route:
            # Canonical descending top-k sort prevents non-deterministic `argpartition` tie/order drift.
            indices = mx.stop_gradient(mx.argsort(-probs, axis=-1)[..., : self.top_k])
        else:
            indices = mx.stop_gradient(
                mx.argpartition(probs, kth=-self.top_k, axis=-1)[..., -self.top_k :]
            )
        scores = mx.take_along_axis(probs, indices, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return indices, scores

    def _fast_sg_weight(self):
        sg = self.shared_expert_gate
        if type(sg) is nn.QuantizedLinear and sg.get("bias") is None:
            sg_cached = getattr(self, "_sg_w_bf16", None)
            sg_key = getattr(self, "_sg_w_bf16_key", None)
            if (
                sg_cached is not None
                and sg_key is not None
                and sg_key[0] is sg
                and sg_key[1] is sg.weight
                and sg_key[2] is sg.scales
                and sg_key[3] is sg.get("biases")
            ):
                return sg_cached
            return None
        if type(sg) is nn.Linear and sg.get("bias") is None:
            return sg.weight
        return None

    def _project_shared_expert_gate_fp32(self, flat: mx.array, *, exact: bool = False) -> mx.array:
        """Compute exact FP32 `shared_expert_gate` logits (`0.0` ULP batch-invariant) via hoisted FP32 router."""
        sg = self.shared_expert_gate
        supported = (mx.bfloat16, mx.float16, mx.float32)
        if type(sg) is nn.Linear:
            w = sg.weight
            bias = sg.get("bias")
            if (
                flat.ndim == 2
                and flat.dtype in supported
                and w.ndim == 2
                and w.shape[1] == flat.shape[1]
                and w.dtype in supported
                and (
                    bias is None
                    or (bias.ndim == 1 and bias.shape[0] == w.shape[0] and bias.dtype in supported)
                )
            ):
                return b1.moe_gate_logits_fp32(flat, w, bias=bias)
        elif type(sg) is nn.QuantizedLinear:
            bias = sg.get("bias")
            if flat.ndim == 2 and flat.dtype in supported:
                w_deq = mx.dequantize(
                    sg.weight,
                    sg.scales,
                    sg.get("biases"),
                    group_size=sg.group_size,
                    bits=sg.bits,
                    mode=sg.mode,
                    dtype=mx.float32,
                )
                if w_deq.ndim == 2 and w_deq.shape[1] == flat.shape[1] and (
                    bias is None
                    or (bias.ndim == 1 and bias.shape[0] == w_deq.shape[0] and bias.dtype in supported)
                ):
                    return b1.moe_gate_logits_fp32(flat, w_deq, bias=bias)
        # Preserve `__call__` on subclasses (LoRA/adapters/test callables) without bypassing overrides.
        if exact and int(flat.shape[0]) > 1:
            raw = mx.concatenate(
                [sg(flat[j : j + 1]) for j in range(int(flat.shape[0]))],
                axis=0,
            ).reshape(-1, 1)
        else:
            raw = _linear_rows(sg, flat).reshape(-1, 1)
        return raw.astype(mx.float32)

    def _can_fast_fp32_gate(self, flat):
        if (
            not self.fp32_router
            or flat.ndim != 2
            or flat.shape[0] < 1
            or flat.shape[1] < 1
            or flat.dtype not in (mx.bfloat16, mx.float16, mx.float32)
            or not isinstance(self.gate, nn.Linear)
            or self.gate.weight.ndim != 2
            or self.gate.weight.shape[0] < 1
            or self.gate.weight.shape[1] != flat.shape[1]
            or self.gate.weight.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        ):
            return False
        bias = self.gate.get("bias")
        return bias is None or (
            bias.ndim == 1
            and bias.shape[0] == self.gate.weight.shape[0]
            and bias.dtype in (mx.bfloat16, mx.float16, mx.float32)
        )

    def _can_fast_fp32_route(self, flat):
        if (
            not self._can_fast_fp32_gate(flat)
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
            or flat.shape[1] != 2048
            or flat.dtype != mx.bfloat16
            or self.gate.weight.shape != (256, 2048)
            or self.gate.weight.dtype != mx.bfloat16
            or self.gate.get("bias") is not None
            or self.top_k != 8
            or not self.norm_topk_prob
        ):
            return False
        sg_w = self._fast_sg_weight()
        return (
            sg_w is not None
            and sg_w.shape == (1, 2048)
            and sg_w.dtype == mx.bfloat16
        )

    def _can_fast_b1_route(self, flat):
        if (
            flat.shape != (1, 2048)
            or flat.dtype != mx.bfloat16
            or self.top_k != 8
            or not self.norm_topk_prob
            # BF16 decode must use the checkpoint's quantized projection when present.
            or isinstance(self.shared_expert_gate, nn.QuantizedLinear)
            or not isinstance(self.gate, nn.Linear)
            or self.gate.weight.shape != (256, 2048)
            or self.gate.weight.dtype != mx.bfloat16
            or self.gate.get("bias") is not None
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
        ):
            return False
        sg_w = self._fast_sg_weight()
        return (
            sg_w is not None
            and sg_w.shape == (1, 2048)
            and sg_w.dtype == mx.bfloat16
        )

    def components_sorted(self, x):
        flat = x.reshape(-1, x.shape[-1])
        if self._can_fast_fp32_route(flat):
            sg_w = self._fast_sg_weight()
            logits_f32 = b1.moe_gate_logits_fp32(flat, self.gate.weight)
            indices, scores, shared_gate = b1.moe_route_fp32(logits_f32, flat, sg_w)
            down, inv_order = self.switch_mlp.forward_sorted(flat, indices)
            shared = self.shared_expert(flat)
            return down, inv_order, scores, shared, shared_gate
        indices, scores = self.route(flat)
        down, inv_order = self.switch_mlp.forward_sorted(flat, indices)
        shared = self.shared_expert(flat)
        if self.fp32_router:
            sg_raw = self._project_shared_expert_gate_fp32(flat)
            shared_gate = mx.sigmoid(sg_raw)
            return down, inv_order, scores.astype(mx.float32), shared, shared_gate
        sg_raw = _linear_rows(self.shared_expert_gate, flat)
        shared_gate = mx.sigmoid(sg_raw)
        return (
            down,
            inv_order,
            scores if scores.dtype == down.dtype else scores.astype(down.dtype),
            shared,
            shared_gate,
        )

    def components(self, x, *, fast_b1=False, exact=False):
        if exact:
            x_3d = x.reshape(1, -1, x.shape[-1]) if x.ndim != 3 else x
            flat = x.reshape(-1, x.shape[-1])
            if self._can_fast_fp32_route(flat):
                sg_w = self._fast_sg_weight()
                logits_f32 = b1.moe_gate_logits_fp32(flat, self.gate.weight)
                indices, scores, shared_gate = b1.moe_route_fp32(logits_f32, flat, sg_w)
                y = self.switch_mlp(flat, indices, exact=True)
                shared = self.shared_expert(x_3d, exact=True).reshape(-1, x.shape[-1])
                return y, scores, shared, shared_gate
            indices, scores = self.route(x_3d, exact=True)
            flat_idx = indices.reshape(-1, self.top_k)
            flat_scores = scores.reshape(-1, self.top_k)
            y = self.switch_mlp(flat, flat_idx, exact=True)
            shared = self.shared_expert(x_3d, exact=True).reshape(-1, x.shape[-1])
            if self.fp32_router:
                sg_raw = self._project_shared_expert_gate_fp32(flat, exact=True)
                return (
                    y,
                    flat_scores.astype(mx.float32),
                    shared,
                    mx.sigmoid(sg_raw),
                )
            sg_raw = _exact_linear(self.shared_expert_gate, x_3d).reshape(-1, 1)
            shared_gate = mx.sigmoid(sg_raw)
            return y, flat_scores.astype(y.dtype), shared, shared_gate
        flat = x.reshape(-1, x.shape[-1])
        if self._can_fast_fp32_route(flat):
            sg_w = self._fast_sg_weight()
            logits_f32 = b1.moe_gate_logits_fp32(flat, self.gate.weight)
            indices, scores, shared_gate = b1.moe_route_fp32(logits_f32, flat, sg_w)
            y = self.switch_mlp(flat, indices)
            shared = self.shared_expert(flat)
            return y, scores, shared, shared_gate
        if not self.fp32_router and fast_b1 and self._can_fast_b1_route(flat):
            sg_w = self._fast_sg_weight()
            logits = self.gate(flat)
            indices, scores, shared_gate = b1.moe_route_b1(
                logits, flat, sg_w
            )
            y = self.switch_mlp(flat, indices)
            shared = self.shared_expert(flat)
            return y, scores if scores.dtype == y.dtype else scores.astype(y.dtype), shared, shared_gate
        indices, scores = self.route(flat)
        y = self.switch_mlp(flat, indices)
        shared = self.shared_expert(flat)
        if self.fp32_router:
            sg_raw = self._project_shared_expert_gate_fp32(flat)
            return (
                y,
                scores.astype(mx.float32),
                shared,
                mx.sigmoid(sg_raw),
            )
        sg_raw = _linear_rows(self.shared_expert_gate, flat)
        shared_gate = mx.sigmoid(sg_raw)
        return y, scores.astype(y.dtype), shared, shared_gate

    def __call__(self, x, *, fast_b1=False, exact=False):
        y, scores, shared, shared_gate = self.components(x, fast_b1=fast_b1, exact=exact)
        if self.fp32_router:
            # Exact FP32 router+combine: accumulate weighted experts and shared
            # expert in float32 before casting back to the residual activation dtype.
            routed = (
                y.astype(mx.float32) * scores.astype(mx.float32)[..., None]
            ).sum(axis=-2)
            combined = routed + shared.astype(mx.float32) * shared_gate.astype(mx.float32)
            return combined.astype(y.dtype).reshape(x.shape)
        routed = (y * scores[..., None]).sum(axis=-2)
        return (routed + shared * shared_gate).reshape(x.shape)


class Qwen4DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen4Config,
        layer_idx: int,
        *,
        layer_type=None,
        enable_ple=True,
        fp32_router: bool = False,
    ):
        super().__init__()
        self.layer_type = layer_type or config.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        self.ple = None
        if enable_ple and layer_idx + 1 in config.ple_layer_ids:
            from .ple import Qwen4PLELayer

            self.ple = Qwen4PLELayer(
                config.hidden_size,
                ple_embed_dim=config.ple_embed_dim,
                hc_count=config.hc_count,
                eps=config.rms_norm_eps,
                kernel_size=config.ple_conv_kernel_size,
                dilation=config.ngram_size,
            )
        if self.is_linear:
            self.linear_attn = Qwen4GatedDeltaNet(config, layer_idx)
        else:
            rope = config.rope_parameters
            self.self_attn = Qwen4SparseAttention(
                config.hidden_size,
                n_heads=config.num_attention_heads,
                n_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                index_heads=config.indexer_n_heads,
                index_head_dim=config.indexer_head_dim,
                compress_ratio=config.indexer_compress_ratio,
                block_topk=max(
                    1, config.indexer_budget // config.indexer_compress_ratio
                ),
                eps=config.rms_norm_eps,
                reference_bf16=not fp32_router,
                attention_bias=config.attention_bias,
                partial_rotary_factor=rope.get(
                    "partial_rotary_factor", config.partial_rotary_factor
                ),
                rope_theta=rope["rope_theta"],
                mrope_section=rope["mrope_section"],
            )
        self.mlp = Qwen4SparseMoeBlock(config, fp32_router=fp32_router)
        self.attn_hyper_connection = _mixer(config)
        self.mlp_hyper_connection = _mixer(config)

    def pack(self, *, release_sources=False):
        modules = [
            self.ple,
            self.linear_attn if self.is_linear else self.self_attn,
            self.mlp,
            self.attn_hyper_connection,
            self.mlp_hyper_connection,
        ]
        for module in modules:
            if module is not None:
                module.pack(release_sources=release_sources)
        return self

    def decode_b1(
        self,
        hidden,
        normed,
        cache,
        *,
        ple_state=None,
        ple_embeds=None,
        next_norm=None,
        fast_attn_hc: bool | None = None,
        fast_mlp_hc: bool | None = None,
        sparse_already_mapped: bool = False,
    ):
        if self.ple is not None:
            hidden = hidden + self.ple(
                hidden, ple_embeds.astype(hidden.dtype), ple_state
            )
            normed = None
        attn_hc = self.attn_hyper_connection
        if normed is None:
            normed = b1.hc_norm(hidden, attn_hc.hc_norm)
        mixed, gates = _mix_hc_b1(attn_hc, normed, use_fast=fast_attn_hc)
        if self.is_linear:
            branch = self.linear_attn(mixed, cache, fast_b1=True)
        elif sparse_already_mapped:
            branch = self.self_attn(
                mixed, cache=cache, fast_b1=True, already_mapped=True
            )
        else:
            branch = self.self_attn(mixed, cache=cache, fast_b1=True)

        if branch.dtype != hidden.dtype:
            branch = branch.astype(hidden.dtype)
        mlp_hc = self.mlp_hyper_connection
        hidden, normed = b1.hc_write_norm(hidden, branch, gates, mlp_hc.hc_norm)
        mixed, gates = _mix_hc_b1(mlp_hc, normed, use_fast=fast_mlp_hc)
        y, scores, shared, shared_gate = self.mlp.components(mixed, fast_b1=True)
        if next_norm is None:
            write_fn = (
                b1.moe_write_norm_prefill_fp32
                if self.mlp.fp32_router
                else b1.moe_write_norm_prefill
            )
            return write_fn(
                hidden,
                y,
                _id_inv_order(1, self.mlp.top_k),
                scores,
                shared,
                shared_gate,
                gates,
                None,
            )
        if self.mlp.fp32_router:
            return b1.moe_write_norm_fp32(
                hidden, y, scores, shared, shared_gate, gates, next_norm
            )
        return b1.moe_write_norm(
            hidden, y, scores, shared, shared_gate, gates, next_norm
        )

    def prefill_fused(
        self,
        hidden,
        normed,
        cache=None,
        *,
        ple_state=None,
        ple_embeds_override=None,
        position_ids=None,
        valid_lengths=None,
        next_norm=None,
        sparse_already_mapped: bool = False,
    ):
        if self.ple is not None:
            if ple_embeds_override is None:
                raise ValueError("PLE requires token IDs or precomputed embeddings")
            hidden = hidden + self.ple(
                hidden, ple_embeds_override.astype(hidden.dtype), ple_state
            )
            normed = None
        attn_hc = self.attn_hyper_connection
        if normed is None:
            normed = b1.hc_norm(hidden, attn_hc.hc_norm)
        mixed, gates = attn_hc.mix_from_normed(normed)
        if self.is_linear:
            branch = self.linear_attn(mixed, cache, valid_lengths=valid_lengths)
        elif sparse_already_mapped:
            branch = self.self_attn(
                mixed,
                cache=cache,
                position_ids=position_ids,
                already_mapped=True,
            )
        else:
            branch = self.self_attn(mixed, cache=cache, position_ids=position_ids)
        if branch.dtype != hidden.dtype:
            branch = branch.astype(hidden.dtype)
        mlp_hc = self.mlp_hyper_connection
        hidden, normed = b1.hc_write_norm(hidden, branch, gates, mlp_hc.hc_norm)
        mixed, gates = mlp_hc.mix_from_normed(normed)
        if mixed.shape[0] * mixed.shape[1] * self.mlp.top_k >= 64:
            down, inv_order, scores, shared, shared_gate = self.mlp.components_sorted(
                mixed
            )
            write_fn = (
                b1.moe_write_norm_prefill_fp32
                if self.mlp.fp32_router
                else b1.moe_write_norm_prefill
            )
            return write_fn(
                hidden, down, inv_order, scores, shared, shared_gate, gates, next_norm
            )
        if (
            int(hidden.shape[0]) == 1
            and int(hidden.shape[-1]) == 8192
            and self.mlp.top_k == 8
            and hidden.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            y, scores, shared, shared_gate = self.mlp.components(mixed)
            if y.dtype != hidden.dtype:
                y = y.astype(hidden.dtype)
            if shared.dtype != hidden.dtype:
                shared = shared.astype(hidden.dtype)
            if not self.mlp.fp32_router:
                if scores.dtype != hidden.dtype:
                    scores = scores.astype(hidden.dtype)
                if shared_gate.dtype != hidden.dtype:
                    shared_gate = shared_gate.astype(hidden.dtype)
            t_len = int(hidden.shape[1])
            write_fn = (
                b1.moe_write_norm_prefill_fp32
                if self.mlp.fp32_router
                else b1.moe_write_norm_prefill
            )
            return write_fn(
                hidden,
                y,
                _id_inv_order(t_len, self.mlp.top_k),
                scores,
                shared,
                shared_gate,
                gates,
                next_norm,
            )
        mlp_out = self.mlp(mixed)
        if mlp_out.dtype != hidden.dtype:
            mlp_out = mlp_out.astype(hidden.dtype)
        if next_norm is None:
            return hc_write(hidden, mlp_out, gates), None
        return b1.hc_write_norm(hidden, mlp_out, gates, next_norm)

    def verify_fused(
        self,
        hidden,
        normed,
        cache,
        *,
        ple_state=None,
        ple_embeds_override=None,
        position_ids=None,
        gdn_sink=None,
        ple_window_out=None,
        next_norm=None,
        sparse_already_mapped: bool = False,
    ):
        """0.0 ULP bit-exact fused `B=1, 1 <= T <= 5` verify layer reusing Metal HC/MoE epilogues."""
        if self.ple is not None:
            if ple_embeds_override is None:
                raise ValueError("PLE requires token IDs or precomputed embeddings")
            hidden = hidden + self.ple(
                hidden,
                ple_embeds_override.astype(hidden.dtype),
                ple_state,
                exact=True,
                spec_window_out=ple_window_out,
            )
            normed = None
        attn_hc = self.attn_hyper_connection
        if normed is None:
            normed = b1.hc_norm(hidden, attn_hc.hc_norm)
        mixed, gates = attn_hc.mix_from_normed(normed, exact=True)
        if self.is_linear:
            branch = self.linear_attn(
                mixed,
                cache,
                exact_verify=True,
                gdn_sink=gdn_sink,
            )
        elif sparse_already_mapped:
            branch = self.self_attn(
                mixed,
                cache=cache,
                position_ids=position_ids,
                exact=True,
                already_mapped=True,
            )
        else:
            branch = self.self_attn(
                mixed,
                cache=cache,
                position_ids=position_ids,
                exact=True,
            )
        if branch.dtype != hidden.dtype:
            branch = branch.astype(hidden.dtype)
        mlp_hc = self.mlp_hyper_connection
        hidden, normed = b1.hc_write_norm(hidden, branch, gates, mlp_hc.hc_norm)
        mixed, gates = mlp_hc.mix_from_normed(normed, exact=True)
        y, scores, shared, shared_gate = self.mlp.components(mixed, exact=True)
        t_len = int(hidden.shape[1])
        write_fn = (
            b1.moe_write_norm_prefill_fp32
            if self.mlp.fp32_router
            else b1.moe_write_norm_prefill
        )
        return write_fn(
            hidden,
            y,
            _id_inv_order(t_len, self.mlp.top_k),
            scores,
            shared,
            shared_gate,
            gates,
            next_norm,
        )

    def __call__(
        self,
        hidden,
        cache=None,
        *,
        ple_state=None,
        ple_embeds_override=None,
        position_ids=None,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        exact=None,
        exact_verify=False,
        gdn_sink=None,
        ple_window_out=None,
        tree_parent_ids=None,
        verify_exact_order: bool = True,
        deferred_replay: bool = False,
        sparse_already_mapped: bool = False,
    ):
        if self.ple is not None:
            if ple_embeds_override is None:
                raise ValueError("PLE requires token IDs or precomputed embeddings")
            hidden = hidden + self.ple(
                hidden,
                ple_embeds_override.astype(hidden.dtype),
                ple_state,
                slot_ids=slot_ids,
                valid_lengths=valid_lengths,
                exact=exact_verify,
                spec_window_out=ple_window_out,
            )
        mixed, streams, gates = self.attn_hyper_connection(hidden, exact=exact_verify)
        if self.is_linear:
            branch = self.linear_attn(
                mixed,
                cache,
                slot_ids=slot_ids,
                active_mask=active_mask,
                valid_lengths=valid_lengths,
                exact=exact,
                exact_verify=exact_verify,
                gdn_sink=gdn_sink,
                tree_parent_ids=tree_parent_ids,
                verify_exact_order=verify_exact_order,
                deferred_replay=deferred_replay,
            )
        elif sparse_already_mapped:
            branch = self.self_attn(
                mixed,
                cache=cache,
                position_ids=position_ids,
                slot_ids=slot_ids,
                active_mask=active_mask,
                valid_lengths=valid_lengths,
                exact=exact_verify,
                already_mapped=True,
            )
        else:
            branch = self.self_attn(
                mixed,
                cache=cache,
                position_ids=position_ids,
                slot_ids=slot_ids,
                active_mask=active_mask,
                valid_lengths=valid_lengths,
                exact=exact_verify,
            )
        hidden = hc_write(streams, branch, gates)
        mixed, streams, gates = self.mlp_hyper_connection(hidden, exact=exact_verify)
        return hc_write(streams, self.mlp(mixed, exact=exact_verify), gates)

    def forward_varlen(
        self,
        hidden: mx.array,
        normed: mx.array | None,
        cache,
        *,
        ple_state=None,
        ple_embeds_override=None,
        slot_ids: Sequence[int],
        step_lens: Sequence[int],
        cu_seqlens: Sequence[int],
        slot_idx: mx.array,
        cu_arr: mx.array,
        tok_row_arr: mx.array,
        tok_off_arr: mx.array,
        max_seq_len: int,
        flat_slot_arr: mx.array,
        flat_col_arr: mx.array | None = None,
        exact: bool | None = None,
        next_norm=None,
        use_fused_hc: bool = False,
        sparse_already_mapped: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """Zero-pad packed-varlen decoder layer forward on `(1, n_tok, hc_count * H)`."""
        if self.ple is not None:
            if ple_embeds_override is None:
                raise ValueError("PLE requires token IDs or precomputed embeddings")
            hidden = hidden + self.ple.forward_varlen(
                hidden,
                ple_embeds_override.astype(hidden.dtype),
                ple_state,
                slot_ids=slot_ids,
                step_lens=step_lens,
                cu_seqlens=cu_seqlens,
            )
            normed = None
        if use_fused_hc:
            attn_hc = self.attn_hyper_connection
            if normed is None:
                normed = b1.hc_norm(hidden, attn_hc.hc_norm)
            mixed, gates = attn_hc.mix_from_normed(normed)
            if self.is_linear:
                branch = self.linear_attn.forward_varlen(
                    mixed,
                    cache,
                    slot_ids=slot_ids,
                    step_lens=step_lens,
                    cu_seqlens=cu_seqlens,
                    slot_idx=slot_idx,
                    cu_arr=cu_arr,
                    tok_row_arr=tok_row_arr,
                    tok_off_arr=tok_off_arr,
                    max_seq_len=max_seq_len,
                    exact=exact,
                )
            else:
                assert flat_col_arr is not None
                branch = self.self_attn.forward_varlen(
                    mixed,
                    cache,
                    slot_ids=slot_ids,
                    step_lens=step_lens,
                    cu_seqlens=cu_seqlens,
                    flat_slot_arr=flat_slot_arr,
                    flat_col_arr=flat_col_arr,
                    already_mapped=sparse_already_mapped,
                )
            if branch.dtype != hidden.dtype:
                branch = branch.astype(hidden.dtype)
            mlp_hc = self.mlp_hyper_connection
            hidden, normed = b1.hc_write_norm(hidden, branch, gates, mlp_hc.hc_norm)
            mixed, gates = mlp_hc.mix_from_normed(normed)
            if mixed.shape[0] * mixed.shape[1] * self.mlp.top_k >= 64:
                down, inv_order, scores, shared, shared_gate = self.mlp.components_sorted(
                    mixed
                )
                write_fn = (
                    b1.moe_write_norm_prefill_fp32
                    if self.mlp.fp32_router
                    else b1.moe_write_norm_prefill
                )
                return write_fn(
                    hidden, down, inv_order, scores, shared, shared_gate, gates, next_norm
                )
            mlp_out = self.mlp(mixed)
            if mlp_out.dtype != hidden.dtype:
                mlp_out = mlp_out.astype(hidden.dtype)
            if next_norm is None:
                return hc_write(hidden, mlp_out, gates), None
            return b1.hc_write_norm(hidden, mlp_out, gates, next_norm)

        mixed, streams, gates = self.attn_hyper_connection(hidden, exact=False)
        if self.is_linear:
            branch = self.linear_attn.forward_varlen(
                mixed,
                cache,
                slot_ids=slot_ids,
                step_lens=step_lens,
                cu_seqlens=cu_seqlens,
                slot_idx=slot_idx,
                cu_arr=cu_arr,
                tok_row_arr=tok_row_arr,
                tok_off_arr=tok_off_arr,
                max_seq_len=max_seq_len,
                exact=exact,
            )
        else:
            assert flat_col_arr is not None
            branch = self.self_attn.forward_varlen(
                mixed,
                cache,
                slot_ids=slot_ids,
                step_lens=step_lens,
                cu_seqlens=cu_seqlens,
                flat_slot_arr=flat_slot_arr,
                flat_col_arr=flat_col_arr,
                already_mapped=sparse_already_mapped,
            )
        hidden = hc_write(streams, branch, gates)
        mixed, streams, gates = self.mlp_hyper_connection(hidden, exact=False)
        return hc_write(streams, self.mlp(mixed, exact=False), gates), None


def _mixer(config, *, use_combine=True):
    return Qwen4GatedResidual(
        config.hidden_size,
        config.hc_count,
        config.hc_lowrank,
        config.rms_norm_eps,
        use_combine=use_combine,
    )


def _mix_hc_b1(hc, normed, *, use_fast: bool | None = None):
    """Run fused Q8 `b1.hc_mix` when supported, else fall back to `Qwen4GatedResidual`."""
    if b1.supports_hc(hc) if use_fast is None else use_fast:
        mixed, gates = b1.hc_mix(hc, normed)
        return (mixed, gates) if hc.use_combine else mixed
    return hc.mix_from_normed(normed)


def _qsa_cache(
    config,
    batch_size,
    capacity,
    dtype,
    kv_mode="bf16",
    *,
    indexer_mode="bf16",
    indexer_jensen_beta=None,
    layer_idx: int = 0,
    indexer_seed: int | None = None,
    transient_bf16_prefill: bool = False,
    mrope: bool = False,
    shared_positions: SharedPositionsBuffer | None = None,
):
    return BatchQSAKVCache(
        batch_size,
        capacity,
        config.num_key_value_heads,
        config.head_dim,
        config.indexer_head_dim,
        compress_ratio=config.indexer_compress_ratio,
        dtype=dtype,
        kv_mode=kv_mode,
        indexer_mode=indexer_mode,
        indexer_jensen_beta=indexer_jensen_beta,
        layer_idx=layer_idx,
        indexer_seed=indexer_seed,
        transient_bf16_prefill=transient_bf16_prefill,
        mrope=mrope,
        shared_positions=shared_positions,
    )


def _linear_compute_dtype(mod):
    if mod is None:
        return None
    inner = getattr(mod, "linear", None)
    if inner is not None and inner is not mod:
        mod = inner
    mode = getattr(mod, "mode", None)
    if mode is None:
        spec = getattr(mod, "spec", None)
        if isinstance(spec, dict):
            mode = spec.get("mode")
    scales = (
        mod.get("scales") if isinstance(mod, nn.Module) else getattr(mod, "scales", None)
    )
    if isinstance(mod, nn.QuantizedLinear) or (
        getattr(mod, "spec", None) is not None and isinstance(scales, mx.array)
    ):
        if mode in ("mxfp4", "nvfp4", "mxfp8") or (
            isinstance(scales, mx.array) and scales.dtype == mx.uint8
        ):
            dt = mx.bfloat16
        elif isinstance(scales, mx.array):
            dt = scales.dtype
            q_biases = (
                mod.get("biases")
                if isinstance(mod, nn.Module)
                else getattr(mod, "biases", None)
            )
            if isinstance(q_biases, mx.array):
                dt = mx.result_type(dt, q_biases.dtype)
        else:
            dt = None
    else:
        out_dt = getattr(mod, "out_dtype", None)
        if isinstance(out_dt, mx.Dtype):
            dt = out_dt
        elif (hasattr(mod, "packed") and hasattr(mod, "meta")) or (
            hasattr(mod, "fused") and hasattr(mod, "bucket_spec_key")
        ):
            dt = mx.bfloat16
        elif isinstance(scales, mx.array):
            if mode in ("mxfp4", "nvfp4", "mxfp8") or scales.dtype == mx.uint8:
                dt = mx.bfloat16
            else:
                dt = scales.dtype
                q_biases = (
                    mod.get("biases")
                    if isinstance(mod, nn.Module)
                    else getattr(mod, "biases", None)
                )
                if isinstance(q_biases, mx.array):
                    dt = mx.result_type(dt, q_biases.dtype)
        else:
            w = (
                mod.get("weight")
                if isinstance(mod, nn.Module)
                else getattr(mod, "weight", None)
            )
            dt = w.dtype if isinstance(w, mx.array) else None
    if dt is None:
        return None
    bias = mod.get("bias") if isinstance(mod, nn.Module) else getattr(mod, "bias", None)
    if isinstance(bias, mx.array):
        return mx.result_type(dt, bias.dtype)
    return dt


def _same_identity_key(a: tuple | None, b: tuple) -> bool:
    """Compare cached object-identity tuples with `is` (avoids `nn.Module` `dict.__eq__` on arrays)."""
    if a is None or len(a) != len(b):
        return False
    return all(x is y for x, y in zip(a, b))


def _packed_is_bf16(packed) -> bool:
    if not packed:
        return False
    for group in packed:
        buckets = getattr(group, "buckets", None)
        if buckets is None:
            inner = getattr(group, "group", None)
            buckets = getattr(inner, "buckets", None) if inner is not None else None
        if not buckets or not all(
            _linear_compute_dtype(bucket) == mx.bfloat16 for bucket in buckets
        ):
            return False
    return True


def _hc_is_bf16(hc) -> bool:
    if _linear_compute_dtype(hc.input_mix_weight_up) != mx.bfloat16:
        return False
    if hc._packed is not None:
        return _packed_is_bf16(hc._packed)
    if _linear_compute_dtype(hc.input_mix_weight_down) != mx.bfloat16:
        return False
    if hc.use_combine and _linear_compute_dtype(hc.block_inject_weight) != mx.bfloat16:
        return False
    return True


def _switch_mlp_is_bf16(switch_mlp) -> bool:
    if isinstance(switch_mlp, _SwitchGLU):
        if switch_mlp.is_mixed_bit:
            projs = [
                getattr(switch_mlp, name, None)
                for name in (
                    "gate_up_proj_q4",
                    "gate_up_proj_q3",
                    "down_proj_q4",
                    "down_proj_q3",
                )
            ]
            non_none = [p for p in projs if p is not None]
            return bool(non_none) and all(
                _linear_compute_dtype(p) == mx.bfloat16 for p in non_none
            )
        return (
            _linear_compute_dtype(switch_mlp.gate_up_proj) == mx.bfloat16
            and _linear_compute_dtype(switch_mlp.down_proj) == mx.bfloat16
        )
    out_dt = getattr(switch_mlp, "out_dtype", None)
    if isinstance(out_dt, mx.Dtype):
        return out_dt == mx.bfloat16
    return True


class Qwen4MTPModule(nn.Module):
    """Predict from a new token embedding and the target's unmixed streams."""

    def __init__(self, config: Qwen4Config, *, fp32_router: bool = False):
        super().__init__()
        h = config.hidden_size
        self.config = config
        self.pre_fc_norm_embedding = Qwen4RMSNorm(h, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4RMSNorm(
            config.hc_count * h, eps=config.rms_norm_eps
        )
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.fc_hidden = nn.Linear(h, h, bias=False)
        if config.mtp.get("rope_theta") is not None:
            config = replace(
                config,
                rope_parameters={
                    **config.rope_parameters,
                    "rope_theta": config.mtp["rope_theta"],
                },
            )
        self.layers = [
            Qwen4DecoderLayer(
                config,
                0,
                layer_type="qwen_sparse_attention",
                enable_ple=False,
                fp32_router=fp32_router,
            )
        ]
        self.hyper_connection_mixer = _mixer(config, use_combine=False)
        self._fast_b1_weights: bool | None = None
        self._fast_b1_hc: tuple[bool, bool, bool] | None = None
        self._fast_b1_key: tuple | None = None

    def make_cache(
        self,
        capacity,
        batch_size=1,
        dtype=mx.bfloat16,
        *,
        kv_mode: str = "bf16",
        indexer_mode: str = "bf16",
        indexer_jensen_beta: float | None = None,
        indexer_seed: int | None = None,
        indexer_transient_bf16_prefill: bool = False,
        mrope: bool = True,
    ):
        # Default `mrope=True` keeps the single-layer MTP cache aligned with `mtp.estimate_mtp_cache_bytes`
        # (`b * cap * 3 * 4`) and 3D `_positions` callers until `mtp.py` accounts for 1D text positions.
        is_bf16_idx = indexer_mode == "bf16"
        return _qsa_cache(
            self.config,
            batch_size,
            capacity,
            dtype,
            kv_mode,
            indexer_mode=indexer_mode,
            indexer_jensen_beta=None if is_bf16_idx else indexer_jensen_beta,
            layer_idx=int(self.config.num_hidden_layers),
            indexer_seed=None if is_bf16_idx else indexer_seed,
            transient_bf16_prefill=False if is_bf16_idx else bool(indexer_transient_bf16_prefill),
            mrope=mrope,
        )

    def pack(self, *, release_sources=False):
        for layer in self.layers:
            layer.pack(release_sources=release_sources)
        self.hyper_connection_mixer.pack(release_sources=release_sources)
        self._fast_b1_weights = None
        self._fast_b1_hc = None
        self._fast_b1_key = None
        return self

    def _fast_b1_cache_key(self) -> tuple:
        has_single_layer = len(self.layers) == 1
        layer = self.layers[0] if has_single_layer else None
        mixer = self.hyper_connection_mixer
        fc_e = self.fc_embedding
        fc_h = self.fc_hidden
        if layer is None:
            return (
                has_single_layer,
                None,
                fc_e,
                getattr(fc_e, "weight", None),
                getattr(fc_e, "scales", None),
                fc_h,
                getattr(fc_h, "weight", None),
                getattr(fc_h, "scales", None),
                mixer,
            )
        attn_hc = layer.attn_hyper_connection
        mlp_hc = layer.mlp_hyper_connection
        return (
            has_single_layer,
            layer,
            fc_e,
            getattr(fc_e, "weight", None),
            getattr(fc_e, "scales", None),
            fc_h,
            getattr(fc_h, "weight", None),
            getattr(fc_h, "scales", None),
            mixer,
            getattr(mixer, "_packed", None),
            getattr(mixer, "input_mix_weight_up", None),
            getattr(mixer, "input_mix_weight_down", None),
            layer.self_attn,
            getattr(layer.self_attn, "_packed", None),
            getattr(layer.self_attn, "o_proj", None),
            layer.mlp,
            bool(layer.mlp.fp32_router),
            getattr(layer.mlp.shared_expert, "_packed", None),
            getattr(layer.mlp.shared_expert, "down_proj", None),
            layer.mlp.switch_mlp,
            layer.mlp.shared_expert_gate,
            attn_hc,
            getattr(attn_hc, "_packed", None),
            getattr(attn_hc, "input_mix_weight_up", None),
            getattr(attn_hc, "input_mix_weight_down", None),
            getattr(attn_hc, "block_inject_weight", None),
            mlp_hc,
            getattr(mlp_hc, "_packed", None),
            getattr(mlp_hc, "input_mix_weight_up", None),
            getattr(mlp_hc, "input_mix_weight_down", None),
            getattr(mlp_hc, "block_inject_weight", None),
        )

    def can_use_fast_b1(
        self,
        token_embed: mx.array,
        hidden_4stream: mx.array,
        cache: BatchQSAKVCache | None,
    ) -> bool:
        """Return True iff this MTP step qualifies for fused B=1 decode (`decode_b1` + `_mix_hc_b1`)."""
        if (
            cache is None
            or not isinstance(cache, BatchQSAKVCache)
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
        ):
            return False
        cur_key = self._fast_b1_cache_key()
        if not _same_identity_key(self._fast_b1_key, cur_key):
            c = self.config
            layer = self.layers[0] if len(self.layers) == 1 else None
            supported = (
                layer is not None
                and (c.hidden_size, c.hc_count, c.hc_lowrank, c.num_experts_per_tok)
                == (2048, 4, 256, 8)
                and (c.num_attention_heads, c.num_key_value_heads, c.head_dim)
                == (16, 2, 256)
                and c.output_gate_type == "sigmoid"
                and layer.ple is None
                and not layer.is_linear
                and _linear_compute_dtype(self.fc_embedding) == mx.bfloat16
                and _linear_compute_dtype(self.fc_hidden) == mx.bfloat16
                and _packed_is_bf16(layer.self_attn._packed)
                and _linear_compute_dtype(layer.self_attn.o_proj) == mx.bfloat16
                and _packed_is_bf16(layer.mlp.shared_expert._packed)
                and _linear_compute_dtype(layer.mlp.shared_expert.down_proj) == mx.bfloat16
                and _switch_mlp_is_bf16(layer.mlp.switch_mlp)
                and (
                    layer.mlp.fp32_router
                    or _linear_compute_dtype(layer.mlp.shared_expert_gate) == mx.bfloat16
                )
                and _hc_is_bf16(layer.attn_hyper_connection)
                and _hc_is_bf16(layer.mlp_hyper_connection)
                and _hc_is_bf16(self.hyper_connection_mixer)
            )
            self._fast_b1_weights = bool(supported)
            self._fast_b1_hc = (
                (
                    bool(b1.supports_hc(layer.attn_hyper_connection)),
                    bool(b1.supports_hc(layer.mlp_hyper_connection)),
                    bool(b1.supports_hc(self.hyper_connection_mixer)),
                )
                if self._fast_b1_weights and layer is not None
                else None
            )
            self._fast_b1_key = cur_key
        if not self._fast_b1_weights or len(self.layers) != 1:
            return False
        c = self.config
        if (
            token_embed.ndim != 3
            or token_embed.shape != (1, 1, c.hidden_size)
            or token_embed.dtype != mx.bfloat16
        ):
            return False
        if hidden_4stream.dtype != mx.bfloat16 or hidden_4stream.shape not in (
            (1, 1, c.hc_count * c.hidden_size),
            (1, 1, c.hc_count, c.hidden_size),
        ):
            return False
        if not (
            cache.b_slots == 1
            and cache.shared_prefix_len == 0
            and cache.kv_mode in ("bf16", "q8", "q4_quarot")
            and cache.dtype == mx.bfloat16
            and not cache.left_padding[0]
        ):
            return False
        return bool(
            self.layers[0].self_attn._can_fast_b1(
                token_embed, None, cache, None, None, None, None
            )
        )

    def fuse_inputs(self, token_embed, hidden_4stream):
        c = self.config
        if token_embed.ndim != 3 or int(token_embed.shape[-1]) != c.hidden_size:
            raise ValueError(
                f"token_embed must have shape [B, T, {c.hidden_size}], got {token_embed.shape}"
            )
        b, t = int(token_embed.shape[0]), int(token_embed.shape[1])
        expected_flat = (b, t, c.hc_count * c.hidden_size)
        expected_split = (b, t, c.hc_count, c.hidden_size)
        if hidden_4stream.shape == expected_flat:
            streams = hidden_4stream
        elif hidden_4stream.shape == expected_split:
            streams = hidden_4stream.reshape(expected_flat)
        else:
            raise ValueError(
                f"hidden_4stream must have shape {expected_flat} or {expected_split}, got {hidden_4stream.shape}"
            )
        normed = self.pre_fc_norm_hidden(streams).reshape(expected_split)
        emb = self.fc_embedding(self.pre_fc_norm_embedding(token_embed))
        return (emb[..., None, :] + self.fc_hidden(normed)).reshape(expected_flat)

    def __call__(self, token_embed, hidden_4stream, cache=None, *, position_ids=None):
        fused = self.fuse_inputs(token_embed, hidden_4stream)
        if (
            position_ids is None
            and self.can_use_fast_b1(token_embed, hidden_4stream, cache)
            and fused.dtype == mx.bfloat16
        ):
            fast_hc = getattr(self, "_fast_b1_hc", None)
            fast_attn_hc, fast_mlp_hc, fast_mixer = (
                fast_hc if fast_hc is not None else (None, None, None)
            )
            h, next_normed = self.layers[0].decode_b1(
                fused,
                None,
                cache,
                next_norm=self.hyper_connection_mixer.hc_norm,
                fast_attn_hc=fast_attn_hc,
                fast_mlp_hc=fast_mlp_hc,
            )
            mixed = _mix_hc_b1(
                self.hyper_connection_mixer, next_normed, use_fast=fast_mixer
            )
            return mixed, h
        h = self.layers[0](
            fused,
            cache,
            position_ids=position_ids,
        )
        return self.hyper_connection_mixer(h), h


class _MtpTargetTransaction:
    """Atomic per-round transaction across target GDN, QSA, and PLE states."""

    def __init__(
        self,
        cache: "Qwen4Cache",
        seq_len: int,
        gdn_sink: dict[int, list[tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]]],
        qsa_saved_offsets: dict[int, tuple[BatchQSAKVCache, int]],
        ple_spec_states: dict[int, _PLESpeculativeState],
        *,
        slot_id: int = 0,
    ) -> None:
        self.cache = cache
        self.seq_len = int(seq_len)
        self.gdn_sink = gdn_sink
        self.qsa_saved_offsets = qsa_saved_offsets
        self.ple_spec_states = ple_spec_states
        self.slot_id = int(slot_id)
        self._committed = False
        self._rolled_back = False
        self._gdn_ring_snapshots: dict[int, tuple[bool, object]] = {}
        self._snapshot_gdn_rings()

    def _snapshot_gdn_rings(self) -> None:
        for layer_idx in self.gdn_sink:
            if layer_idx in self._gdn_ring_snapshots:
                continue
            layer_cache = self.cache.layers[layer_idx]
            if isinstance(layer_cache, DeltaSlotCache):
                ring = layer_cache.replay_ring
                if ring is None:
                    self._gdn_ring_snapshots[layer_idx] = (False, None)
                else:
                    self._gdn_ring_snapshots[layer_idx] = (True, ring.snapshot())

    def _commit_qsa(self, keep_count: int) -> None:
        for layer_idx, (qsa_cache, saved_offset) in self.qsa_saved_offsets.items():
            cur_offset = int(qsa_cache.offsets[self.slot_id])
            drop = cur_offset - (saved_offset + keep_count)
            if drop < 0:
                raise RuntimeError(
                    f"QSA layer {layer_idx} offset {cur_offset} < target {saved_offset + keep_count}"
                )
            if drop > 0:
                applied = qsa_cache.trim(drop, slot_ids=(self.slot_id,))
                applied_int = applied[0] if isinstance(applied, tuple) else int(applied)
                if applied_int != drop:
                    raise RuntimeError(
                        f"QSA layer {layer_idx} trim applied {applied_int}, expected {drop}"
                    )

    def _commit_gdn(self, keep_count: int, *, accepted_indices=None) -> None:
        self._snapshot_gdn_rings()
        for layer_idx, states in self.gdn_sink.items():
            layer_cache = self.cache.layers[layer_idx]
            if isinstance(states, _GdnVerifyRecord):
                if states.exact_order:
                    if keep_count == self.seq_len:
                        continue
                    k_hist = states.kernel_size - 1
                    layer_cache.conv_state = mx.contiguous(
                        states.conv_window[:, keep_count : keep_count + k_hist, :]
                    )
                    _, rec_c = gdn_delta_update(
                        states.q[:, :keep_count],
                        states.k[:, :keep_count],
                        states.v[:, :keep_count],
                        states.g[:, :keep_count],
                        states.beta[:, :keep_count],
                        states.orig_rec,
                        state_mode=states.eff_mode,
                        exact_order=True,
                        layer_idx=layer_idx,
                    )
                    layer_cache.rec_state = rec_c
                else:
                    layer_cache._eff_state_mode = states.eff_mode
                    k_hist = states.kernel_size - 1
                    if accepted_indices is None:
                        layer_cache.conv_state = mx.contiguous(
                            states.conv_window[:, keep_count : keep_count + k_hist, :]
                        )
                        k_acc = states.k[:, :keep_count]
                        v_acc = states.v[:, :keep_count]
                        g_acc = states.g[:, :keep_count]
                        beta_acc = states.beta[:, :keep_count]
                        vt_acc = None if states.v_tilde is None else states.v_tilde[:, :keep_count]
                        lg_acc = None if states.log_g is None else states.log_g[:, :keep_count]
                    else:
                        idx_mx = mx.array([int(i) for i in accepted_indices], dtype=mx.int32)
                        qkv_acc = mx.take(states.conv_window[:, k_hist:, :], idx_mx, axis=1)
                        hist_qkv = mx.concatenate([states.conv_window[:, :k_hist, :], qkv_acc], axis=1)
                        layer_cache.conv_state = mx.contiguous(hist_qkv[:, -k_hist:, :])
                        k_acc = mx.take(states.k, idx_mx, axis=1)
                        v_acc = mx.take(states.v, idx_mx, axis=1)
                        g_acc = mx.take(states.g, idx_mx, axis=1)
                        beta_acc = mx.take(states.beta, idx_mx, axis=1)
                        vt_acc = None if states.v_tilde is None else mx.take(states.v_tilde, idx_mx, axis=1)
                        lg_acc = None if states.log_g is None else mx.take(states.log_g, idx_mx, axis=1)
                    if states.deferred_replay and vt_acc is not None:
                        if layer_cache.replay_ring is None:
                            layer_cache.replay_ring = ReplaySsmRingBuffer(
                                window_size=layer_cache.replay_window
                            )
                        new_rec, flushed = layer_cache.replay_ring.append_and_maybe_flush(
                            layer_cache._raw_rec_base(),
                            k_acc,
                            vt_acc,
                            g=g_acc if lg_acc is None else None,
                            log_g=lg_acc,
                            state_mode=states.eff_mode,
                            exact_order=False,
                        )
                        if flushed:
                            layer_cache._set_raw_rec_base(new_rec)
                    elif vt_acc is not None:
                        if layer_cache.replay_ring is not None and layer_cache.replay_ring.has_pending:
                            layer_cache.replay_ring.append(
                                k_acc,
                                vt_acc,
                                g=g_acc if lg_acc is None else None,
                                log_g=lg_acc,
                            )
                            layer_cache._set_raw_rec_base(
                                layer_cache.replay_ring.flush(
                                    layer_cache._raw_rec_base(),
                                    state_mode=states.eff_mode,
                                    exact_order=False,
                                )
                            )
                        else:
                            layer_cache._set_raw_rec_base(
                                gdn_replay_ssm_flush(
                                    k_acc,
                                    vt_acc,
                                    g_acc if lg_acc is None else None,
                                    None,
                                    layer_cache._raw_rec_base(),
                                    state_mode=states.eff_mode,
                                    exact_order=False,
                                    is_v_tilde=True,
                                    log_g_ring=lg_acc,
                                )
                            )
                    else:
                        layer_cache.flush_replay_ring(eff_mode=states.eff_mode)
                        layer_cache._set_raw_rec_base(
                            gdn_replay_ssm_flush(
                                k_acc,
                                v_acc,
                                g_acc,
                                beta_acc,
                                layer_cache._raw_rec_base(),
                                state_mode=states.eff_mode,
                                exact_order=False,
                                is_v_tilde=False,
                            )
                        )
            else:
                conv_c, rec_c = states[keep_count]
                layer_cache.conv_state = conv_c
                layer_cache.rec_state = rec_c

    def _commit_ple(self, keep_count: int, committed_token_ids) -> None:
        for ple_spec in self.ple_spec_states.values():
            ple_spec.commit(keep_count, committed_token_ids)

    def commit(self, keep_count: int, committed_token_ids=None, *, accepted_indices=None) -> None:
        if self._committed or self._rolled_back:
            return
        c = int(keep_count)
        if not 0 <= c <= self.seq_len:
            raise ValueError(f"keep_count={c} out of range [0, {self.seq_len}]")
        idx_list: list[int] | None = None
        if accepted_indices is not None:
            idx_list = [int(i) for i in accepted_indices]
            if len(idx_list) != c:
                raise ValueError(
                    f"len(accepted_indices)={len(idx_list)} must equal keep_count={c}"
                )
            for idx_v in idx_list:
                if not 0 <= idx_v < self.seq_len:
                    raise ValueError(
                        f"accepted_indices entry {idx_v} out of range [0, {self.seq_len})"
                    )
            if (self.qsa_saved_offsets or self.ple_spec_states) and idx_list != list(range(c)):
                raise ValueError(
                    f"Non-prefix accepted_indices={idx_list} are unsupported when QSA/PLE layers are active; "
                    f"expected {list(range(c))}"
                )
        if c == 0:
            self.rollback()
            return
        try:
            self._commit_qsa(c)
            self._commit_gdn(c, accepted_indices=idx_list)
            self._commit_ple(c, committed_token_ids)
        except BaseException:
            self.rollback()
            raise
        self._committed = True

    def rollback(self) -> None:
        if self._rolled_back:
            return
        for layer_idx, (qsa_cache, saved_offset) in self.qsa_saved_offsets.items():
            cur_offset = int(qsa_cache.offsets[self.slot_id])
            drop = cur_offset - saved_offset
            if drop > 0:
                applied = qsa_cache.trim(drop, slot_ids=(self.slot_id,))
                applied_int = applied[0] if isinstance(applied, tuple) else int(applied)
                if applied_int != drop:
                    raise RuntimeError(
                        f"QSA layer {layer_idx} rollback trim applied {applied_int}, expected {drop}"
                    )
        for layer_idx, states in self.gdn_sink.items():
            layer_cache = self.cache.layers[layer_idx]
            ring_entry = self._gdn_ring_snapshots.get(layer_idx)
            if isinstance(states, _GdnVerifyRecord):
                layer_cache.conv_state = states.orig_conv
                layer_cache._set_raw_rec_base(states.orig_rec)
                if ring_entry is not None:
                    had_ring, ring_snap = ring_entry
                    if not had_ring:
                        layer_cache.replay_ring = None
                    elif layer_cache.replay_ring is not None:
                        layer_cache.replay_ring.restore(ring_snap)
                if not states.exact_order and layer_cache.replay_ring is not None:
                    layer_cache.replay_ring.record_rollback()
            else:
                conv_0, rec_0 = states[0]
                layer_cache.conv_state = conv_0
                layer_cache._set_raw_rec_base(rec_0)
                if ring_entry is not None:
                    had_ring, ring_snap = ring_entry
                    if not had_ring:
                        layer_cache.replay_ring = None
                    elif layer_cache.replay_ring is not None:
                        layer_cache.replay_ring.restore(ring_snap)
        for ple_spec in self.ple_spec_states.values():
            ple_spec.rollback()
        self._committed = False
        self._rolled_back = True


@dataclass
class Qwen4Cache:
    layers: list
    ple_states: dict[int, PLEState]
    gdn_protected_layers: tuple[int, ...] | None = None

    def release_prefill_pooled_bf16(self) -> int:
        """Free transient BF16 `pooled_keys` across all QSA layers after prefill completes."""
        freed = 0
        for entry in self.layers:
            if isinstance(entry, BatchQSAKVCache):
                freed += entry.release_prefill_pooled_bf16()
        return freed

    def flush_replay_rings(
        self,
        *,
        protected_layers: Sequence[int] | AbstractSet[int] | None = None,
    ) -> None:
        """Flush any deferred ReplaySSM rings across all `DeltaSlotCache` layers."""
        eff_protected = (
            self.gdn_protected_layers
            if protected_layers is None
            else _normalize_gdn_protected_layers(protected_layers)
        )
        for layer_idx, entry in enumerate(self.layers):
            if isinstance(entry, DeltaSlotCache):
                if protected_layers is None and entry._eff_state_mode is not None:
                    eff_mode = entry._eff_state_mode
                else:
                    entry_protected = (
                        getattr(entry, "_gdn_protected_layers", None)
                        if protected_layers is None
                        else None
                    )
                    eff_mode = resolve_qwen4_gdn_layer_state_mode(
                        layer_idx,
                        entry.state_mode,
                        protected_layers=(
                            eff_protected if entry_protected is None else entry_protected
                        ),
                    )
                entry.flush_replay_ring(eff_mode=eff_mode)

    def snapshot_slot(
        self,
        slot_id: int = 0,
        *,
        materialize: bool = True,
        compress_gdn_state: bool | str | None = None,
        min_snr_db: float | None = None,
    ) -> dict[str, Any]:
        """Capture detached single-slot GDN, QSA, and PLE prefix snapshot."""
        override_codec = (
            None if compress_gdn_state is None else resolve_resting_gdn_codec(compress_gdn_state)
        )
        default_b1_codec = (
            resolve_resting_gdn_codec("auto") if override_codec is None else override_codec
        )
        eff_min_snr = _validate_min_snr_db(min_snr_db)
        if isinstance(slot_id, (bool, np.bool_)) or not isinstance(slot_id, (int, np.integer)):
            raise ValueError(f"slot_id must be a non-negative integer, got {slot_id!r}")
        s = int(slot_id)
        if s < 0:
            raise ValueError(f"slot_id must be >= 0, got {slot_id!r}")
        # Validate slot bounds and layer codecs BEFORE flushing any replay ring or evaluating arrays.
        for entry in self.layers:
            if isinstance(entry, RollingDeltaSlotCache):
                _validate_slot_id(s, entry.b_slots)
                if override_codec is None:
                    resolve_resting_gdn_codec(entry.resting_snapshot_codec)
            elif isinstance(entry, DeltaSlotCache):
                existing_b = _delta_b1_existing_batch_size(entry)
                if existing_b is not None:
                    _validate_slot_id(s, existing_b)
            elif isinstance(entry, BatchQSAKVCache):
                _validate_slot_id(s, entry.b_slots)
        for ple_state in self.ple_states.values():
            _validate_slot_id(s, int(ple_state.conv.shape[0]))

        self.flush_replay_rings()
        # Flush rolling rings and batch-eval eligible FP32 GDN states once before NEON encoding.
        pre_eval: list[mx.array] = []
        for entry in self.layers:
            if isinstance(entry, RollingDeltaSlotCache):
                layer_codec = (
                    resolve_resting_gdn_codec(entry.resting_snapshot_codec)
                    if override_codec is None
                    else override_codec
                )
                if layer_codec == RESTING_GDN_CODEC_RHT128:
                    entry.flush_replay_ring()
                    if entry.state_mode == "fp32" and _is_rht128_fp32_eligible(entry.rec_state):
                        pre_eval.append(entry.rec_state)
            elif isinstance(entry, DeltaSlotCache):
                if default_b1_codec == RESTING_GDN_CODEC_RHT128:
                    raw_r = entry.rec_state
                    if normalize_gdn_state_mode(entry.state_mode) == "fp32" and _is_rht128_fp32_eligible(raw_r):
                        pre_eval.append(raw_r)
        if pre_eval:
            mx.eval(*pre_eval)  # guard: allow-eval

        gdn_snaps: dict[int, Any] = {}
        qsa_snaps: dict[int, Any] = {}
        ple_snaps: dict[int, Any] = {}
        to_eval: list[mx.array] = []
        for i, entry in enumerate(self.layers):
            if isinstance(entry, RollingDeltaSlotCache):
                gs = entry.snapshot_slot(
                    s,
                    materialize=False,
                    compress_gdn_state=override_codec,
                    min_snr_db=eff_min_snr,
                    layer_idx=i,
                )
                gdn_snaps[i] = gs
                to_eval.extend(gs.arrays())
            elif isinstance(entry, DeltaSlotCache):
                existing_b = _delta_b1_existing_batch_size(entry)
                if existing_b is not None:
                    _validate_slot_id(s, existing_b)
                raw_rec = entry.rec_state
                conv = (
                    _detach_copy(entry.conv_state[s : s + 1])
                    if entry.conv_state is not None
                    else None
                )
                encoded = (
                    _encode_resting_gdn_slot_fp32(
                        raw_rec,
                        slot_id=s,
                        layer_idx=i,
                        min_snr_db=eff_min_snr,
                    )
                    if (
                        default_b1_codec == RESTING_GDN_CODEC_RHT128
                        and normalize_gdn_state_mode(entry.state_mode) == "fp32"
                        and raw_rec is not None
                        and not isinstance(raw_rec, tuple)
                    )
                    else None
                )
                if encoded is not None:
                    snap_kind, snap_rec, codec_meta = encoded
                    gs_b1 = DeltaSlotSnapshot(snap_kind, conv, snap_rec, codec_meta=codec_meta)
                    gdn_snaps[i] = gs_b1
                    to_eval.extend(gs_b1.arrays())
                else:
                    if isinstance(raw_rec, tuple):
                        rec: Any = tuple(_detach_copy(p[s : s + 1]) for p in raw_rec)
                        to_eval.extend(rec)
                    elif raw_rec is not None:
                        rec = _detach_copy(raw_rec[s : s + 1])
                        to_eval.append(rec)
                    else:
                        rec = None
                    if conv is not None:
                        to_eval.append(conv)
                    gdn_snaps[i] = ("delta_b1", entry.state_mode, conv, rec)
            elif isinstance(entry, BatchQSAKVCache):
                qs = entry.snapshot_slot(s, materialize=False)
                qsa_snaps[i] = qs
                to_eval.extend(qs.arrays())
        for i, ple_state in self.ple_states.items():
            ps = ple_state.snapshot(slot_ids=(s,), materialize=False)
            ple_snaps[i] = ps
            to_eval.append(ps.conv)
        if materialize and to_eval:
            mx.eval(*to_eval)  # guard: allow-eval
        return {"gdn": gdn_snaps, "qsa": qsa_snaps, "ple": ple_snaps}

    def restore_slot(
        self,
        slot_id: int,
        snapshot: dict[str, Any],
        *,
        model: "Qwen4LanguageModel | None" = None,
    ) -> None:
        """Atomically validate/decode and restore a `snapshot_slot` payload into `slot_id` (GDN, QSA, and PLE)."""
        if isinstance(slot_id, (bool, np.bool_)) or not isinstance(slot_id, (int, np.integer)):
            raise ValueError(f"slot_id must be a non-negative integer, got {slot_id!r}")
        s = int(slot_id)
        if s < 0:
            raise ValueError(f"slot_id must be >= 0, got {slot_id!r}")
        if not isinstance(snapshot, dict):
            raise TypeError(f"snapshot must be a dict, got {type(snapshot).__name__}")
        gdn_snaps = snapshot.get("gdn", {})
        qsa_snaps = snapshot.get("qsa", {})
        ple_snaps = snapshot.get("ple", {})
        if not isinstance(gdn_snaps, dict) or not isinstance(qsa_snaps, dict) or not isinstance(ple_snaps, dict):
            raise TypeError("snapshot 'gdn', 'qsa', and 'ple' entries must be dicts")

        # Phase 1: Validate every GDN/QSA/PLE layer & decode all compressed/copied GDN payloads before ANY mutation.
        prepared_rolling: dict[int, tuple[mx.array, mx.array | tuple[mx.array, ...]]] = {}
        prepared_b1: dict[int, tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]] = {}
        qsa_targets: list[tuple[BatchQSAKVCache, QSASnapshot, Any]] = []
        ple_targets: list[tuple[PLEState, PLESnapshot]] = []

        for i, entry in enumerate(self.layers):
            if isinstance(entry, RollingDeltaSlotCache) and i in gdn_snaps:
                _validate_slot_id(s, entry.b_slots)
                prepared_rolling[i] = entry._prepare_restore(gdn_snaps[i])
            elif isinstance(entry, DeltaSlotCache) and i in gdn_snaps:
                existing_b = _delta_b1_existing_batch_size(entry)
                if existing_b is not None and existing_b != 1:
                    raise ValueError(
                        f"DeltaSlotCache restore_slot requires a B=1 cache, got existing batch size {existing_b}"
                    )
                _validate_slot_id(s, 1)
                prepared_b1[i] = _prepare_delta_b1_restore(entry, gdn_snaps[i], repeat_b=1)
            elif isinstance(entry, BatchQSAKVCache) and i in qsa_snaps:
                if model is not None:
                    if i >= len(model.layers):
                        raise ValueError(
                            f"QSA cache layer {i} out of range for model with {len(model.layers)} layers"
                        )
                    idx_mod = None if model.layers[i].is_linear else model.layers[i].self_attn.indexer
                else:
                    idx_mod = None
                qs = qsa_snaps[i]
                _validate_qsa_restore_slot(entry, s, qs, indexer=idx_mod)
                qsa_targets.append((entry, qs, idx_mod))
        for i, ple_state in self.ple_states.items():
            if i in ple_snaps:
                ps = ple_snaps[i]
                _validate_ple_restore(ple_state, ps, slot_ids=(s,))
                ple_targets.append((ple_state, ps))

        # Phase 2: Commit validated updates across all banks (QSA + GDN + PLE) inside ONE
        # atomic `try / except BaseException` boundary (`fs-om9t` Part A, `fs-v4ip` Part A).
        # Hoist placement-sparse page mapping across all QSA targets in a single wave fence
        # BEFORE mutating any layer, and roll back QSA + earlier GDN/PLE layers + newly-mapped
        # sparse pages on any BaseException (zero cross-layer split-brain, zero leaked pages).
        if qsa_targets or prepared_rolling or prepared_b1 or ple_targets:
            sparse_targets = [
                (entry, qs, idx_mod)
                for entry, qs, idx_mod in qsa_targets
                if entry._sparse is not None
            ]
            pos_sparse: list[tuple[BatchQSAKVCache, int, int]] = [
                (entry, int(entry.left_padding[s]), int(qs.positions.shape[1]))
                for entry, qs, _ in sparse_targets
                if int(qs.positions.shape[1]) > 0
            ]
            can_hoist = bool(pos_sparse) and (
                len({(pad_i, n_i) for _, pad_i, n_i in pos_sparse}) == 1
                and len({id(e._sparse_pool) for e, _, _ in pos_sparse}) == 1
                and pos_sparse[0][0]._sparse_pool is not None
            )

            # Record lightweight pre-call scalar state BEFORE any sparse snapshot or hot-ring flush
            # so OOM during q4_quarot snapshot/flush or mid-layer restore rolls back atomically.
            orig_qsa_scalars: list[
                tuple[BatchQSAKVCache, int, int, int, int, Any, int, bool | None]
            ] = []
            touched_pos_bufs: set[int] = set()
            for entry, _qs, _idx_mod in qsa_targets:
                touched_pos_bufs.add(id(entry._pos_buf))
                orig_qsa_scalars.append(
                    (
                        entry,
                        int(entry.left_padding[s]),
                        int(entry.offsets[s]),
                        int(entry._hot_sealed_end[s]),
                        int(entry._hot_valid_start[s]),
                        entry._indexer,
                        int(entry.rope_offset_delta),
                        bool(entry._sparse._slot_touched[s])
                        if entry._sparse is not None
                        else None,
                    )
                )

            pre_qsa_state: list[
                tuple[BatchQSAKVCache, QSASnapshot | None, Any, int, int, int, int, int, bool | None]
            ] = []
            pre_rolling_state: dict[int, tuple[RollingDeltaSlotCache, mx.array, Any]] = {}
            pre_b1_state: dict[int, tuple[DeltaSlotCache, mx.array | None, Any]] = {}
            pre_ple_state: list[tuple[PLEState, PLESnapshot]] = []
            pre_unmapped: list[Any] = []
            pre_deferred: list[Any] = []
            pre_shared: list[Any] = []
            pre_shared_released = False
            hoisted_ids: set[int] = set()
            mutated_indices: list[int] = []
            mutated_rolling: list[int] = []
            mutated_b1: list[int] = []
            mutated_ple: list[int] = []
            try:
                # Snapshot ALL sparse targets (both n > 0 target spans AND existing live/mapped
                # spans including n == 0 empty restores and unsealed q4_quarot hot-ring tails)
                # BEFORE any snapshot_slot() hot-ring flush or reset_slots().
                if sparse_targets:
                    for entry, qs, _ in sparse_targets:
                        if entry._sparse is None:
                            continue
                        prev_pad = int(entry.left_padding[s])
                        prev_off = int(entry.offsets[s])
                        n_i = int(qs.positions.shape[1])
                        min_tok = prev_pad
                        max_tok = max(prev_off, prev_pad + n_i)
                        if n_i == 0:
                            for plane in entry._sparse.planes:
                                with plane.pool._lock:
                                    if plane._closed or plane.pool.closed:
                                        continue
                                    k_row = plane._slot_k_pages[s]
                                    v_row = plane._slot_v_pages[s]
                                    tpp = plane.toks_per_page
                                    ppg = plane._pages_per_group
                                    for lp in range(plane.pages_per_slot):
                                        if k_row[lp] is not None or (
                                            not plane.single_buffer and v_row[lp] is not None
                                        ):
                                            tok_lo = (lp // ppg) * tpp
                                            tok_hi = min(entry.cap, tok_lo + tpp)
                                            if tok_lo < min_tok:
                                                min_tok = tok_lo
                                            if tok_hi > max_tok:
                                                max_tok = tok_hi
                        snap_span = max(0, max_tok - min_tok)
                        if snap_span > 0:
                            pu, pd, ps = _snapshot_sparse_targets(
                                entry._sparse.planes,
                                (s,),
                                (min_tok,),
                                snap_span,
                                pin_shared=True,
                            )
                            pre_unmapped.extend(pu)
                            pre_deferred.extend(pd)
                            pre_shared.extend(ps)

                # Capture local-only pre-snapshots INSIDE the guarded try block so rollback
                # never duplicates _shared_prefix or overflows slot_cap, and any OOM during
                # q4_quarot hot-ring flush rolls back newly mapped pages & _hot_sealed_end.
                for (
                    entry,
                    prev_pad,
                    prev_off,
                    prev_hse,
                    prev_hvs,
                    prev_indexer,
                    prev_rope,
                    prev_touched,
                ) in orig_qsa_scalars:
                    prev_snap = (
                        entry.snapshot_slot(s, materialize=True, include_shared_prefix=False)
                        if prev_off > prev_pad
                        else None
                    )
                    pre_qsa_state.append(
                        (
                            entry,
                            prev_snap,
                            prev_indexer,
                            prev_pad,
                            prev_off,
                            prev_hse,
                            prev_hvs,
                            prev_rope,
                            prev_touched,
                        )
                    )

                # Capture pre-existing GDN & PLE slot states BEFORE mutating any layer.
                for i in prepared_rolling:
                    gdn_entry = self.layers[i]
                    assert isinstance(gdn_entry, RollingDeltaSlotCache)
                    prev_gdn = gdn_entry.snapshot_slot(
                        s, materialize=False, compress_gdn_state=False
                    )
                    assert prev_gdn.conv is not None
                    pre_rolling_state[i] = (gdn_entry, prev_gdn.conv, prev_gdn.rec)
                for i in prepared_b1:
                    b1_entry = self.layers[i]
                    assert isinstance(b1_entry, DeltaSlotCache)
                    b1_entry.flush_replay_ring()
                    pre_b1_state[i] = (
                        b1_entry,
                        b1_entry.conv_state,
                        b1_entry._raw_rec_base(),
                    )
                for ple_state, _ps in ple_targets:
                    pre_ple_state.append(
                        (ple_state, ple_state.snapshot(slot_ids=(s,), materialize=False))
                    )

                if can_hoist:
                    _, pad0, n0 = pos_sparse[0]
                    all_self_sparse = [
                        ly
                        for ly in self.layers
                        if isinstance(ly, BatchQSAKVCache) and ly._sparse is not None
                    ]
                    pos_ids = {id(entry) for entry, _, _ in pos_sparse}
                    if len(pos_sparse) == len(all_self_sparse) and pos_ids == {
                        id(ly) for ly in all_self_sparse
                    }:
                        hoist_target: Any = self
                    else:
                        hoist_target = [entry for entry, _, _ in pos_sparse]
                    ensure_qwen4_sparse_pages(hoist_target, (s,), (pad0,), n0)
                    hoisted_ids = pos_ids

                for idx_q, (entry, qs, idx_mod) in enumerate(qsa_targets):
                    mutated_indices.append(idx_q)
                    if id(entry) in hoisted_ids:
                        entry.restore_slot(
                            s,
                            qs,
                            indexer=idx_mod,
                            already_mapped=True,
                            _atomic_rollback=False,
                            _defer_trailing_unmap=True,
                        )
                    else:
                        entry.restore_slot(
                            s,
                            qs,
                            indexer=idx_mod,
                            _atomic_rollback=False,
                            _defer_trailing_unmap=True,
                        )
                for i, (conv, rec) in prepared_rolling.items():
                    gdn_entry = self.layers[i]
                    assert isinstance(gdn_entry, RollingDeltaSlotCache)
                    mutated_rolling.append(i)
                    gdn_entry._apply_prepared_restore((s,), conv, rec)
                for i, (conv, rec) in prepared_b1.items():
                    b1_entry = self.layers[i]
                    assert isinstance(b1_entry, DeltaSlotCache)
                    mutated_b1.append(i)
                    b1_entry.conv_state = conv
                    b1_entry.rec_state = rec
                for idx_p, (ple_state, ps) in enumerate(ple_targets):
                    mutated_ple.append(idx_p)
                    ple_state.restore(ps, slot_ids=(s,))
            except BaseException:
                for idx_p in reversed(mutated_ple):
                    ple_state, prev_ple = pre_ple_state[idx_p]
                    try:
                        ple_state.conv[mx.array([s], dtype=mx.int32)] = prev_ple.conv
                        ple_state.prev_tokens[s : s + 1] = prev_ple.prev_tokens
                    except Exception:
                        pass
                for i in reversed(mutated_b1):
                    b1_entry, prev_conv_b1, prev_rec_b1 = pre_b1_state[i]
                    try:
                        b1_entry.conv_state = prev_conv_b1
                        b1_entry._set_raw_rec_base(prev_rec_b1)
                        if b1_entry.replay_ring is not None:
                            b1_entry.replay_ring.reset()
                    except Exception:
                        pass
                for i in reversed(mutated_rolling):
                    gdn_entry, prev_conv_r, prev_rec_r = pre_rolling_state[i]
                    try:
                        if gdn_entry.replay_ring is not None and gdn_entry.replay_ring.has_pending:
                            gdn_entry.replay_ring.reset_slots((s,))
                        gdn_entry.conv_state[s] = prev_conv_r[0]
                        if gdn_entry.state_mode in GDN_BLK32_STATE_MODES:
                            pools = gdn_entry._blk32_pools()
                            assert isinstance(prev_rec_r, tuple)
                            for pool_r, part_r in zip(pools, prev_rec_r):
                                pool_r[s] = part_r[0]
                        else:
                            assert gdn_entry.rec_state is not None and isinstance(prev_rec_r, mx.array)
                            gdn_entry.rec_state[s] = prev_rec_r[0]
                    except Exception:
                        pass
                if pre_unmapped or pre_deferred or pre_shared:
                    try:
                        _rollback_sparse_targets(
                            pre_unmapped, pre_deferred, pre_shared=pre_shared
                        )
                    except Exception:
                        pass
                if pre_shared and not pre_shared_released:
                    pre_shared_released = True
                    _release_sparse_shared_pins(pre_shared)
                cached_groups = getattr(self, "_qwen4_sparse_plane_groups", None)
                if cached_groups is not None:
                    for grp in cached_groups[1]:
                        try:
                            grp._invalidate_cache()
                        except Exception:
                            pass
                for entry, _, _ in sparse_targets:
                    try:
                        if entry._sparse is not None:
                            entry._sparse.apply_alias_fence_if_needed()
                        entry._sync_sparse_banks()
                    except Exception:
                        pass
                for (
                    entry,
                    _ppad,
                    _poff,
                    prev_hse,
                    _phvs,
                    _pidx,
                    _prope,
                    prev_touched,
                ) in orig_qsa_scalars:
                    try:
                        entry._hot_sealed_end[s] = prev_hse
                    except Exception:
                        pass
                    if entry._sparse is not None and prev_touched is not None:
                        try:
                            entry._sparse._slot_touched[s] = prev_touched
                        except Exception:
                            pass
                for idx_q in reversed(mutated_indices):
                    (
                        entry,
                        prev_snap,
                        prev_indexer,
                        prev_pad,
                        prev_off,
                        prev_hse,
                        prev_hvs,
                        prev_rope,
                        prev_touched,
                    ) = pre_qsa_state[idx_q]
                    try:
                        if prev_snap is None:
                            entry.reset_slots(
                                (s,),
                                left_padding=(prev_pad,),
                                _skip_sparse=(entry._sparse is not None),
                            )
                            entry._indexer = prev_indexer
                            entry.rope_offset_delta = prev_rope
                            if entry._sparse is not None and prev_touched is not None:
                                entry._sparse._slot_touched[s] = prev_touched
                        else:
                            q_end = (
                                prev_hse
                                if (
                                    entry._sparse is not None
                                    and entry.has_bf16_window
                                    and entry.kv_mode != "bf16"
                                    and prev_hvs <= prev_hse < prev_off
                                )
                                else None
                            )
                            BatchQSAKVCache.restore_slot(
                                entry,
                                s,
                                prev_snap,
                                indexer=prev_indexer,
                                already_mapped=True,
                                _preserve_shared_sparse=True,
                                _quant_end=q_end,
                                _atomic_rollback=False,
                                _defer_trailing_unmap=True,
                            )
                            entry._indexer = prev_indexer
                            entry.rope_offset_delta = prev_rope
                            if entry._sparse is not None and prev_touched is not None:
                                entry._sparse._slot_touched[s] = prev_touched
                    except Exception:
                        pass
                for ly in self.layers:
                    if isinstance(ly, BatchQSAKVCache) and id(ly._pos_buf) in touched_pos_bufs:
                        try:
                            ly._pos_restore_gen[s] = ly._pos_buf.slot_restore_gen[s]
                        except Exception:
                            pass
                raise
            finally:
                if pre_shared and not pre_shared_released:
                    pre_shared_released = True
                    _release_sparse_shared_pins(pre_shared)

            # Release stale trailing sparse pages after full QSA+GDN+PLE commit succeeds
            # when restoring a shorter snapshot (`prev_off > keep_tok`), grouped by keep_tokens
            # so multi-layer shorter restores emit a single fence and warm pre-mapped restores
            # incur 0 extra locks.
            if sparse_targets:
                prev_off_by_entry = {
                    id(entry): prev_off
                    for entry, _ppad, prev_off, _phse, _phvs, _pidx, _prope, _pt in orig_qsa_scalars
                }
                trailing_by_keep: dict[int, tuple[list[Any], list[BatchQSAKVCache]]] = {}
                for entry, qs, _ in sparse_targets:
                    n_i = int(qs.positions.shape[1])
                    if n_i > 0 and entry._sparse is not None:
                        keep_tok = int(entry.left_padding[s]) + n_i
                        if prev_off_by_entry.get(id(entry), 0) <= keep_tok:
                            continue
                        grp_t = trailing_by_keep.get(keep_tok)
                        if grp_t is None:
                            trailing_by_keep[keep_tok] = (list(entry._sparse.planes), [entry])
                        else:
                            grp_t[0].extend(entry._sparse.planes)
                            grp_t[1].append(entry)
                for keep_tok, (planes_t, entries_t) in trailing_by_keep.items():
                    freed = _unmap_sparse_trailing_pages(planes_t, keep_tok, slot_ids=(s,))
                    if freed > 0:
                        for entry in entries_t:
                            entry._sync_sparse_banks()

    def attach_shared_prefix(
        self,
        snapshot: dict[str, Any],
        *,
        restore_gdn_ple: bool = True,
    ) -> int:
        """Atomically validate/decode and attach `1x` zero-copy QSA shared prefix across all slots (plus optional GDN/PLE)."""
        if not isinstance(snapshot, dict):
            raise TypeError(f"snapshot must be a dict, got {type(snapshot).__name__}")
        gdn_snaps = snapshot.get("gdn", {})
        qsa_snaps = snapshot.get("qsa", {})
        ple_snaps = snapshot.get("ple", {})
        if not isinstance(gdn_snaps, dict) or not isinstance(qsa_snaps, dict) or not isinstance(ple_snaps, dict):
            raise TypeError("snapshot 'gdn', 'qsa', and 'ple' entries must be dicts")
        b_slots = 1
        pfx_len = 0
        for entry in self.layers:
            if isinstance(entry, BatchQSAKVCache):
                b_slots = entry.b_slots
                break

        # Phase 1: Validate every QSA/GDN/PLE payload and decode compressed GDN once BEFORE ANY mutation.
        qsa_targets: list[tuple[BatchQSAKVCache, QSASnapshot]] = []
        prepared_rolling: dict[int, tuple[mx.array, mx.array | tuple[mx.array, ...]]] = {}
        prepared_b1: dict[int, tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]] = {}
        ple_targets: list[tuple[PLEState, PLESnapshot]] = []

        for i, entry in enumerate(self.layers):
            if isinstance(entry, BatchQSAKVCache) and i in qsa_snaps:
                qs = qsa_snaps[i]
                _validate_qsa_attach_shared_prefix(entry, qs)
                qsa_targets.append((entry, qs))
        if restore_gdn_ple:
            for i, entry in enumerate(self.layers):
                if isinstance(entry, RollingDeltaSlotCache) and i in gdn_snaps:
                    prepared_rolling[i] = entry._prepare_restore(gdn_snaps[i])
                elif isinstance(entry, DeltaSlotCache) and i in gdn_snaps:
                    prepared_b1[i] = _prepare_delta_b1_restore(entry, gdn_snaps[i], repeat_b=b_slots)
            for i, ple_state in self.ple_states.items():
                if i in ple_snaps:
                    ps = ple_snaps[i]
                    n_ple_slots = int(ple_state.conv.shape[0])
                    if n_ple_slots > 0:
                        _validate_ple_restore(ple_state, ps, slot_ids=(0,))
                    ple_targets.append((ple_state, ps))

        # Phase 2: Commit validated QSA, GDN, and PLE updates across all slots.
        for entry, qs in qsa_targets:
            pfx_len = entry.attach_shared_prefix(qs)
        if restore_gdn_ple:
            for i, (conv, rec) in prepared_rolling.items():
                entry = self.layers[i]
                assert isinstance(entry, RollingDeltaSlotCache)
                entry._apply_prepared_restore(tuple(range(entry.b_slots)), conv, rec)
            for i, (conv, rec) in prepared_b1.items():
                entry = self.layers[i]
                assert isinstance(entry, DeltaSlotCache)
                entry.conv_state = conv
                entry.rec_state = rec
            for ple_state, ps in ple_targets:
                for s in range(int(ple_state.conv.shape[0])):
                    ple_state.restore(ps, slot_ids=(s,))
        return pfx_len


def snapshot_cache_prefix(
    cache: Qwen4Cache,
    slot_id: int = 0,
    *,
    materialize: bool = True,
    compress_gdn_state: bool | str | None = None,
    min_snr_db: float | None = None,
) -> dict[str, Any]:
    """Capture a resting prefix snapshot from `cache` with optional RHT-128 GDN compression."""
    return cache.snapshot_slot(
        slot_id,
        materialize=materialize,
        compress_gdn_state=compress_gdn_state,
        min_snr_db=min_snr_db,
    )


def restore_cache_prefix(
    cache: Qwen4Cache,
    slot_id: int,
    snapshot: dict[str, Any],
    *,
    model: "Qwen4LanguageModel | None" = None,
) -> None:
    """Restore a resting prefix snapshot (compressed or legacy raw FP32) into `cache`."""
    cache.restore_slot(slot_id, snapshot, model=model)


_ST_KIND_TO_MX_DTYPE: dict[str, mx.Dtype] = {
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
}


def _is_device_ple(table) -> bool:
    return bool(
        table is not None
        and getattr(table, "is_device_readable", False)
        and callable(getattr(table, "lookup_device", None))
    )


class ColdLMHeadWrapper(nn.Module):
    """Non-resident `nn.Module` wrapper over `BitWovenQ8ColdLMHead` or `ColdLMHead`.

    Subclasses `nn.Module` directly (NOT `HeadRows`), keeps `weight = scales = biases = bias = None`,
    and always exposes a non-None `dict` `spec` so wired Metal kernels in `_head.py` and
    `UmaCandidateHeadView` stay cleanly disabled while `parameters()` remains empty.
    """

    def __init__(
        self,
        cold_head: Any,
        *,
        sample_indices: np.ndarray | Sequence[int] | None = None,
        out_dtype: mx.Dtype | None = None,
        tile_rows: int | None = None,
    ) -> None:
        super().__init__()
        cold_size = int(cold_head.size)
        if cold_size < 0:
            raise ValueError(f"cold_head.size must be non-negative, got {cold_size}")
        self._cold = cold_head
        if sample_indices is not None:
            if isinstance(sample_indices, mx.array):
                mx.eval(sample_indices)  # guard: allow-eval
                arr = np.asarray(sample_indices)
            else:
                arr = np.asarray(sample_indices)
            if arr.ndim == 0 or arr.size == 0 or arr.dtype.kind not in "iu":
                raise ValueError(
                    "sample_indices must be a non-empty integer sequence of row indices"
                )
            flat = np.ascontiguousarray(arr.reshape(-1), dtype=np.int64)
            if bool(np.any((flat < 0) | (flat >= cold_size))) or int(
                np.unique(flat).size
            ) != int(flat.size):
                raise ValueError(
                    f"sample_indices must be unique indices in [0, {cold_size})"
                )
            self._sample_indices: np.ndarray | None = flat.astype(np.int32, copy=False)
        else:
            self._sample_indices = None

        self.weight = None
        self.scales = None
        self.biases = None
        self.bias = None
        raw_spec = getattr(cold_head, "spec", None)
        self._spec: dict[str, Any] = (
            dict(raw_spec) if isinstance(raw_spec, Mapping) else {"mode": "cold_disk"}
        )

        if out_dtype is not None:
            self._out_dtype = out_dtype
        else:
            kind = getattr(getattr(cold_head, "_t_scales", None), "kind", None)
            if kind is None:
                tensors = getattr(cold_head, "_tensors", None)
                if isinstance(tensors, Mapping):
                    ref_t = tensors.get("scales") or tensors.get("weight")
                    kind = getattr(ref_t, "kind", None)
            self._out_dtype = _ST_KIND_TO_MX_DTYPE.get(str(kind), mx.bfloat16)

        if tile_rows is not None:
            if isinstance(tile_rows, bool) or int(tile_rows) < 1:
                raise ValueError(f"tile_rows must be a positive int, got {tile_rows!r}")
            self._tile_rows = int(tile_rows)
        else:
            self._tile_rows = max(
                1, int(getattr(cold_head, "tile_rows", 4096) or 4096)
            )

    @property
    def spec(self) -> dict[str, Any]:
        return self._spec

    @property
    def size(self) -> int:
        if self._sample_indices is not None:
            return int(self._sample_indices.size)
        return int(self._cold.size)

    @property
    def dtype(self) -> mx.Dtype:
        return self._out_dtype

    @property
    def wired_bytes(self) -> int:
        return int(getattr(self._cold, "wired_bytes", 0) or 0)

    @property
    def cold_head(self) -> Any:
        return self._cold

    def pad_for_qmv(self, multiple: int = 8) -> "ColdLMHeadWrapper":
        if multiple < 1:
            raise ValueError("row alignment must be positive")
        return self

    def select(self, indices) -> Any:
        if isinstance(indices, slice):
            if self._sample_indices is None:
                return self._cold.rows(indices)
            return self._cold.rows(self._sample_indices[indices])
        if isinstance(indices, mx.array):
            mx.eval(indices)  # guard: allow-eval
            idx_np = np.asarray(indices, dtype=np.int64)
        else:
            idx_np = np.asarray(indices, dtype=np.int64)
        if self._sample_indices is None:
            return self._cold.rows(idx_np)
        if idx_np.ndim != 1:
            raise IndexError("LM head row outside the active vocabulary")
        n_act = int(self._sample_indices.size)
        if idx_np.size > 0 and bool(np.any((idx_np < 0) | (idx_np >= n_act))):
            raise IndexError("LM head row outside the active vocabulary")
        return self._cold.rows(self._sample_indices[idx_np])

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim < 1:
            raise ValueError("ColdLMHeadWrapper expects at least 1D input [..., H]")
        lead = tuple(int(d) for d in x.shape[:-1])
        n_rows = int(math.prod(lead)) if lead else 1
        v_size = self.size
        if n_rows == 0 or v_size == 0:
            return mx.zeros((*lead, v_size), dtype=self._out_dtype)
        if self._sample_indices is not None:
            if v_size <= self._tile_rows:
                return self._cold.rows(self._sample_indices)(x)
            x_2d = x.reshape(1, -1) if x.ndim == 1 else x.reshape(n_rows, int(x.shape[-1]))
            tiles: list[mx.array] = []
            for start in range(0, v_size, self._tile_rows):
                end = min(v_size, start + self._tile_rows)
                y_t = self._cold.rows(self._sample_indices[start:end])(x_2d)
                mx.eval(y_t)  # guard: allow-eval
                tiles.append(y_t)
            out = mx.concatenate(tiles, axis=-1)
            return out.reshape(v_size) if x.ndim == 1 else out.reshape(*lead, v_size)
        if x.ndim == 1:
            return self._cold.compute_full_logits_1d(x)
        x_2d = x.reshape(n_rows, int(x.shape[-1]))
        tiles = []
        # Stream each vocab tile once across all R rows (1 SSD pass instead of R).
        for start in range(0, v_size, self._tile_rows):
            end = min(v_size, start + self._tile_rows)
            y_t = self._cold.rows(slice(start, end))(x_2d)
            mx.eval(y_t)  # guard: allow-eval
            tiles.append(y_t)
        return mx.concatenate(tiles, axis=-1).reshape(*lead, v_size)

    def exact_row(self, x: mx.array) -> mx.array:
        if self.size == 0:
            return mx.zeros((0,), dtype=self._out_dtype)
        if self._sample_indices is None:
            return self._cold.compute_full_logits_1d(x)
        v_size = int(self._sample_indices.size)
        if v_size <= self._tile_rows:
            return self._cold.rows(self._sample_indices).exact_row(x)
        x_1d = x.reshape(-1)
        tiles: list[mx.array] = []
        for start in range(0, v_size, self._tile_rows):
            end = min(v_size, start + self._tile_rows)
            y_t = self._cold.rows(self._sample_indices[start:end]).exact_row(x_1d)
            mx.eval(y_t)  # guard: allow-eval
            tiles.append(y_t)
        return mx.concatenate(tiles, axis=-1)

    def argmax_batch(self, x: mx.array) -> mx.array:
        """Compute exact argmax indices for `[..., H]` with `NaN -> -1` and lowest-id ties."""
        if x.ndim < 1:
            raise ValueError("argmax_batch expects at least 1D input [..., H]")
        v_size = self.size
        if v_size < 1:
            raise ValueError("output projection requires positive row counts")
        lead = tuple(int(d) for d in x.shape[:-1])
        n_rows = int(math.prod(lead)) if lead else 1
        if n_rows == 0:
            return mx.zeros(lead, dtype=mx.int32)
        x_2d = x.reshape(n_rows, int(x.shape[-1]))
        def _tiled_argmax(x_sub: mx.array) -> mx.array:
            has_nan = mx.any(mx.isnan(x_sub), axis=-1)
            any_valid_sub = mx.any(~has_nan)
            mx.eval(has_nan, any_valid_sub)  # guard: allow-eval
            if not bool(any_valid_sub.item()):
                return mx.full((int(x_sub.shape[0]),), -1, dtype=mx.int32)
            best_val: mx.array | None = None
            best_id: mx.array | None = None
            for start in range(0, v_size, self._tile_rows):
                end = min(v_size, start + self._tile_rows)
                if self._sample_indices is None:
                    y_t = self._cold.rows(slice(start, end))(x_sub)
                else:
                    y_t = self._cold.rows(self._sample_indices[start:end])(x_sub)
                y_f = y_t.astype(mx.float32)  # guard: allow-fp32
                tile_nan = mx.any(mx.isnan(y_f), axis=-1)
                y_safe = mx.where(
                    mx.isnan(y_f),
                    mx.array(-math.inf, dtype=mx.float32),  # guard: allow-fp32
                    y_f,
                )
                t_idx = mx.argmax(y_safe, axis=-1).astype(mx.int32) + int(start)
                t_val = mx.max(y_safe, axis=-1)
                has_nan = has_nan | tile_nan
                if best_val is None or best_id is None:
                    best_val = t_val
                    best_id = t_idx
                else:
                    better = t_val > best_val
                    best_val = mx.where(better, t_val, best_val)
                    best_id = mx.where(better, t_idx, best_id)
                mx.eval(best_val, best_id, has_nan)  # guard: allow-eval
            assert best_id is not None
            return mx.where(has_nan, mx.array(-1, dtype=mx.int32), best_id)

        if self._sample_indices is None and hasattr(self._cold, "topk_exact"):
            nan_in = mx.any(mx.isnan(x_2d), axis=-1)
            nonfin_in = ~mx.all(mx.isfinite(x_2d), axis=-1)
            inf_only = nonfin_in & ~nan_in
            any_valid = mx.any(~nan_in)
            any_nan = mx.any(nan_in)
            any_inf = mx.any(inf_only)
            mx.eval(nan_in, nonfin_in, inf_only, any_valid, any_nan, any_inf)  # guard: allow-eval
            if not bool(any_valid.item()):
                return mx.full(lead, -1, dtype=mx.int32)
            # Note: read-only `cold_head._select_topk_from_scores` sorts NaN weight logits
            # last (`nan_flag=True`) when finite rows exist; all-NaN outputs map to -1.
            if bool(any_inf.item()):
                # Route `+/-inf` rows through `_tiled_argmax` so they do not poison `x_norm`
                # or the Cauchy-Schwarz union gate in `topk_exact`.
                out_np = np.full((n_rows,), -1, dtype=np.int32)
                fin_idx = np.flatnonzero(~np.asarray(nonfin_in, dtype=np.bool_))
                inf_idx = np.flatnonzero(np.asarray(inf_only, dtype=np.bool_))
                if fin_idx.size > 0:
                    f_ids, f_vals = self._cold.topk_exact(
                        x_2d[mx.array(fin_idx.astype(np.int32))], top_k=1
                    )
                    f_win = mx.where(
                        mx.isnan(f_vals[:, 0]),
                        mx.array(-1, dtype=mx.int32),
                        f_ids[:, 0].astype(mx.int32),
                    )
                    mx.eval(f_win)  # guard: allow-eval
                    out_np[fin_idx] = np.asarray(f_win, dtype=np.int32)
                i_win = _tiled_argmax(x_2d[mx.array(inf_idx.astype(np.int32))])
                mx.eval(i_win)  # guard: allow-eval
                out_np[inf_idx] = np.asarray(i_win, dtype=np.int32)
                return mx.array(out_np, dtype=mx.int32).reshape(lead)
            # Zero out NaN rows before `topk_exact` so they do not force sibling rows into a full scan.
            x_safe = (
                mx.where(nan_in[:, None], mx.zeros_like(x_2d), x_2d)
                if bool(any_nan.item())
                else x_2d
            )
            top_ids, top_vals = self._cold.topk_exact(x_safe, top_k=1)
            winners = mx.where(
                nan_in | mx.isnan(top_vals[:, 0]),
                mx.array(-1, dtype=mx.int32),
                top_ids[:, 0].astype(mx.int32),
            )
            return winners.reshape(lead)

        return _tiled_argmax(x_2d).reshape(lead)

    def argmax_rows(self, x: mx.array) -> mx.array:
        if x.ndim != 3:
            raise ValueError("argmax_rows requires [B, T, H] hidden states")
        return self.argmax_batch(x)

    def topk_row(self, hidden_row: mx.array, k: int = 16) -> mx.array:
        """Return top-`k` active indices for one hidden vector with deterministic lowest-id tie-break."""
        v_size = self.size
        eff_k = min(int(k), v_size)
        if eff_k < 1:
            raise ValueError("top-k requires at least one candidate")
        row = hidden_row.reshape(-1)
        if self._sample_indices is None and hasattr(self._cold, "topk_exact"):
            nan_in = mx.any(mx.isnan(row))
            nonfin_in = ~mx.all(mx.isfinite(row))
            mx.eval(nan_in, nonfin_in)  # guard: allow-eval
            if bool(nan_in.item()):
                return mx.arange(eff_k, dtype=mx.int32)
            if not bool(nonfin_in.item()):
                top_ids, _top_vals = self._cold.topk_exact(
                    row.reshape(1, -1), top_k=eff_k
                )
                return top_ids[0].astype(mx.int32)
        logits = self(row).astype(mx.float32)  # guard: allow-fp32
        safe = mx.where(
            mx.isnan(logits),
            mx.array(-math.inf, dtype=mx.float32),  # guard: allow-fp32
            logits,
        )
        if v_size <= 4096:
            order = mx.argsort(-safe)
            return order[:eff_k].astype(mx.int32)
        pool = min(v_size, max(eff_k * 4, 64))
        part = mx.argpartition(-safe, kth=pool - 1)[:pool]
        by_idx = part[mx.argsort(part)]
        by_idx_vals = safe[by_idx]
        ordered = by_idx[mx.argsort(-by_idx_vals)]
        return ordered[:eff_k].astype(mx.int32)

    def close(self) -> None:
        cold = getattr(self, "_cold", None)
        close_fn = getattr(cold, "close", None)
        if callable(close_fn):
            close_fn()


class Qwen4LanguageModel(nn.Module):
    def __init__(self, config: Qwen4Config, *, load_mtp=False, fp32_router: bool = False):
        super().__init__()
        eff_fp32_router = bool(fp32_router)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            Qwen4DecoderLayer(config, i, fp32_router=eff_fp32_router)
            for i in range(config.num_hidden_layers)
        ]
        self.hyper_connection_mixer = _mixer(config, use_combine=False)
        self.mtp = Qwen4MTPModule(config, fp32_router=eff_fp32_router) if load_mtp else None
        self.active_vocab_size = min(ACTIVE_VOCAB_SIZE, config.vocab_size)
        self.lm_head = HeadRows(
            self.embed_tokens.weight[: self.active_vocab_size]
            if config.tie_word_embeddings
            else mx.zeros((self.active_vocab_size, config.hidden_size))
        )
        self.sample_indices = None
        self._vocab_profile = "full"
        self._cold_lm_head = None
        self.ple_embeddings = {}
        self._preseeded_ple_caches = {}
        self._ple_cache_bytes = None
        self._fast_b1_weights = None
        self._fast_b1_hc = None
        self._model_dir = None
        self._fp32_router = eff_fp32_router
        self._expert_offload_pool = None
        self._cold_expert_offload_ratio = 0.0
        self._cold_expert_cache_slots = None
        self._cold_expert_eviction_policy = "decaying_lfu"
        self._e8_dir = None
        self._e8_backend = None
        self._e8_load_stats = None
        self._gdn_chunkwise_wy: str | bool = "auto"
        self._deterministic_dispatch: bool = False

    def set_deterministic_dispatch(self, enabled: bool = True) -> None:
        """Pin single-backend MoE expert dispatch and FP32 routing across all layers and optional MTP."""
        flag = bool(enabled)
        self._deterministic_dispatch = flag
        if flag:
            if not hasattr(self, "_orig_fp32_router"):
                self._orig_fp32_router = bool(getattr(self, "_fp32_router", False))
            self._fp32_router = True
        elif hasattr(self, "_orig_fp32_router"):
            self._fp32_router = bool(self._orig_fp32_router)

        def _apply_mlp(mlp: Any) -> None:
            if mlp is None:
                return
            setattr(mlp, "_deterministic_dispatch", flag)
            if hasattr(mlp, "fp32_router"):
                if flag:
                    if not hasattr(mlp, "_orig_fp32_router"):
                        mlp._orig_fp32_router = bool(mlp.fp32_router)
                    mlp.fp32_router = True
                elif hasattr(mlp, "_orig_fp32_router"):
                    mlp.fp32_router = bool(mlp._orig_fp32_router)
            sw = getattr(mlp, "switch_mlp", None)
            if sw is not None:
                setattr(sw, "_deterministic_dispatch", flag)

        for layer in getattr(self, "layers", ()):
            _apply_mlp(getattr(layer, "mlp", None))
        mtp = getattr(self, "mtp", None)
        if mtp is not None:
            for attr in ("layer", "layers"):
                obj = getattr(mtp, attr, None)
                items = obj if isinstance(obj, (list, tuple)) else ([obj] if obj is not None else [])
                for item in items:
                    _apply_mlp(getattr(item, "mlp", None))

    def set_gdn_chunkwise_wy(self, mode: str | bool = "auto") -> None:
        """Configure Chunkwise WY GDN prefill mode across all linear-attention layers."""
        # Validate eagerly against resolve_gdn_chunkwise_wy
        resolve_gdn_chunkwise_wy(mode, t_len=0, exact_order=False, has_mask=False, dk=128, dv=128)
        self._gdn_chunkwise_wy = mode
        for layer in self.layers:
            if getattr(layer, "is_linear", False) and hasattr(layer, "linear_attn"):
                layer.linear_attn.gdn_chunkwise_wy = mode

    def _activation_dtype(self):
        if isinstance(self.embed_tokens, nn.QuantizedEmbedding):
            return self.embed_tokens.scales.dtype
        out_dt = getattr(self.embed_tokens, "out_dtype", None)
        if isinstance(out_dt, mx.Dtype):
            return out_dt
        return self.embed_tokens.weight.dtype

    def make_cache(
        self,
        capacity,
        batch_size=1,
        *,
        gdn_state_mode="fp32",
        gdn_protected_layers: Sequence[int] | AbstractSet[int] | None = None,
        kv_mode="bf16",
        indexer_mode="bf16",
        indexer_jensen_beta=None,
        indexer_seed: int | None = None,
        indexer_transient_bf16_prefill: bool = False,
        mrope: bool = False,
    ):
        if not isinstance(mrope, (bool, np.bool_)):
            raise TypeError(f"mrope must be a bool; got {mrope!r}")
        c = self.config
        dtype = self._activation_dtype()
        eff_protected = (
            None
            if gdn_protected_layers is None
            else _normalize_gdn_protected_layers(gdn_protected_layers)
        )
        eff_indexer = (
            "bf16"
            if (indexer_mode == "composed_jensen_32b" and (batch_size != 1 or mrope))
            else indexer_mode
        )
        shared_positions: SharedPositionsBuffer | None = None
        layer_caches = []
        for i, layer in enumerate(self.layers):
            if layer.is_linear:
                eff_mode = (
                    layer.linear_attn.state_mode(gdn_state_mode)
                    if eff_protected is None
                    else layer.linear_attn.state_mode(
                        gdn_state_mode, protected_layers=eff_protected
                    )
                )
                entry = DeltaSlotCache(
                    eff_mode,
                    layer_idx=i,
                    eff_state_mode=eff_mode,
                )
                if eff_protected is not None:
                    entry._gdn_protected_layers = eff_protected
                layer_caches.append(entry)
            else:
                if shared_positions is None:
                    shared_positions = SharedPositionsBuffer(
                        batch_size, capacity, mrope=bool(mrope)
                    )
                layer_caches.append(
                    _qsa_cache(
                        c,
                        batch_size,
                        capacity,
                        dtype,
                        kv_mode,
                        indexer_mode=eff_indexer,
                        indexer_jensen_beta=indexer_jensen_beta if eff_indexer != "bf16" else None,
                        layer_idx=i,
                        indexer_seed=indexer_seed if eff_indexer != "bf16" else None,
                        transient_bf16_prefill=indexer_transient_bf16_prefill,
                        mrope=bool(mrope),
                        shared_positions=shared_positions,
                    )
                )
        return Qwen4Cache(
            layer_caches,
            {
                i: PLEState(
                    batch_size,
                    c.hc_count * c.hidden_size,
                    state_len=layer.ple.short_conv_state_len,
                    context_len=c.ngram_size - 1,
                    eos_token_id=c.eos_id,
                    dtype=dtype,
                )
                for i, layer in enumerate(self.layers)
                if layer.ple is not None
            },
            gdn_protected_layers=eff_protected,
        )

    def make_rolling_cache(
        self,
        capacity,
        b_slots,
        *,
        gdn_state_mode="int8_ef4",
        gdn_protected_layers: Sequence[int] | AbstractSet[int] | None = None,
        kv_mode="bf16",
        indexer_mode="bf16",
        indexer_jensen_beta=None,
        indexer_seed: int | None = None,
        indexer_transient_bf16_prefill: bool = False,
        resting_snapshot_codec: bool | str = "auto",
        mrope: bool = False,
    ) -> Qwen4Cache:
        """Allocate fixed `[b_slots, ...]` GDN, QSA, and PLE banks for continuous rolling decode."""
        if not isinstance(mrope, (bool, np.bool_)):
            raise TypeError(f"mrope must be a bool; got {mrope!r}")
        c = self.config
        dtype = self._activation_dtype()
        resolve_resting_gdn_codec(resting_snapshot_codec)
        eff_protected = (
            None
            if gdn_protected_layers is None
            else _normalize_gdn_protected_layers(gdn_protected_layers)
        )
        eff_indexer = (
            "bf16"
            if (indexer_mode == "composed_jensen_32b" and (b_slots != 1 or mrope))
            else indexer_mode
        )
        shared_positions: SharedPositionsBuffer | None = None
        layer_caches = []
        for i, layer in enumerate(self.layers):
            if layer.is_linear:
                eff_mode = (
                    layer.linear_attn.state_mode(gdn_state_mode)
                    if eff_protected is None
                    else layer.linear_attn.state_mode(
                        gdn_state_mode, protected_layers=eff_protected
                    )
                )
                entry = RollingDeltaSlotCache(
                    b_slots,
                    layer.linear_attn.kernel_size - 1,
                    layer.linear_attn.channels,
                    layer.linear_attn.hv,
                    layer.linear_attn.dv,
                    layer.linear_attn.dk,
                    state_mode=eff_mode,
                    conv_dtype=dtype,
                    layer_idx=i,
                    resting_snapshot_codec=resting_snapshot_codec,
                )
                if eff_protected is not None:
                    entry._gdn_protected_layers = eff_protected
                layer_caches.append(entry)
            else:
                if shared_positions is None:
                    shared_positions = SharedPositionsBuffer(
                        b_slots, capacity, mrope=bool(mrope)
                    )
                layer_caches.append(
                    _qsa_cache(
                        c,
                        b_slots,
                        capacity,
                        dtype,
                        kv_mode,
                        indexer_mode=eff_indexer,
                        indexer_jensen_beta=indexer_jensen_beta if eff_indexer != "bf16" else None,
                        layer_idx=i,
                        indexer_seed=indexer_seed if eff_indexer != "bf16" else None,
                        transient_bf16_prefill=indexer_transient_bf16_prefill,
                        mrope=bool(mrope),
                        shared_positions=shared_positions,
                    )
                )
        return Qwen4Cache(
            layer_caches,
            {
                i: PLEState(
                    b_slots,
                    c.hc_count * c.hidden_size,
                    state_len=layer.ple.short_conv_state_len,
                    context_len=c.ngram_size - 1,
                    eos_token_id=c.eos_id,
                    dtype=dtype,
                )
                for i, layer in enumerate(self.layers)
                if layer.ple is not None
            },
            gdn_protected_layers=eff_protected,
        )

    def pack(self, *, release_sources=False):
        for layer in self.layers:
            layer.pack(release_sources=release_sources)
        self.hyper_connection_mixer.pack(release_sources=release_sources)
        self._fast_b1_weights = None
        self._fast_b1_hc = None
        return self

    def can_use_fast_b1_decode(self, cache):
        if (
            cache is None
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
        ):
            return False
        if self._fast_b1_weights is None:
            c = self.config
            supported = (
                (c.hidden_size, c.hc_count, c.hc_lowrank, c.num_experts_per_tok)
                == (2048, 4, 256, 8)
                and (
                    c.linear_num_key_heads,
                    c.linear_num_value_heads,
                    c.linear_key_head_dim,
                    c.linear_value_head_dim,
                )
                == (16, 32, 128, 128)
                and (c.num_attention_heads, c.num_key_value_heads, c.head_dim)
                == (16, 2, 256)
                and c.output_gate_type == "sigmoid"
                and self._activation_dtype() == mx.bfloat16
                and self.layers
                and self.layers[0].ple is None
                and all(
                    (
                        (
                            layer.linear_attn if layer.is_linear else layer.self_attn
                        )._packed
                        is not None
                    )
                    and layer.mlp.shared_expert._packed is not None
                    for layer in self.layers
                )
            )
            self._fast_b1_weights = bool(supported)
            self._fast_b1_hc = (
                (
                    tuple(
                        (
                            bool(b1.supports_hc(layer.attn_hyper_connection)),
                            bool(b1.supports_hc(layer.mlp_hyper_connection)),
                        )
                        for layer in self.layers
                    ),
                    bool(b1.supports_hc(self.hyper_connection_mixer)),
                )
                if self._fast_b1_weights
                else None
            )
        return self._fast_b1_weights and all(
            isinstance(entry, DeltaSlotCache)
            and entry.state_mode in ("fp32", "int8_ef4")
            if layer.is_linear
            else entry.b_slots == 1
            and entry.kv_mode in ("bf16", "q8", "q4_quarot")
            and entry.dtype == mx.bfloat16
            for layer, entry in zip(self.layers, cache.layers)
        )

    def _decode_b1_layer(
        self,
        i,
        h,
        normed,
        cache,
        ple_embeds=None,
        *,
        sparse_already_mapped: bool = False,
    ):
        next_hc = (
            self.hyper_connection_mixer
            if i + 1 == len(self.layers)
            else self.layers[i + 1].attn_hyper_connection
            if self.layers[i + 1].ple is None
            else None
        )
        fast_hc = getattr(self, "_fast_b1_hc", None) if self._fast_b1_weights else None
        fast_attn_hc, fast_mlp_hc = (
            fast_hc[0][i] if fast_hc is not None else (None, None)
        )
        extra_kw = {"sparse_already_mapped": True} if sparse_already_mapped else {}
        return self.layers[i].decode_b1(
            h,
            normed,
            cache.layers[i],
            ple_state=cache.ple_states.get(i),
            ple_embeds=ple_embeds,
            next_norm=next_hc.hc_norm if next_hc is not None else None,
            fast_attn_hc=fast_attn_hc,
            fast_mlp_hc=fast_mlp_hc,
            **extra_kw,
        )

    def _embed_tokens(self, inputs, *, host_token_ids=None):
        if host_token_ids is not None and isinstance(
            self.embed_tokens, MMapEmbeddingTable
        ):
            return self.embed_tokens(inputs, host_token_ids=host_token_ids)
        return self.embed_tokens(inputs)

    def start_decode_b1(
        self,
        inputs,
        cache,
        *,
        host_token_ids=None,
        sparse_already_mapped: bool = False,
    ):
        if getattr(self, "_deterministic_dispatch", False):
            from ._qsa_indexer_metal import (
                is_qsa_indexer_deterministic,
                qsa_indexer_deterministic_scope,
            )

            if not is_qsa_indexer_deterministic():
                with qsa_indexer_deterministic_scope(True):
                    return self.start_decode_b1(
                        inputs,
                        cache,
                        host_token_ids=host_token_ids,
                        sparse_already_mapped=sparse_already_mapped,
                    )
        trace_forward(self, 1)
        hidden = mx.tile(
            self._embed_tokens(inputs, host_token_ids=host_token_ids),
            (1, 1, self.config.hc_count),
        )
        step = (
            self._decode_b1_layer(0, hidden, None, cache, sparse_already_mapped=True)
            if sparse_already_mapped
            else self._decode_b1_layer(0, hidden, None, cache)
        )
        mx.async_eval(*(part for part in step if part is not None))
        return step

    def finish_decode_b1(
        self,
        first,
        cache,
        host_token_ids,
        *,
        ple_embeds_override=None,
        ple_packed_caches=None,
        return_streams=False,
        sparse_already_mapped: bool = False,
    ):
        if getattr(self, "_deterministic_dispatch", False):
            from ._qsa_indexer_metal import (
                is_qsa_indexer_deterministic,
                qsa_indexer_deterministic_scope,
            )

            if not is_qsa_indexer_deterministic():
                with qsa_indexer_deterministic_scope(True):
                    return self.finish_decode_b1(
                        first,
                        cache,
                        host_token_ids,
                        ple_embeds_override=ple_embeds_override,
                        ple_packed_caches=ple_packed_caches,
                        return_streams=return_streams,
                        sparse_already_mapped=sparse_already_mapped,
                    )
        h, normed = first
        for i, layer in enumerate(self.layers[1:], 1):
            side = None
            if layer.ple is not None:
                side = (
                    ple_embeds_override.get(i)
                    if isinstance(ple_embeds_override, dict)
                    else ple_embeds_override
                )
                if side is None:
                    table = self.ple_embeddings[i]
                    if _is_device_ple(table):
                        ple_state = cache.ple_states[i]
                        prev_host = ple_state.prev_tokens.copy()
                        tok_mx = (
                            host_token_ids
                            if isinstance(host_token_ids, mx.array)
                            else mx.array(_host_ints(host_token_ids), dtype=mx.int32)
                        )
                        side = table.lookup_device(tok_mx, prev_host)
                        ple_state.advance_history(
                            np.asarray(host_token_ids)
                            if isinstance(host_token_ids, mx.array)
                            else host_token_ids
                        )
                    else:
                        p_cache = (
                            ple_packed_caches.get(i)
                            if isinstance(ple_packed_caches, dict)
                            else None
                        )
                        side = cache.ple_states[i].lookup_cpu(
                            table, host_token_ids, packed_cache=p_cache
                        )
            h, normed = (
                self._decode_b1_layer(
                    i, h, normed, cache, side, sparse_already_mapped=True
                )
                if sparse_already_mapped
                else self._decode_b1_layer(i, h, normed, cache, side)
            )
            if i % 4 == 0:
                mx.async_eval(h, normed) if normed is not None else mx.async_eval(h)
        fast_hc = getattr(self, "_fast_b1_hc", None) if self._fast_b1_weights else None
        fast_mixer = fast_hc[1] if fast_hc is not None else None
        if normed is None:
            normed = b1.hc_norm(h, self.hyper_connection_mixer.hc_norm)
        mixed = _mix_hc_b1(self.hyper_connection_mixer, normed, use_fast=fast_mixer)
        return (mixed, h) if return_streams else mixed

    def forward_streams(
        self,
        inputs,
        cache=None,
        *,
        host_token_ids=None,
        ple_embeds_override=None,
        ple_packed_caches=None,
        position_ids=None,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        exact=None,
        sparse_already_mapped: bool = False,
    ) -> mx.array:
        """Run all decoder layers and return unmixed `[M, T, hc_count * hidden_size]` streams."""
        if getattr(self, "_deterministic_dispatch", False):
            from ._qsa_indexer_metal import (
                is_qsa_indexer_deterministic,
                qsa_indexer_deterministic_scope,
            )

            if not is_qsa_indexer_deterministic():
                with qsa_indexer_deterministic_scope(True):
                    return self.forward_streams(
                        inputs,
                        cache=cache,
                        host_token_ids=host_token_ids,
                        ple_embeds_override=ple_embeds_override,
                        ple_packed_caches=ple_packed_caches,
                        position_ids=position_ids,
                        slot_ids=slot_ids,
                        active_mask=active_mask,
                        valid_lengths=valid_lengths,
                        exact=exact,
                        sparse_already_mapped=sparse_already_mapped,
                    )
        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        act_dtype = self._activation_dtype()
        if b == 0 or t == 0:
            return mx.zeros(
                (b, t, self.config.hc_count * self.config.hidden_size), dtype=act_dtype
            )
        eff_lengths = _valid_lengths(valid_lengths, b, t, active_mask)
        active = [i for i, val in enumerate(eff_lengths) if val > 0]
        if len(active) != b:
            out = mx.zeros(
                (b, t, self.config.hc_count * self.config.hidden_size), dtype=act_dtype
            )
            if active:
                rows_mx = mx.array(active, dtype=mx.int32)
                sub_host = None
                if host_token_ids is not None:
                    sub_host = np.asarray(host_token_ids)[active]
                sub_override = None
                if ple_embeds_override is not None:
                    if isinstance(ple_embeds_override, dict):
                        sub_override = {
                            k: v[rows_mx] for k, v in ple_embeds_override.items()
                        }
                    else:
                        sub_override = ple_embeds_override[rows_mx]
                sub_pos = (
                    position_ids[..., rows_mx, :]
                    if position_ids is not None and position_ids.ndim > 1
                    else position_ids
                )
                sub_slots = None
                if slot_ids is not None:
                    slots_all = tuple(slot_ids)
                    sub_slots = tuple(slots_all[i] for i in active)
                elif cache is not None:
                    sub_slots = tuple(active)
                sub_lens = tuple(eff_lengths[i] for i in active)
                if sparse_already_mapped:
                    sub_out = self.forward_streams(
                        inputs[rows_mx],
                        cache,
                        host_token_ids=sub_host,
                        ple_embeds_override=sub_override,
                        ple_packed_caches=ple_packed_caches,
                        position_ids=sub_pos,
                        slot_ids=sub_slots,
                        valid_lengths=sub_lens if any(val != t for val in sub_lens) else None,
                        exact=exact,
                        sparse_already_mapped=True,
                    )
                else:
                    sub_out = self.forward_streams(
                        inputs[rows_mx],
                        cache,
                        host_token_ids=sub_host,
                        ple_embeds_override=sub_override,
                        ple_packed_caches=ple_packed_caches,
                        position_ids=sub_pos,
                        slot_ids=sub_slots,
                        valid_lengths=sub_lens if any(val != t for val in sub_lens) else None,
                        exact=exact,
                    )
                out[rows_mx] = (
                    sub_out if sub_out.dtype == out.dtype else sub_out.astype(out.dtype)
                )
            return out

        trace_forward(self, b, slot_ids)
        is_ragged = any(val != t for val in eff_lengths)
        eff_v_lens = tuple(eff_lengths) if is_ragged else None
        embeddings = self._embed_tokens(inputs, host_token_ids=host_token_ids)
        hidden = mx.tile(embeddings, (1, 1, self.config.hc_count))
        tokens_host = None
        for i, layer in enumerate(self.layers):
            state = cache.ple_states.get(i) if cache is not None else None
            precomputed = None
            if layer.ple is not None:
                precomputed = (
                    ple_embeds_override.get(i)
                    if isinstance(ple_embeds_override, dict)
                    else ple_embeds_override
                )
                if precomputed is None:
                    table = self.ple_embeddings[i]
                    if _is_device_ple(table):
                        if state is not None:
                            slots = _slot_ids(slot_ids, b, state.conv.shape[0])
                            prev_host = state.prev_tokens[list(slots)].copy()
                            precomputed = table.lookup_device(inputs, prev_host)
                            if is_ragged:
                                t_idx = mx.arange(t, dtype=mx.int32)[None, :]
                                v_arr = mx.array(eff_lengths, dtype=mx.int32)[:, None]
                                precomputed = mx.where(
                                    (t_idx < v_arr)[:, :, None],
                                    precomputed,
                                    mx.zeros_like(precomputed),
                                )
                            if tokens_host is None:
                                tokens_host = (
                                    np.asarray(inputs)
                                    if host_token_ids is None
                                    else host_token_ids
                                )
                            state.advance_history(
                                tokens_host, slot_ids=slots, valid_lengths=eff_v_lens
                            )
                        else:
                            precomputed = table.lookup_device(inputs, None)
                            if is_ragged:
                                t_idx = mx.arange(t, dtype=mx.int32)[None, :]
                                v_arr = mx.array(eff_lengths, dtype=mx.int32)[:, None]
                                precomputed = mx.where(
                                    (t_idx < v_arr)[:, :, None],
                                    precomputed,
                                    mx.zeros_like(precomputed),
                                )
                    else:
                        if tokens_host is None:
                            tokens_host = (
                                np.asarray(inputs)
                                if host_token_ids is None
                                else host_token_ids
                            )
                        p_cache = (
                            ple_packed_caches.get(i)
                            if isinstance(ple_packed_caches, dict)
                            else None
                        )
                        if state is not None:
                            precomputed = state.lookup_cpu(
                                table,
                                tokens_host,
                                slot_ids=slot_ids,
                                valid_lengths=eff_v_lens,
                                packed_cache=p_cache,
                            )
                        else:
                            precomputed = table.lookup_cpu(
                                tokens_host, packed_cache=p_cache
                            )[0]
            if sparse_already_mapped:
                hidden = layer(
                    hidden,
                    cache.layers[i] if cache is not None else None,
                    ple_state=state,
                    ple_embeds_override=precomputed,
                    position_ids=position_ids,
                    slot_ids=slot_ids,
                    valid_lengths=eff_v_lens,
                    exact=exact,
                    sparse_already_mapped=True,
                )
            else:
                hidden = layer(
                    hidden,
                    cache.layers[i] if cache is not None else None,
                    ple_state=state,
                    ple_embeds_override=precomputed,
                    position_ids=position_ids,
                    slot_ids=slot_ids,
                    valid_lengths=eff_v_lens,
                    exact=exact,
                )
            next_needs_ple = (
                i + 1 < len(self.layers)
                and self.layers[i + 1].ple is not None
                and not _is_device_ple(self.ple_embeddings.get(i + 1))
                and (
                    ple_embeds_override is None
                    or (
                        isinstance(ple_embeds_override, dict)
                        and ple_embeds_override.get(i + 1) is None
                    )
                )
            )
            if mx.default_device() == mx.gpu and (next_needs_ple or (i + 1) % 8 == 0):
                mx.async_eval(hidden)
        if is_ragged:
            t_idx = mx.arange(t, dtype=mx.int32)[None, :]
            v_arr = mx.array(eff_lengths, dtype=mx.int32)[:, None]
            hidden = mx.where(
                (t_idx < v_arr)[:, :, None], hidden, mx.zeros_like(hidden)
            )
        return hidden

    def forward_streams_varlen(
        self,
        flat_token_ids: mx.array | Sequence[int] | np.ndarray,
        cache: Qwen4Cache,
        *,
        slot_ids: Sequence[int],
        step_lens: Sequence[int],
        host_token_ids: np.ndarray | Sequence[int] | None = None,
        ple_packed_caches: Mapping[int, Any] | None = None,
        exact: bool | None = None,
        sparse_already_mapped: bool = False,
    ) -> mx.array:
        """Run 1 zero-pad packed-varlen rolling decode step across `slot_ids` with per-slot `step_lens >= 1`.

        Packs all queued tokens `[tid] + mid_ff` across active slots into `(1, N_valid, hc_count * H)`
        with zero pad tokens through embeddings, mHC, PLE, slot-indexed GDN, QSA KV scatter/attend,
        and MoE. Returns unmixed streams `(b_act, hc_count * hidden_size)` at each slot's final token.
        """
        if getattr(self, "_deterministic_dispatch", False):
            from . import _qsa_indexer_metal as _qsa_idx_mod

            is_det_fn = getattr(_qsa_idx_mod, "is_qsa_indexer_deterministic", None)
            det_scope_fn = getattr(_qsa_idx_mod, "qsa_indexer_deterministic_scope", None)
            if callable(is_det_fn) and callable(det_scope_fn) and not is_det_fn():
                with det_scope_fn(True):
                    return self.forward_streams_varlen(
                        flat_token_ids,
                        cache,
                        slot_ids=slot_ids,
                        step_lens=step_lens,
                        host_token_ids=host_token_ids,
                        ple_packed_caches=ple_packed_caches,
                        exact=exact,
                        sparse_already_mapped=sparse_already_mapped,
                    )
        if cache is None or not hasattr(cache, "layers"):
            raise ValueError("forward_streams_varlen requires a live rolling Qwen4Cache")
        if len(cache.layers) != len(self.layers):
            raise ValueError(
                f"Cache layer count ({len(cache.layers)}) != model layer count ({len(self.layers)})"
            )
        active_list: list[int] = []
        for raw_s in slot_ids:
            if isinstance(raw_s, (bool, np.bool_)) or not isinstance(raw_s, (int, np.integer)):
                raise ValueError(f"slot_ids entries must be integers, got {raw_s!r}")
            active_list.append(int(raw_s))
        lens_list: list[int] = []
        for raw_l in step_lens:
            if isinstance(raw_l, (bool, np.bool_)) or not isinstance(raw_l, (int, np.integer)):
                raise ValueError(f"step_lens entries must be integers, got {raw_l!r}")
            lens_list.append(int(raw_l))
        b_act = len(active_list)
        if len(lens_list) != b_act:
            raise ValueError(
                f"Mismatched varlen lengths: slot_ids={b_act}, step_lens={len(lens_list)}"
            )
        act_dtype = self._activation_dtype()
        c = self.config
        if b_act == 0:
            n_in = (
                int(flat_token_ids.size)
                if isinstance(flat_token_ids, (mx.array, np.ndarray))
                else len(flat_token_ids)
            )
            if n_in != 0:
                raise ValueError(f"flat_token_ids length {n_in} != sum(step_lens)=0")
            return mx.zeros((0, c.hc_count * c.hidden_size), dtype=act_dtype)

        # Validate ALL cache preconditions BEFORE mutating any layer or PLE state.
        seen_slots: set[int] = set()
        for r, (sid, lr) in enumerate(zip(active_list, lens_list)):
            if lr <= 0:
                raise ValueError(f"step_lens[{r}] must be >= 1, got {lr}")
            if sid < 0:
                raise ValueError(f"slot_ids[{r}]={sid} must be non-negative")
            if sid in seen_slots:
                raise ValueError(f"slot_ids must be unique, duplicate slot {sid}")
            seen_slots.add(sid)

        for layer_idx, (layer, entry) in enumerate(zip(self.layers, cache.layers)):
            if layer.is_linear:
                if not isinstance(entry, RollingDeltaSlotCache):
                    raise TypeError(
                        f"Layer {layer_idx} requires RollingDeltaSlotCache for varlen decode, "
                        f"got {type(entry).__name__}"
                    )
                for r, sid in enumerate(active_list):
                    if sid >= entry.b_slots:
                        raise ValueError(
                            f"slot_ids[{r}]={sid} out of bounds for b_slots={entry.b_slots}"
                        )
            else:
                if not isinstance(entry, BatchQSAKVCache):
                    raise TypeError(
                        f"Layer {layer_idx} requires BatchQSAKVCache for varlen decode, "
                        f"got {type(entry).__name__}"
                    )
                if entry._closed:
                    raise RuntimeError(f"Layer {layer_idx} BatchQSAKVCache is closed")
                for r, (sid, lr) in enumerate(zip(active_list, lens_list)):
                    if sid >= entry.b_slots:
                        raise ValueError(
                            f"slot_ids[{r}]={sid} out of bounds for b_slots={entry.b_slots}"
                        )
                    if entry.offsets[sid] + lr > entry.cap:
                        raise ValueError(
                            f"Layer {layer_idx} slot {sid} varlen range "
                            f"[{entry.offsets[sid]}, {entry.offsets[sid] + lr}) exceeds Cap={entry.cap}"
                        )
        for ple_idx, ple_st in cache.ple_states.items():
            ple_slots = int(ple_st.conv.shape[0])
            for r, sid in enumerate(active_list):
                if sid >= ple_slots:
                    raise ValueError(
                        f"slot_ids[{r}]={sid} out of bounds for PLE layer {ple_idx} b_slots={ple_slots}"
                    )

        cu_seqlens_list: list[int] = [0]
        tok_row_list: list[int] = []
        tok_off_list: list[int] = []
        flat_slots_list: list[int] = []
        last_idx_list: list[int] = []
        max_seq_len = 0
        for r in range(b_act):
            lr = lens_list[r]
            sid = active_list[r]
            if lr > max_seq_len:
                max_seq_len = lr
            for j in range(lr):
                tok_row_list.append(r)
                tok_off_list.append(j)
                flat_slots_list.append(sid)
            cu_next = cu_seqlens_list[-1] + lr
            cu_seqlens_list.append(cu_next)
            last_idx_list.append(cu_next - 1)
        n_tok = cu_seqlens_list[-1]

        toks_1d = (
            flat_token_ids.astype(mx.int32).reshape(-1)
            if isinstance(flat_token_ids, mx.array)
            else mx.array(np.asarray(flat_token_ids, dtype=np.int32).reshape(-1), dtype=mx.int32)
        )
        if int(toks_1d.shape[0]) != n_tok:
            raise ValueError(
                f"flat_token_ids length {int(toks_1d.shape[0])} != sum(step_lens)={n_tok}"
            )
        host_1d: np.ndarray | None = None
        if host_token_ids is not None:
            host_1d = np.asarray(host_token_ids, dtype=np.int64).reshape(-1)
            if int(host_1d.shape[0]) != n_tok:
                raise ValueError(
                    f"host_token_ids length {int(host_1d.shape[0])} != sum(step_lens)={n_tok}"
                )

        slot_idx = mx.array(active_list, dtype=mx.int32)
        cu_arr = mx.array(cu_seqlens_list, dtype=mx.int32)
        tok_row_arr = mx.array(tok_row_list, dtype=mx.int32)
        tok_off_arr = mx.array(tok_off_list, dtype=mx.int32)
        flat_slot_arr = mx.array(flat_slots_list, dtype=mx.int32)
        last_idx_arr = mx.array(last_idx_list, dtype=mx.int32)
        active_tuple = tuple(active_list)

        trace_forward(self, b_act, active_tuple)
        inputs_2d = toks_1d[None, :]
        host_2d = host_1d[None, :] if host_1d is not None else None
        embeddings = self._embed_tokens(inputs_2d, host_token_ids=host_2d)
        hidden = mx.tile(embeddings, (1, 1, c.hc_count))
        can_fused_hc = (
            (c.hidden_size, c.hc_count, c.num_experts_per_tok) == (2048, 4, 8)
            and hidden.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )
        normed: mx.array | None = None
        qsa_col_cache: dict[tuple[int, ...], mx.array] = {}
        tokens_host_1d = host_1d

        for i, layer in enumerate(self.layers):
            state = cache.ple_states.get(i)
            precomputed = None
            if layer.ple is not None:
                table = self.ple_embeddings[i]
                if tokens_host_1d is None:
                    tokens_host_1d = np.asarray(toks_1d, dtype=np.int64).reshape(-1)
                if _is_device_ple(table):
                    if state is not None:
                        row_ids = state.hash_varlen(
                            table,
                            tokens_host_1d,
                            slot_ids=active_tuple,
                            step_lens=lens_list,
                            cu_seqlens=cu_seqlens_list,
                        )
                    else:
                        if table.hasher is None:
                            raise ValueError("N-gram lookup requires a hasher")
                        parts_r = [
                            table.hasher.hash(
                                tokens_host_1d[cu_seqlens_list[r] : cu_seqlens_list[r + 1]][None, :]
                            )[0][0]
                            for r in range(b_act)
                        ]
                        row_ids = (
                            parts_r[0]
                            if len(parts_r) == 1
                            else np.concatenate(parts_r, axis=0)
                        )
                    assert table.hasher is not None
                    precomputed = table.lookup_rows_device(
                        mx.array(row_ids, dtype=mx.int64)
                    ).reshape(1, n_tok, table.hasher.ngram_heads * table.row_width)
                else:
                    p_cache = (
                        ple_packed_caches.get(i)
                        if isinstance(ple_packed_caches, Mapping)
                        else None
                    )
                    if state is not None:
                        precomputed = state.lookup_cpu_varlen(
                            table,
                            tokens_host_1d,
                            slot_ids=active_tuple,
                            step_lens=lens_list,
                            cu_seqlens=cu_seqlens_list,
                            packed_cache=p_cache,
                        )
                    else:
                        if table.hasher is None:
                            raise ValueError("N-gram lookup requires a hasher")
                        parts_r = [
                            table.hasher.hash(
                                tokens_host_1d[cu_seqlens_list[r] : cu_seqlens_list[r + 1]][None, :]
                            )[0][0]
                            for r in range(b_act)
                        ]
                        row_ids = (
                            parts_r[0]
                            if len(parts_r) == 1
                            else np.concatenate(parts_r, axis=0)
                        )
                        bits = table.lookup_rows_cpu(
                            row_ids.reshape(-1), packed_cache=p_cache
                        ).reshape(1, n_tok, table.hasher.ngram_heads * table.row_width)
                        precomputed = mx.array(bits).view(mx.bfloat16)

            flat_col_arr: mx.array | None = None
            if not layer.is_linear:
                qsa_entry = cache.layers[i]
                starts_key = tuple(qsa_entry.offsets[s] for s in active_tuple)
                flat_col_arr = qsa_col_cache.get(starts_key)
                if flat_col_arr is None:
                    cols_list: list[int] = []
                    for r in range(b_act):
                        st_r = starts_key[r]
                        for j in range(lens_list[r]):
                            cols_list.append(st_r + j)
                    flat_col_arr = mx.array(cols_list, dtype=mx.int32)
                    qsa_col_cache[starts_key] = flat_col_arr

            next_norm = None
            if can_fused_hc and i + 1 < len(self.layers) and self.layers[i + 1].ple is None:
                next_norm = self.layers[i + 1].attn_hyper_connection.hc_norm

            hidden, normed = layer.forward_varlen(
                hidden,
                normed,
                cache.layers[i],
                ple_state=state,
                ple_embeds_override=precomputed,
                slot_ids=active_tuple,
                step_lens=lens_list,
                cu_seqlens=cu_seqlens_list,
                slot_idx=slot_idx,
                cu_arr=cu_arr,
                tok_row_arr=tok_row_arr,
                tok_off_arr=tok_off_arr,
                max_seq_len=max_seq_len,
                flat_slot_arr=flat_slot_arr,
                flat_col_arr=flat_col_arr,
                exact=exact,
                next_norm=next_norm,
                use_fused_hc=can_fused_hc,
                sparse_already_mapped=sparse_already_mapped,
            )
            next_needs_ple = (
                i + 1 < len(self.layers)
                and self.layers[i + 1].ple is not None
                and not _is_device_ple(self.ple_embeddings.get(i + 1))
            )
            if mx.default_device() == mx.gpu and (next_needs_ple or (i + 1) % 8 == 0):
                if normed is not None:
                    mx.async_eval(hidden, normed)
                else:
                    mx.async_eval(hidden)

        return mx.take(hidden[0], last_idx_arr, axis=0)

    def forward_hidden(
        self,
        inputs,
        cache=None,
        *,
        ple_embeds_override=None,
        ple_packed_caches=None,
        host_token_ids=None,
        position_ids=None,
        return_streams=False,
        sparse_already_mapped: bool = False,
    ):
        if getattr(self, "_deterministic_dispatch", False):
            from ._qsa_indexer_metal import (
                is_qsa_indexer_deterministic,
                qsa_indexer_deterministic_scope,
            )

            if not is_qsa_indexer_deterministic():
                with qsa_indexer_deterministic_scope(True):
                    return self.forward_hidden(
                        inputs,
                        cache,
                        ple_embeds_override=ple_embeds_override,
                        ple_packed_caches=ple_packed_caches,
                        host_token_ids=host_token_ids,
                        position_ids=position_ids,
                        return_streams=return_streams,
                        sparse_already_mapped=sparse_already_mapped,
                    )
        if (
            inputs.shape == (1, 1)
            and position_ids is None
            and self.can_use_fast_b1_decode(cache)
        ):
            first = (
                self.start_decode_b1(
                    inputs, cache, host_token_ids=host_token_ids, sparse_already_mapped=True
                )
                if sparse_already_mapped
                else self.start_decode_b1(inputs, cache, host_token_ids=host_token_ids)
            )
            tokens = np.asarray(inputs) if host_token_ids is None else host_token_ids
            if sparse_already_mapped:
                return self.finish_decode_b1(
                    first,
                    cache,
                    tokens,
                    ple_embeds_override=ple_embeds_override,
                    ple_packed_caches=ple_packed_caches,
                    return_streams=return_streams,
                    sparse_already_mapped=True,
                )
            return self.finish_decode_b1(
                first,
                cache,
                tokens,
                ple_embeds_override=ple_embeds_override,
                ple_packed_caches=ple_packed_caches,
                return_streams=return_streams,
            )
        is_rolling = cache is not None and any(
            isinstance(entry, RollingDeltaSlotCache) for entry in cache.layers
        )
        c = self.config
        can_try_fused_prefill = (
            not is_rolling
            and inputs.ndim == 2
            and int(inputs.shape[0]) == 1
            and int(inputs.shape[1]) > 1
            and position_ids is None
            and (c.hidden_size, c.hc_count, c.num_experts_per_tok) == (2048, 4, 8)
            and self._activation_dtype() == mx.bfloat16
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )
        if can_try_fused_prefill:
            embeddings = self._embed_tokens(inputs, host_token_ids=host_token_ids)
            hidden = mx.tile(embeddings, (1, 1, c.hc_count))
            if hidden.ndim == 3 and hidden.dtype == mx.bfloat16:
                trace_forward(self, 1)
                normed = None
                for i, layer in enumerate(self.layers):
                    state = cache.ple_states.get(i) if cache is not None else None
                    precomputed = None
                    if layer.ple is not None:
                        precomputed = (
                            ple_embeds_override.get(i)
                            if isinstance(ple_embeds_override, dict)
                            else ple_embeds_override
                        )
                        if precomputed is None:
                            table = self.ple_embeddings[i]
                            if _is_device_ple(table):
                                prev_host = (
                                    state.prev_tokens.copy()
                                    if state is not None
                                    else None
                                )
                                precomputed = table.lookup_device(inputs, prev_host)
                                if state is not None:
                                    tokens = (
                                        np.asarray(inputs)
                                        if host_token_ids is None
                                        else host_token_ids
                                    )
                                    state.advance_history(tokens)
                            else:
                                tokens = (
                                    np.asarray(inputs)
                                    if host_token_ids is None
                                    else host_token_ids
                                )
                                p_cache = (
                                    ple_packed_caches.get(i)
                                    if isinstance(ple_packed_caches, dict)
                                    else None
                                )
                                precomputed = (
                                    state.lookup_cpu(table, tokens, packed_cache=p_cache)
                                    if state is not None
                                    else table.lookup_cpu(tokens, packed_cache=p_cache)[0]
                                )
                    next_hc = (
                        self.hyper_connection_mixer
                        if i + 1 == len(self.layers)
                        else self.layers[i + 1].attn_hyper_connection
                        if self.layers[i + 1].ple is None
                        else None
                    )
                    if sparse_already_mapped:
                        hidden, normed = layer.prefill_fused(
                            hidden,
                            normed,
                            cache.layers[i] if cache is not None else None,
                            ple_state=state,
                            ple_embeds_override=precomputed,
                            position_ids=position_ids,
                            next_norm=next_hc.hc_norm if next_hc is not None else None,
                            sparse_already_mapped=True,
                        )
                    else:
                        hidden, normed = layer.prefill_fused(
                            hidden,
                            normed,
                            cache.layers[i] if cache is not None else None,
                            ple_state=state,
                            ple_embeds_override=precomputed,
                            position_ids=position_ids,
                            next_norm=next_hc.hc_norm if next_hc is not None else None,
                        )
                    next_needs_ple = (
                        i + 1 < len(self.layers)
                        and self.layers[i + 1].ple is not None
                        and not _is_device_ple(self.ple_embeddings.get(i + 1))
                        and (
                            ple_embeds_override is None
                            or (
                                isinstance(ple_embeds_override, dict)
                                and ple_embeds_override.get(i + 1) is None
                            )
                        )
                    )
                    if next_needs_ple or (i + 1) % 8 == 0:
                        mx.async_eval(
                            hidden, normed
                        ) if normed is not None else mx.async_eval(hidden)
                if normed is None:
                    normed = b1.hc_norm(hidden, self.hyper_connection_mixer.hc_norm)
                mixed = self.hyper_connection_mixer.mix_from_normed(normed)
                return (mixed, hidden) if return_streams else mixed
        if sparse_already_mapped:
            hidden = self.forward_streams(
                inputs,
                cache,
                host_token_ids=host_token_ids,
                ple_embeds_override=ple_embeds_override,
                ple_packed_caches=ple_packed_caches,
                position_ids=position_ids,
                sparse_already_mapped=True,
            )
        else:
            hidden = self.forward_streams(
                inputs,
                cache,
                host_token_ids=host_token_ids,
                ple_embeds_override=ple_embeds_override,
                ple_packed_caches=ple_packed_caches,
                position_ids=position_ids,
            )
        mixed = self.hyper_connection_mixer(hidden)
        return (mixed, hidden) if return_streams else mixed

    def forward_verify_mtp(
        self,
        inputs: mx.array,
        cache: Qwen4Cache,
        *,
        position_ids: mx.array | None = None,
        host_token_ids=None,
        ple_embeds_override=None,
        ple_packed_caches=None,
        exact_order: bool = True,
        tree_parent_ids: mx.array | None = None,
        deferred_replay: bool = False,
        sparse_already_mapped: bool = False,
    ) -> tuple[tuple[mx.array, mx.array], mx.array, _MtpTargetTransaction]:
        """Exact `B=1, 1 <= R <= 5` target verifier (or opt-in `exact_order=False` Tree-WY + ReplaySSM)."""
        if getattr(self, "_deterministic_dispatch", False):
            from ._qsa_indexer_metal import (
                is_qsa_indexer_deterministic,
                qsa_indexer_deterministic_scope,
            )

            if not is_qsa_indexer_deterministic():
                with qsa_indexer_deterministic_scope(True):
                    return self.forward_verify_mtp(
                        inputs,
                        cache,
                        position_ids=position_ids,
                        host_token_ids=host_token_ids,
                        ple_embeds_override=ple_embeds_override,
                        ple_packed_caches=ple_packed_caches,
                        exact_order=exact_order,
                        tree_parent_ids=tree_parent_ids,
                        deferred_replay=deferred_replay,
                        sparse_already_mapped=sparse_already_mapped,
                    )
        if exact_order and (tree_parent_ids is not None or deferred_replay):
            raise ValueError(
                "forward_verify_mtp tree_parent_ids / deferred_replay requires exact_order=False"
            )
        if inputs.ndim != 2:
            raise ValueError(
                f"forward_verify_mtp requires [1, T] inputs, got {inputs.shape}"
            )
        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        if b != 1:
            raise ValueError(f"forward_verify_mtp requires B == 1; got B={b}")
        max_r = 5 if exact_order else 32
        if not (1 <= t <= max_r):
            raise ValueError(
                f"forward_verify_mtp enforces 1 <= R <= {max_r}; got R={t}"
            )
        if cache is None:
            raise ValueError("forward_verify_mtp requires a live B=1 Qwen4Cache")
        if len(cache.layers) != len(self.layers):
            raise ValueError("cache layer count does not match model")
        if not exact_order and tree_parent_ids is not None:
            has_non_gdn = any((not layer.is_linear) or (layer.ple is not None) for layer in self.layers)
            if has_non_gdn and not _is_linear_chain_parents(tree_parent_ids, t):
                raise ValueError(
                    "forward_verify_mtp on hybrid QSA/PLE models supports only linear-chain tree_parent_ids; "
                    "branching trees require GDN-only layers or QSA tree-mask support"
                )

        gdn_sink: dict[
            int, list[tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]]
        ] = {}
        qsa_saved_offsets: dict[int, tuple[BatchQSAKVCache, int]] = {}
        ple_spec_states: dict[int, _PLESpeculativeState] = {}

        for i, (layer, entry) in enumerate(zip(self.layers, cache.layers)):
            if layer.is_linear:
                if not isinstance(entry, DeltaSlotCache):
                    raise ValueError(
                        "forward_verify_mtp requires DeltaSlotCache for linear layers"
                    )
                entry_override = getattr(entry, "_gdn_protected_layers", None)
                eff_layer_mode = (
                    layer.linear_attn.state_mode(entry.state_mode)
                    if entry_override is None
                    else layer.linear_attn.state_mode(
                        entry.state_mode, protected_layers=entry_override
                    )
                )
                entry._eff_state_mode = eff_layer_mode
                if exact_order:
                    if entry.replay_ring is not None and entry.replay_ring.has_pending:
                        entry.flush_replay_ring(eff_mode=eff_layer_mode)
                    gdn_sink[i] = [(entry.conv_state, entry.rec_state)]
                else:
                    gdn_sink[i] = [(entry.conv_state, entry._raw_rec_base())]
            else:
                if not isinstance(entry, BatchQSAKVCache) or entry.b_slots != 1:
                    raise ValueError(
                        "forward_verify_mtp requires B=1 BatchQSAKVCache for QSA layers"
                    )
                if int(entry.offsets[0]) + t > int(entry.cap):
                    raise ValueError(
                        f"QSA cache capacity exceeded at layer {i}: "
                        f"offset={entry.offsets[0]} + T={t} > cap={entry.cap}"
                    )
                qsa_saved_offsets[i] = (entry, int(entry.offsets[0]))
            if layer.ple is not None:
                has_override = (
                    isinstance(ple_embeds_override, dict) and i in ple_embeds_override
                ) or (
                    ple_embeds_override is not None
                    and not isinstance(ple_embeds_override, dict)
                )
                if not has_override and host_token_ids is None:
                    table = self.ple_embeddings.get(i)
                    if not _is_device_ple(table):
                        raise ValueError(
                            "Host-backed PLE requires host_token_ids or ple_embeds_override; "
                            "device-only verification requires a device-readable PLE backend"
                        )
                ple_state = cache.ple_states.get(i)
                if ple_state is not None:
                    ple_spec_states[i] = _PLESpeculativeState(
                        ple_state,
                        ple_state.snapshot(slot_ids=(0,), materialize=False),
                        slot_id=0,
                    )

        tx = _MtpTargetTransaction(
            cache,
            t,
            gdn_sink,
            qsa_saved_offsets,
            ple_spec_states,
            slot_id=0,
        )
        try:
            c = self.config
            embed_fn = getattr(self, "_embed_tokens", None)
            embeddings = (
                embed_fn(inputs, host_token_ids=host_token_ids)
                if callable(embed_fn)
                else Qwen4LanguageModel._embed_tokens(
                    self, inputs, host_token_ids=host_token_ids
                )
            )
            hidden = mx.tile(embeddings, (1, 1, c.hc_count))
            use_fused_verify = (
                exact_order
                and hidden.ndim == 3
                and hidden.dtype == mx.bfloat16
                and (c.hidden_size, c.hc_count, c.num_experts_per_tok) == (2048, 4, 8)
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            )
            trace_forward(self, 1)
            normed = None
            for i, layer in enumerate(self.layers):
                ple_state = cache.ple_states.get(i)
                precomputed = None
                if layer.ple is not None:
                    precomputed = (
                        ple_embeds_override.get(i)
                        if isinstance(ple_embeds_override, dict)
                        else ple_embeds_override
                    )
                    if precomputed is None:
                        table = self.ple_embeddings[i]
                        prev_host = (
                            ple_spec_states[i].pre_snapshot.prev_tokens
                            if i in ple_spec_states
                            else None
                        )
                        if _is_device_ple(table):
                            precomputed = table.lookup_device(inputs, prev_host)
                        elif host_token_ids is not None:
                            p_cache = (
                                ple_packed_caches.get(i)
                                if isinstance(ple_packed_caches, dict)
                                else None
                            )
                            precomputed = table.lookup_cpu(
                                host_token_ids, prev_host, packed_cache=p_cache
                            )[0]
                        else:
                            raise ValueError(
                                "Host-backed PLE requires host_token_ids or ple_embeds_override; "
                                "device-only verification requires a device-readable PLE backend"
                            )
                next_needs_ple = (
                    i + 1 < len(self.layers)
                    and self.layers[i + 1].ple is not None
                    and host_token_ids is not None
                    and not _is_device_ple(self.ple_embeddings.get(i + 1))
                    and (
                        ple_embeds_override is None
                        or (
                            isinstance(ple_embeds_override, dict)
                            and ple_embeds_override.get(i + 1) is None
                        )
                    )
                )
                if use_fused_verify:
                    next_hc = (
                        self.hyper_connection_mixer
                        if i + 1 == len(self.layers)
                        else self.layers[i + 1].attn_hyper_connection
                        if self.layers[i + 1].ple is None
                        else None
                    )
                    if sparse_already_mapped:
                        hidden, normed = layer.verify_fused(
                            hidden,
                            normed,
                            cache.layers[i],
                            ple_state=ple_state,
                            ple_embeds_override=precomputed,
                            position_ids=position_ids,
                            gdn_sink=gdn_sink,
                            ple_window_out=ple_spec_states.get(i),
                            next_norm=next_hc.hc_norm if next_hc is not None else None,
                            sparse_already_mapped=True,
                        )
                    else:
                        hidden, normed = layer.verify_fused(
                            hidden,
                            normed,
                            cache.layers[i],
                            ple_state=ple_state,
                            ple_embeds_override=precomputed,
                            position_ids=position_ids,
                            gdn_sink=gdn_sink,
                            ple_window_out=ple_spec_states.get(i),
                            next_norm=next_hc.hc_norm if next_hc is not None else None,
                        )
                    if next_needs_ple or (i + 1) % 8 == 0:
                        mx.async_eval(
                            hidden, normed
                        ) if normed is not None else mx.async_eval(hidden)
                else:
                    if sparse_already_mapped:
                        hidden = layer(
                            hidden,
                            cache.layers[i],
                            ple_state=ple_state,
                            ple_embeds_override=precomputed,
                            position_ids=position_ids,
                            exact_verify=True,
                            gdn_sink=gdn_sink,
                            ple_window_out=ple_spec_states.get(i),
                            tree_parent_ids=tree_parent_ids,
                            verify_exact_order=exact_order,
                            deferred_replay=deferred_replay,
                            sparse_already_mapped=True,
                        )
                    else:
                        hidden = layer(
                            hidden,
                            cache.layers[i],
                            ple_state=ple_state,
                            ple_embeds_override=precomputed,
                            position_ids=position_ids,
                            exact_verify=True,
                            gdn_sink=gdn_sink,
                            ple_window_out=ple_spec_states.get(i),
                            tree_parent_ids=tree_parent_ids,
                            verify_exact_order=exact_order,
                            deferred_replay=deferred_replay,
                        )
                    if mx.default_device() == mx.gpu and (
                        next_needs_ple or (i + 1) % 8 == 0
                    ):
                        mx.async_eval(hidden)
            if use_fused_verify:
                if normed is None:
                    normed = b1.hc_norm(hidden, self.hyper_connection_mixer.hc_norm)
                mixed = self.hyper_connection_mixer.mix_from_normed(normed, exact=True)
            else:
                mixed = self.hyper_connection_mixer(hidden, exact=True)
            am_mx = (
                self.lm_head.argmax_rows(mixed)
                if isinstance(self.lm_head, ColdLMHeadWrapper)
                else lm_head_argmax_rows(mixed, self.lm_head)
            )
            return (mixed, hidden), am_mx, tx
        except BaseException:
            tx.rollback()
            raise

    @property
    def lm_head_wired_bytes(self) -> int:
        """Exact GPU-resident wired bytes held by `self.lm_head` plus any resident cold head."""
        head = getattr(self, "lm_head", None)
        cold = getattr(self, "_cold_lm_head", None)
        if head is None:
            raw_cold = getattr(cold, "wired_bytes", 0) if cold is not None else 0
            return (
                int(raw_cold)
                if isinstance(raw_cold, (int, np.integer))
                and not isinstance(raw_cold, bool)
                and int(raw_cold) > 0
                else 0
            )
        if isinstance(head, ColdLMHeadWrapper):
            return int(head.wired_bytes)
        total = 0
        seen: set[int] = set()
        for attr in ("weight", "scales", "biases", "bias"):
            arr = getattr(head, attr, None)
            if isinstance(arr, mx.array) and id(arr) not in seen:
                seen.add(id(arr))
                total += int(arr.nbytes)
        if cold is not None:
            raw_cold = getattr(cold, "wired_bytes", 0)
            if (
                isinstance(raw_cold, (int, np.integer))
                and not isinstance(raw_cold, bool)
                and int(raw_cold) > 0
            ):
                total += int(raw_cold)
        return total

    def lm_head_slice(self, x, sample_indices=None):
        """Score active rows, or explicit original token IDs without a full matmul."""
        if sample_indices is None:
            return self.lm_head(x)
        if self.sample_indices is None:
            return self.lm_head.select(sample_indices)(x)
        if self._cold_lm_head is not None:
            return self._cold_lm_head.rows(sample_indices)(x)
        raise ValueError(
            "scoring original rows outside a remapped head requires a cold head"
        )

    def compute_full_logits_1d(self, hidden):
        if self.sample_indices is not None and self._cold_lm_head is not None:
            return self._cold_lm_head.compute_full_logits_1d(hidden)
        return self.lm_head(hidden.reshape(-1))

    def lm_head_argmax(self, hidden, *, telemetry=False, valid_mask=None):
        row = hidden.reshape(-1)
        if (
            isinstance(self.lm_head, ColdLMHeadWrapper)
            and not telemetry
            and valid_mask is None
        ):
            return row, self.lm_head.argmax_batch(row.reshape(1, -1))[0]
        idx, stats = _argmax_bf16_single_pass(
            row, self.lm_head, telemetry=telemetry, valid_mask=valid_mask
        )
        return (row, idx, stats) if telemetry else (row, idx)

    def __call__(self, inputs, cache=None, **kwargs):
        return self.lm_head(self.forward_hidden(inputs, cache, **kwargs))

    def close(self):
        first_exc: BaseException | None = None

        def _capture(fn) -> None:
            nonlocal first_exc
            try:
                fn()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc

        try:
            preseeded = getattr(self, "_preseeded_ple_caches", None)
            if isinstance(preseeded, dict):
                for pc in list(preseeded.values()):
                    clear_pc = getattr(pc, "clear", None)
                    if callable(clear_pc):
                        _capture(clear_pc)
                preseeded.clear()
            self._preseeded_ple_caches = {}
            ple_embeddings = getattr(self, "ple_embeddings", None)
            if ple_embeddings:
                for embedding in list(ple_embeddings.values()):
                    close_fn = getattr(embedding, "close", None)
                    if callable(close_fn):
                        _capture(close_fn)
            emb_close = getattr(getattr(self, "embed_tokens", None), "close", None)
            if callable(emb_close):
                _capture(emb_close)
            lm_head = getattr(self, "lm_head", None)
            head_cold = getattr(lm_head, "_cold", None)
            head_close = getattr(lm_head, "close", None)
            if callable(head_close):
                _capture(head_close)
            cold_lm_head = getattr(self, "_cold_lm_head", None)
            self._cold_lm_head = None
            if cold_lm_head is not None and not (callable(head_close) and cold_lm_head is head_cold):
                cold_close = getattr(cold_lm_head, "close", None)
                if callable(cold_close):
                    _capture(cold_close)
            pool = getattr(self, "_expert_offload_pool", None)
            self._expert_offload_pool = None
            pool_close = getattr(pool, "close", None)
            if callable(pool_close):
                _capture(pool_close)
            layers = getattr(self, "layers", None)
            if layers:
                for layer in list(layers):
                    mlp = getattr(layer, "mlp", None)
                    sw = getattr(mlp, "switch_mlp", None) if mlp is not None else None
                    sw_close = getattr(sw, "close", None)
                    if callable(sw_close):
                        _capture(sw_close)
        finally:
            try:
                clear_qwen4_mpp_pack_states(self)
            except Exception:
                pass
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc


def estimate_resident_model_bytes(model: Any) -> int:
    """Estimate exact GPU-resident bytes for a loaded Qwen4 model without allocating or syncing.

    Accounts for resident MLX parameters (including sliced/QMV-aligned `HeadRows`),
    `OmxXortSwitchGLUAdapter` (`resident_nbytes`), offloaded expert slabs, resident PLE
    buffers, and any wired cold-head bytes (`0` for lazy `ColdLMHead`, `hi4` for Hybrid
    `BitWoven`, `2*V` for Pure-SSD `BitWoven`) without double-counting shared tensors.
    """
    if model is None:
        return 0
    seen_leaves: dict[int, Any] = {}
    seen_visit_containers: dict[int, Any] = {}
    seen_buf_containers: dict[int, Any] = {}
    total_bytes = 0
    omx_adapters: list[Any] = []
    seen_omx: dict[int, Any] = {}
    offload_stores: list[tuple[Any, Any]] = []
    seen_offload: dict[int, Any] = {}

    def _visit(root: Any) -> None:
        nonlocal total_bytes
        if root is None:
            return
        stack: list[Any] = [root]
        while stack:
            obj = stack.pop()
            if obj is None:
                continue
            if isinstance(obj, mx.array):
                oid = id(obj)
                if oid not in seen_leaves:
                    seen_leaves[oid] = obj
                    total_bytes += int(obj.nbytes)
                continue
            if isinstance(obj, Mapping):
                cid = id(obj)
                if cid in seen_visit_containers:
                    continue
                seen_visit_containers[cid] = obj
                stack.extend(obj.values())
                continue
            if isinstance(obj, (list, tuple)):
                cid = id(obj)
                if cid in seen_visit_containers:
                    continue
                seen_visit_containers[cid] = obj
                stack.extend(obj)

    def _record_hooks(mod: Any) -> None:
        if mod is None:
            return
        if bool(getattr(mod, "is_omx_xort", False)) or (
            type(mod).__name__ == "OmxXortSwitchGLUAdapter"
        ):
            mid = id(mod)
            if mid not in seen_omx:
                seen_omx[mid] = mod
                omx_adapters.append(mod)
        store = getattr(mod, "_offload", None)
        if store is not None:
            mid = id(mod)
            if mid not in seen_offload:
                seen_offload[mid] = mod
                offload_stores.append((mod, store))

    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        _visit(params_fn())

    apply_fn = getattr(model, "apply_to_modules", None)
    if callable(apply_fn):
        def _visit_mod(_path: Any, child: Any) -> None:
            _record_hooks(child)
            groups = getattr(child, "_packed", None)
            if groups is not None:
                for grp in groups:
                    gp = getattr(grp, "parameters", None)
                    if callable(gp):
                        _visit(gp())
            for mapping in (
                child if isinstance(child, Mapping) else None,
                getattr(child, "__dict__", None),
            ):
                if isinstance(mapping, Mapping):
                    for k, v in mapping.items():
                        if isinstance(k, str) and k.startswith("_") and k != "_packed":
                            if isinstance(v, (mx.array, list, tuple, Mapping)):
                                _visit(v)

        apply_fn(_visit_mod)

    layers_seq = getattr(model, "layers", None)
    if isinstance(layers_seq, Sequence) and not isinstance(layers_seq, (str, bytes, bytearray)):
        for ly in layers_seq:
            _record_hooks(ly)
            mlp = getattr(ly, "mlp", None)
            if mlp is not None:
                _record_hooks(mlp)
                for sub_name in ("switch_mlp", "experts"):
                    _record_hooks(getattr(mlp, sub_name, None))

    def _visit_buf(root: Any) -> None:
        nonlocal total_bytes
        if root is None:
            return
        stack: list[Any] = [root]
        while stack:
            buf = stack.pop()
            if buf is None:
                continue
            if isinstance(buf, (bytes, bytearray)):
                oid = id(buf)
                if oid not in seen_leaves:
                    seen_leaves[oid] = buf
                    total_bytes += len(buf)
                continue
            if isinstance(buf, (memoryview, mx.array, np.ndarray)):
                oid = id(buf)
                if oid not in seen_leaves:
                    seen_leaves[oid] = buf
                    total_bytes += int(buf.nbytes)
                continue
            if isinstance(buf, Mapping):
                cid = id(buf)
                if cid in seen_buf_containers:
                    continue
                seen_buf_containers[cid] = buf
                stack.extend(buf.values())
                continue
            if isinstance(buf, (list, tuple)):
                cid = id(buf)
                if cid in seen_buf_containers:
                    continue
                seen_buf_containers[cid] = buf
                stack.extend(buf)

    ple_tables = getattr(model, "ple_embeddings", None)
    if isinstance(ple_tables, Mapping):
        for tbl in ple_tables.values():
            tbl_dict = getattr(tbl, "__dict__", None)
            if isinstance(tbl_dict, Mapping):
                for v in tbl_dict.values():
                    if isinstance(v, mx.array):
                        _visit(v)
            _visit_buf(getattr(tbl, "_resident", None))
            _visit_buf(getattr(tbl, "_resident_side", None))

    cold_head = getattr(model, "_cold_lm_head", None)
    if cold_head is not None and id(cold_head) not in seen_leaves:
        raw_wired = getattr(cold_head, "wired_bytes", 0)
        if (
            not isinstance(raw_wired, bool)
            and isinstance(raw_wired, (int, np.integer))
            and int(raw_wired) > 0
        ):
            already = 0
            seen_already: dict[int, Any] = {}
            cd = getattr(cold_head, "__dict__", None)
            if isinstance(cd, Mapping):
                for v in cd.values():
                    if isinstance(v, mx.array) and id(v) in seen_leaves and id(v) not in seen_already:
                        seen_already[id(v)] = v
                        already += int(v.nbytes)
            total_bytes += max(0, int(raw_wired) - already)
            seen_leaves[id(cold_head)] = cold_head

    def _is_nonneg_int(val: Any) -> bool:
        return (
            val is not None
            and not isinstance(val, bool)
            and isinstance(val, (int, np.integer))
            and int(val) >= 0
        )

    def _collect_counted_mx_bytes(roots: Sequence[Any]) -> tuple[int, list[mx.array]]:
        already_b = 0
        seen_local_arr: dict[int, Any] = {}
        seen_local_ctr: dict[int, Any] = {}
        found_arrs: list[mx.array] = []
        stack: list[Any] = list(roots)
        while stack:
            item = stack.pop()
            if item is None:
                continue
            if isinstance(item, mx.array):
                iid = id(item)
                if iid not in seen_local_arr:
                    seen_local_arr[iid] = item
                    found_arrs.append(item)
                    if iid in seen_leaves:
                        already_b += int(item.nbytes)
                continue
            cid = id(item)
            if cid in seen_local_ctr:
                continue
            if isinstance(item, Mapping):
                seen_local_ctr[cid] = item
                stack.extend(item.values())
                continue
            if isinstance(item, (list, tuple)):
                seen_local_ctr[cid] = item
                stack.extend(item)
                continue
            p_sub = getattr(item, "parameters", None)
            if callable(p_sub):
                seen_local_ctr[cid] = item
                stack.append(p_sub())
        return already_b, found_arrs

    accounted_stores: dict[int, Any] = {}
    for adapter in omx_adapters:
        raw_res = getattr(adapter, "resident_nbytes", None)
        if _is_nonneg_int(raw_res):
            roots_a: list[Any] = []
            if isinstance(adapter, Mapping):
                roots_a.append(adapter)
            ad = getattr(adapter, "__dict__", None)
            if isinstance(ad, Mapping):
                roots_a.extend(
                    v for k, v in ad.items() if k not in ("_offload", "_weights_cache")
                )
            p_fn_a = getattr(adapter, "parameters", None)
            if callable(p_fn_a):
                roots_a.append(p_fn_a())
            already_a, found_a = _collect_counted_mx_bytes(roots_a)
            total_bytes += max(0, int(raw_res) - already_a)
            for arr in found_a:
                seen_leaves[id(arr)] = arr
            ad_store = getattr(adapter, "_offload", None)
            if ad_store is not None:
                ad_cold_res = getattr(adapter, "resident_cold_nbytes", None)
                st_cold_res = getattr(ad_store, "resident_cold_nbytes", None)
                if (
                    not _is_nonneg_int(st_cold_res)
                    or not _is_nonneg_int(ad_cold_res)
                    or int(ad_cold_res) >= int(st_cold_res)
                ):
                    accounted_stores[id(ad_store)] = ad_store

    for mod, store in offload_stores:
        if id(store) in accounted_stores:
            continue
        raw_st = getattr(store, "resident_cold_nbytes", None)
        if raw_st is None:
            raw_st = getattr(store, "resident_nbytes", None)
        if _is_nonneg_int(raw_st):
            mod_roots: list[Any] = []
            for proj_name in ("gate_up_proj", "down_proj"):
                proj = getattr(mod, proj_name, None)
                if proj is not None:
                    mod_roots.append(proj)
            for view_attr in ("_view_owners", "_view_aliases"):
                views = getattr(store, view_attr, None)
                if isinstance(views, (list, tuple)):
                    mod_roots.append(views)
            already_b, found_arrs = _collect_counted_mx_bytes(mod_roots)
            total_bytes += max(0, int(raw_st) - already_b)
            for arr in found_arrs:
                seen_leaves[id(arr)] = arr
            accounted_stores[id(store)] = store

    pool = getattr(model, "_expert_offload_pool", None)
    if pool is not None:
        pool_layers = getattr(pool, "layers", None)
        if isinstance(pool_layers, Mapping):
            for store in pool_layers.values():
                if store is None or id(store) in accounted_stores:
                    continue
                adapter_ref = getattr(store, "_adapter_ref", None)
                if callable(adapter_ref):
                    linked_adapter = adapter_ref()
                    if linked_adapter is not None and id(linked_adapter) in seen_omx:
                        ad_cold_res = getattr(linked_adapter, "resident_cold_nbytes", None)
                        st_cold_res = getattr(store, "resident_cold_nbytes", None)
                        if (
                            not _is_nonneg_int(st_cold_res)
                            or not _is_nonneg_int(ad_cold_res)
                            or int(ad_cold_res) >= int(st_cold_res)
                        ):
                            accounted_stores[id(store)] = store
                            continue
                raw_st = getattr(store, "resident_cold_nbytes", None)
                if raw_st is None:
                    raw_st = getattr(store, "resident_nbytes", None)
                if _is_nonneg_int(raw_st):
                    store_roots: list[Any] = []
                    for view_attr in ("_view_owners", "_view_aliases"):
                        views = getattr(store, view_attr, None)
                        if isinstance(views, (list, tuple)):
                            store_roots.append(views)
                    already_b, found_arrs = _collect_counted_mx_bytes(store_roots)
                    total_bytes += max(0, int(raw_st) - already_b)
                    for arr in found_arrs:
                        seen_leaves[id(arr)] = arr
                    accounted_stores[id(store)] = store

    return int(total_bytes)


def load_qwen4_model(model_dir, **kwargs):
    """Load local checkpoint shards, materializing only tensors used by the text model.

    Pass ``e8_dir`` (and optional ``e8_backend``) to perform a zero-spike direct load of
    Conway-Sloane E8 routed experts while skipping base MoE tensors and MoE-only shards.
    """
    from ._checkpoint import load_qwen4_model as load

    return load(model_dir, **kwargs)


__all__ = [
    "ColdLMHead",
    "ColdLMHeadWrapper",
    "DEFAULT_GDN_FP32_PROTECTED_LAYERS",
    "DeltaSlotCache",
    "DeltaSlotSnapshot",
    "Qwen4Cache",
    "Qwen4Config",
    "Qwen4DecoderLayer",
    "Qwen4GatedDeltaNet",
    "Qwen4LanguageModel",
    "Qwen4MTPModule",
    "Qwen4SparseMoeBlock",
    "RESTING_GDN_CODEC_RHT128",
    "RollingDeltaSlotCache",
    "estimate_resident_model_bytes",
    "load_qwen4_model",
    "resolve_qwen4_gdn_layer_state_mode",
    "resolve_resting_gdn_codec",
    "restore_cache_prefix",
    "snapshot_cache_prefix",
    "snapshot_nbytes",
]
