"""Declarative batch worker templates for every built-in Full Silicon model.

Keeps model-specific runtime identity, native runner library pinning,
environment prefixes, capability gates, tokenizer cache controls, and
fail-closed resident reset verification in one registry inside `fast-shared`,
leaving `fast-worker` completely model-agnostic.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PREFIX_STAT_KEYS: tuple[str, ...] = (
    "bytes_held",
    "snapshot_count",
    "node_count",
    "seen_first_chunks",
    "header_bytes_held",
    "header_entries",
)

_COREML_SCRATCH_ARRAYS: tuple[str, ...] = (
    "h_all",
    "b_all",
    "cs_all",
    "ss_all",
    "cf_all",
    "sf_all",
    "out_all",
    "ids_flat",
    "pos_flat",
    "span_offsets",
    "spans_se",
    "doc_lane_se",
    "scratch_pooled",
    "out_embs",
)

_PPLX_STAGING_ARRAYS: tuple[str, ...] = (
    "h_in_u16",
    "bias_u16",
    "c32_u16",
    "s32_u16",
    "tvalid_u16",
    "carry_u16",
    "h_out_u16",
)


def _dedupe(items: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class WorkerTemplate:
    """Worker isolation, identity, and capability contract for one built-in model."""

    model_id: str
    factory: str
    package: str
    dist_name: str
    default_options: tuple[tuple[str, Any], ...]
    allowed_kinds: tuple[str, ...]
    profile: str = "gpu"
    extra_runtime_modules: tuple[str, ...] = ("tokenizers",)
    extra_dist_names: tuple[str, ...] = ("tokenizers",)
    native_lib_attrs: tuple[str, ...] = ()
    env_prefixes: tuple[str, ...] = ("FAST_SILICON_", "MLX_")
    supports_protected_placement: bool = True
    supports_resident: bool = True
    supports_prefix_cache: bool = False
    reset_kind: str = ""

    @property
    def options(self) -> dict[str, Any]:
        return dict(self.default_options)

    @property
    def runtime_modules(self) -> tuple[str, ...]:
        """Installed source/native module roots hashed into protected placement digests."""
        return _dedupe(("fast_shared", "fast_worker", self.package, "mlx", *self.extra_runtime_modules))

    @property
    def resident_runtime_modules(self) -> tuple[str, ...]:
        """Installed source/native module roots pinned by local resident workers & batch caches."""
        return _dedupe(("fast_worker", "fast_shared", self.package, "mlx", *self.extra_runtime_modules))

    @property
    def runtime_packages(self) -> tuple[str, ...]:
        """Installed distribution versions hashed into protected placement digests."""
        return _dedupe(("fast-shared", self.dist_name, "fast-worker", "mlx", "mlx-metal", *self.extra_dist_names, "numpy"))


BUILTIN_WORKER_TEMPLATES: tuple[WorkerTemplate, ...] = (
    WorkerTemplate(
        model_id="bge-small",
        factory="fast_bge_small.engine:FastBgeSmall",
        package="fast_bge_small",
        dist_name="fast-bge-small",
        default_options=(
            ("default_mode", "hetero"),
            ("warmup", False),
            ("auto_prebuilt", True),
            ("local_files_only", True),
        ),
        allowed_kinds=("embeddings",),
        native_lib_attrs=("ane_dylib", "cpu_dylib"),
        env_prefixes=("FAST_BGE_SMALL_", "FAST_BGE_", "FAST_SILICON_", "MLX_"),
        supports_protected_placement=True,
        supports_resident=True,
        supports_prefix_cache=False,
        reset_kind="bge_small",
    ),
    WorkerTemplate(
        model_id="embeddinggemma-2",
        factory="fast_embeddinggemma_2.engine:FastEmbeddingGemma2",
        package="fast_embeddinggemma_2",
        dist_name="fast-embeddinggemma-2",
        default_options=(
            ("default_mode", "hetero"),
            ("warmup", False),
            ("auto_prebuilt", True),
            ("local_files_only", True),
        ),
        allowed_kinds=("embeddings",),
        native_lib_attrs=("coreml_dylib", "io_dylib"),
        env_prefixes=("FAST_EMBEDDINGGEMMA2_", "FAST_SILICON_", "MLX_"),
        supports_protected_placement=True,
        supports_resident=True,
        supports_prefix_cache=False,
        reset_kind="embeddinggemma2",
    ),
    WorkerTemplate(
        model_id="pplx",
        factory="fast_pplx.engine:FastPplx",
        package="fast_pplx",
        dist_name="fast-pplx",
        default_options=(
            ("mode", "auto"),
            ("auto_prebuilt", True),
            ("local_files_only", True),
        ),
        allowed_kinds=("embeddings",),
        native_lib_attrs=("coreml_dylib", "io_dylib"),
        env_prefixes=("FAST_PPLX_", "FAST_SILICON_", "MLX_"),
        supports_protected_placement=True,
        supports_resident=True,
        supports_prefix_cache=False,
        reset_kind="pplx",
    ),
    WorkerTemplate(
        model_id="gemma4",
        factory="fast_gemma4.engine:FastGemma4Engine",
        package="fast_gemma4",
        dist_name="fast-gemma4",
        default_options=(
            ("local_files_only", True),
            ("warmup", False),
        ),
        allowed_kinds=("chat", "completions"),
        native_lib_attrs=("lib_ane_prefix",),
        env_prefixes=("FAST_GEMMA4_", "FAST_SILICON_", "MLX_"),
        supports_protected_placement=True,
        supports_resident=True,
        supports_prefix_cache=True,
        reset_kind="gemma4",
    ),
    WorkerTemplate(
        model_id="qwen3",
        factory="fast_qwen3.engine:FastQwen3Engine",
        package="fast_qwen3",
        dist_name="fast-qwen3",
        default_options=(
            ("local_files_only", True),
            ("warmup", True),
        ),
        allowed_kinds=("chat", "completions"),
        env_prefixes=("FAST_QWEN3_", "FAST_SILICON_", "MLX_"),
        supports_protected_placement=True,
        supports_resident=True,
        # Disabled until FastQwen3Engine honors pinned-session 1-hit admission,
        # emits per-call/per-item cache usage counters, and PrefixTree supports
        # strided disk checkpointing for GDN snapshot-bearing prefixes.
        supports_prefix_cache=False,
        reset_kind="qwen3",
    ),
    WorkerTemplate(
        model_id="qwen4",
        factory="fast_qwen4.engine:FastQwen4Engine",
        package="fast_qwen4",
        dist_name="fast-qwen4",
        default_options=(
            ("local_files_only", True),
            ("fp32_router", True),
        ),
        allowed_kinds=("chat", "completions"),
        extra_runtime_modules=("tiktoken",),
        extra_dist_names=("tiktoken",),
        env_prefixes=("FAST_QWEN4_", "FAST_SILICON_", "MLX_"),
        supports_protected_placement=True,
        supports_resident=True,
        # FastQwen4Engine instantiates PrefixTree lazily inside per-batch rolling
        # schedulers rather than eagerly at load time, so private batch prefix-disk
        # reuse remains disabled until rolling-tree checkpoint wiring is added.
        supports_prefix_cache=False,
        reset_kind="qwen4",
    ),
    WorkerTemplate(
        model_id="gpt-oss",
        factory="fast_gpt_oss.engine:FastGptOssEngine",
        package="fast_gpt_oss",
        dist_name="fast-gpt-oss",
        default_options=(
            ("local_files_only", True),
            ("warmup", False),
        ),
        allowed_kinds=("chat", "completions"),
        env_prefixes=("FAST_GPT_OSS_", "FAST_SILICON_", "MLX_"),
        supports_protected_placement=True,
        supports_resident=True,
        # Disabled until FastGptOssEngine emits per-call/per-item cache usage
        # counters in cache_usage.READ_FIELDS and PrefixTree supports strided
        # disk checkpointing for SWA snapshot-bearing prefixes.
        supports_prefix_cache=False,
        reset_kind="gpt_oss",
    ),
)

WORKER_TEMPLATES_BY_ID: dict[str, WorkerTemplate] = {t.model_id: t for t in BUILTIN_WORKER_TEMPLATES}
WORKER_TEMPLATES_BY_FACTORY: dict[str, WorkerTemplate] = {t.factory: t for t in BUILTIN_WORKER_TEMPLATES}
DEFAULT_TEMPLATE: WorkerTemplate = WORKER_TEMPLATES_BY_ID["gemma4"]


def template_for_model(model_id: str | None) -> WorkerTemplate | None:
    if not isinstance(model_id, str):
        return None
    return WORKER_TEMPLATES_BY_ID.get(model_id.strip())


def template_for_factory(factory: str | None) -> WorkerTemplate | None:
    if not isinstance(factory, str):
        return None
    return WORKER_TEMPLATES_BY_FACTORY.get(factory.strip())


def resolve_template(
    template: WorkerTemplate | str | None = None,
    *,
    factory: str | None = None,
) -> WorkerTemplate | None:
    if isinstance(template, WorkerTemplate):
        return template
    if isinstance(template, str):
        return template_for_model(template) or template_for_factory(template)
    if factory is not None:
        return template_for_factory(factory)
    return None


def native_runtime_paths(template: WorkerTemplate) -> list[tuple[str, Path]]:
    """Return existing native runner `.dylib`/`.so` files outside `src/` for a template.

    Uses `batch_identity._paths()` so Metal/MLX is never imported during path resolution.
    Keys are portable logical identifiers (`native/<attr>`) independent of host paths.
    """
    if not template.native_lib_attrs:
        return []
    import importlib.util
    from .batch_identity import _paths

    spec = importlib.util.find_spec(template.package)
    origin = getattr(spec, "origin", None)
    if not origin:
        return []
    paths_file = Path(origin).with_name("paths.py")
    if not paths_file.is_file():
        return []
    module = _paths(template.package)
    resolved = module.resolve_paths()
    out: list[tuple[str, Path]] = []
    for attr in template.native_lib_attrs:
        candidate = getattr(resolved, attr, None)
        if isinstance(candidate, (str, Path)):
            path = Path(candidate)
            if path.is_file():
                out.append((f"native/{attr}", path.resolve()))
    return out


def _clear_hf_tokenizer_model(tok_model: Any, *, required: bool) -> None:
    if tok_model is None:
        if required:
            raise ValueError("Missing tokenizer backend model for cache isolation")
        return
    resize = getattr(tok_model, "_resize_cache", None)
    clear = getattr(tok_model, "_clear_cache", None)
    if callable(resize) and callable(clear):
        resize(0)
        clear()
    elif required:
        raise ValueError("Tokenizer backend does not expose cache isolation hooks")


def disable_tokenizer_cache(engine: Any, template: WorkerTemplate) -> None:
    """Disable in-process BPE/Unigram memoization that can retain prompt fragments."""
    kind = template.reset_kind
    if kind in ("gemma4", "gpt_oss"):
        _clear_hf_tokenizer_model(engine.tokenizer.backend.model, required=True)
    elif kind == "qwen3":
        _clear_hf_tokenizer_model(engine.tokenizer.backend_tokenizer.model, required=True)
    elif kind == "qwen4":
        # Qwen4Tokenizer wraps stateless tiktoken.Encoding with no mutable BPE cache.
        return
    elif kind in ("bge_small", "embeddinggemma2"):
        tok = getattr(engine, "tokenizer", None)
        if tok is None:
            raise ValueError("Missing embedding tokenizer for cache isolation")
        trunc = getattr(tok, "_trunc_cache", None)
        pframe = getattr(tok, "_prefix_frame_cache", None)
        if not isinstance(trunc, dict) or not isinstance(pframe, dict):
            raise ValueError("Embedding tokenizer missing expected cache dictionaries")
        # EmbeddingGemma-2 uses a BPE tokenizer with mutable memoization; BGE-Small
        # uses WordPiece which has no internal BPE cache.
        required = kind == "embeddinggemma2"
        disable_fn = getattr(tok, "disable_cache", None)
        if callable(disable_fn):
            disable_fn(required=required)
        else:
            raw = getattr(tok, "_tok", None)
            _clear_hf_tokenizer_model(getattr(raw, "model", None), required=required)
            for cached_tok in trunc.values():
                _clear_hf_tokenizer_model(getattr(cached_tok, "model", None), required=required)
            pframe.clear()
    elif kind == "pplx":
        tok = getattr(engine, "tokenizer", None)
        raw = getattr(tok, "_tokenizer", None)
        _clear_hf_tokenizer_model(getattr(raw, "model", None), required=True)
    else:
        raise ValueError(f"Unsupported resident template: {template.model_id!r}")


def _zero_array(buf: Any) -> None:
    fill = getattr(buf, "fill", None)
    if callable(fill):
        fill(0)


def _zero_coreml_scratch(scratch: Any) -> None:
    if scratch is None:
        return
    for attr in _COREML_SCRATCH_ARRAYS:
        arr = getattr(scratch, attr, None)
        if arr is not None:
            _zero_array(arr)


def _zero_pplx_staging_rings(ane: Any) -> None:
    if ane is None:
        return
    rings = getattr(ane, "_staging_rings", None)
    if isinstance(rings, dict):
        for slots in rings.values():
            for slot in slots:
                for attr in _PPLX_STAGING_ARRAYS:
                    arr = getattr(slot, attr, None)
                    if arr is not None:
                        _zero_array(arr)
    cursors = getattr(ane, "_ring_cursors", None)
    if isinstance(cursors, dict):
        for cap in list(cursors):
            cursors[cap] = 0


def _clear_qwen4_ple_caches(engine: Any) -> None:
    packed = getattr(engine, "_ple_packed_caches", None)
    if isinstance(packed, dict):
        for cache in packed.values():
            for attr in ("payload", "tags", "age"):
                _zero_array(getattr(cache, attr, None))
            for attr in ("hits", "misses", "inserts", "evictions"):
                if hasattr(cache, attr):
                    setattr(cache, attr, 0)
        packed.clear()
    if hasattr(engine, "_ple_packed_caches"):
        engine._ple_packed_caches = None

    tables = getattr(getattr(engine, "model", None), "ple_embeddings", None)
    if isinstance(tables, dict):
        for tbl in tables.values():
            row_cache = getattr(tbl, "_row_cache", None)
            if row_cache is None:
                continue
            lock = getattr(tbl, "_row_cache_lock", None)
            with (lock if lock is not None else nullcontext()):
                row_cache.clear()
                if row_cache:
                    raise RuntimeError("Resident engine retained request state")


def _reset_base_fast_tokenizer(engine: Any) -> None:
    tok = getattr(engine, "tokenizer", None)
    if tok is None:
        raise RuntimeError("Resident engine missing expected tokenizer")
    trunc = getattr(tok, "_trunc_cache", None)
    pframe = getattr(tok, "_prefix_frame_cache", None)
    if not isinstance(trunc, dict) or not isinstance(pframe, dict):
        raise RuntimeError("Resident engine tokenizer missing expected cache dictionaries")
    clear_fn = getattr(tok, "clear_request_caches", None)
    if callable(clear_fn):
        clear_fn()
    else:
        pframe.clear()
        for t in (getattr(tok, "_tok", None), *trunc.values()):
            clear = getattr(getattr(t, "model", None), "_clear_cache", None)
            if callable(clear):
                clear()
    if pframe:
        raise RuntimeError("Resident engine retained request state")


def reset_engine(engine: Any, template: WorkerTemplate) -> None:
    """Clear all per-request state and fail closed if any mutable state remains."""
    kind = template.reset_kind
    if kind == "gemma4":
        if engine.prefix_disk_store is not None:
            raise ValueError("Resident execution forbids a disk cache")
        engine.clear_prefix_cache()
        engine.clear_session_drafters()
        engine._grammar_cache.clear()
        cache = getattr(getattr(engine.model, "remapper", None), "_fallback_cache", None)
        if cache is not None:
            cache.clear()
        engine._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": 0}
        stats = engine.prefix_tree_stats()
        if (any(stats[k] for k in _PREFIX_STAT_KEYS)
                or engine._grammar_cache
                or (cache is not None and bool(cache))
                or engine._session_drafters or engine._ephemeral_suffix_drafter is not None
                or engine._ane_workers or engine._ane_rings or engine._b1_slot_cache_buf is not None):
            raise RuntimeError("Resident engine retained request state")
        return

    if kind == "qwen3":
        if engine.prefix_disk_store is not None:
            raise ValueError("Resident execution forbids a disk cache")
        engine.clear_prefix_cache()
        engine.clear_session_drafters()
        engine._grammar_cache.clear()
        engine._prefix_cache.clear()
        engine.last_spec_stats = None
        tree = getattr(engine, "prefix_tree", None)
        stats = tree.stats() if tree is not None else {}
        if (any(stats.get(k, 0) for k in _PREFIX_STAT_KEYS)
                or engine._prefix_cache or engine._grammar_cache
                or engine._session_drafters or engine._ephemeral_suffix_drafter is not None
                or engine.last_spec_stats is not None):
            raise RuntimeError("Resident engine retained request state")
        return

    if kind == "qwen4":
        if engine.prefix_disk_store is not None:
            raise ValueError("Resident execution forbids a disk cache")
        engine.clear_prefix_cache()
        engine.clear_session_drafters()
        for rolling_obj in list(engine._rolling_cache.values()):
            if getattr(rolling_obj, "_active_pass", None) is not None:
                raise RuntimeError("Resident engine retained active rolling pass")
            ptree = getattr(rolling_obj, "prefix_tree", None)
            if ptree is not None and any(ptree.stats().get(k, 0) for k in _PREFIX_STAT_KEYS):
                raise RuntimeError("Resident engine retained request state")
        stats = engine.prefix_tree_stats()
        engine._rolling_cache.clear()
        engine.last_mtp_stats = None
        _clear_qwen4_ple_caches(engine)
        if (any(stats.get(k, 0) for k in _PREFIX_STAT_KEYS)
                or engine._rolling_cache
                or getattr(engine, "_ple_packed_caches", None) is not None
                or engine._session_drafters or engine._ephemeral_suffix_drafter is not None
                or engine.last_mtp_stats is not None):
            raise RuntimeError("Resident engine retained request state")
        return

    if kind == "gpt_oss":
        if engine.prefix_disk_store is not None:
            raise ValueError("Resident execution forbids a disk cache")
        engine.clear_prefix_cache()
        engine._grammar_cache.clear()
        pc = getattr(engine, "_prefix_cache", None)
        if pc is not None:
            pc.clear()
        model_obj = getattr(engine, "model", None)
        if model_obj is not None and hasattr(model_obj, "_last_hf_2d"):
            model_obj._last_hf_2d = None
        stats = engine.prefix_tree_stats()
        if (any(stats.get(k, 0) for k in _PREFIX_STAT_KEYS)
                or engine._grammar_cache
                or (pc is not None and bool(pc))
                or getattr(model_obj, "_last_hf_2d", None) is not None):
            raise RuntimeError("Resident engine retained request state")
        return

    if kind == "bge_small":
        engine.last_stats = None
        _zero_array(getattr(engine, "_q_buf", None))
        _reset_base_fast_tokenizer(engine)
        if engine.last_stats is not None:
            raise RuntimeError("Resident engine retained request state")
        return

    if kind == "embeddinggemma2":
        engine.last_stats = None
        for attr in ("_query_scratch", "_ane_scratch", "_ane_scratch_b", "_cpu_scratch"):
            _zero_coreml_scratch(getattr(engine, attr, None))
        _reset_base_fast_tokenizer(engine)
        if engine.last_stats is not None:
            raise RuntimeError("Resident engine retained request state")
        return

    if kind == "pplx":
        lock = getattr(engine, "_stats_lock", None)
        latest = getattr(engine, "_latest_stats", None)
        if not isinstance(latest, dict):
            raise RuntimeError("Resident engine missing expected stats dictionary")
        with (lock if lock is not None else nullcontext()):
            latest.clear()
        local = getattr(engine, "_local_stats", None)
        if local is None:
            raise RuntimeError("Resident engine missing expected thread-local stats")
        # Real FastPplx stores per-thread snapshots on `_local_stats.value`.
        setattr(local, "value", None)
        if hasattr(local, "stats"):
            delattr(local, "stats")
        _zero_pplx_staging_rings(getattr(engine, "ane", None))
        tok = getattr(engine, "tokenizer", None)
        raw = getattr(tok, "_tokenizer", None)
        _clear_hf_tokenizer_model(getattr(raw, "model", None), required=True)
        with (lock if lock is not None else nullcontext()):
            latest_nonempty = bool(latest)
        if (latest_nonempty
                or getattr(local, "value", None) is not None
                or (hasattr(engine, "last_stats") and bool(engine.last_stats))):
            raise RuntimeError("Resident engine retained request state")
        return

    raise ValueError(f"Unsupported resident template reset kind: {kind!r}")


__all__ = [
    "BUILTIN_WORKER_TEMPLATES",
    "DEFAULT_TEMPLATE",
    "WORKER_TEMPLATES_BY_FACTORY",
    "WORKER_TEMPLATES_BY_ID",
    "WorkerTemplate",
    "disable_tokenizer_cache",
    "native_runtime_paths",
    "reset_engine",
    "resolve_template",
    "template_for_factory",
    "template_for_model",
]
