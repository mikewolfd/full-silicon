"""Declarative batch worker templates for every built-in Full Silicon model.

Keeps model-specific runtime identity, environment prefixes, capability gates,
tokenizer cache controls, and fail-closed resident reset verification in one
registry inside `fast-shared`, leaving `fast-worker` completely model-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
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
        supports_prefix_cache=True,
        reset_kind="qwen3",
    ),
    WorkerTemplate(
        model_id="qwen4",
        factory="fast_qwen4.engine:FastQwen4Engine",
        package="fast_qwen4",
        dist_name="fast-qwen4",
        default_options=(
            ("local_files_only", True),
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
        supports_prefix_cache=True,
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
        raw = getattr(tok, "_tok", None)
        _clear_hf_tokenizer_model(getattr(raw, "model", None), required=False)
        for attr in ("_trunc_cache", "_prefix_frame_cache"):
            cache = getattr(tok, attr, None)
            if isinstance(cache, dict):
                cache.clear()
    elif kind == "pplx":
        tok = getattr(engine, "tokenizer", None)
        raw = getattr(tok, "_tokenizer", None)
        _clear_hf_tokenizer_model(getattr(raw, "model", None), required=False)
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
        if (any(stats.get(k, 0) for k in _PREFIX_STAT_KEYS)
                or engine._rolling_cache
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
        stats = engine.prefix_tree_stats()
        if (any(stats.get(k, 0) for k in _PREFIX_STAT_KEYS)
                or engine._grammar_cache
                or (pc is not None and bool(pc))):
            raise RuntimeError("Resident engine retained request state")
        return

    if kind == "bge_small":
        engine.last_stats = None
        _zero_array(getattr(engine, "_q_buf", None))
        tok = getattr(engine, "tokenizer", None)
        trunc = getattr(tok, "_trunc_cache", None)
        pframe = getattr(tok, "_prefix_frame_cache", None)
        if isinstance(trunc, dict):
            trunc.clear()
        if isinstance(pframe, dict):
            pframe.clear()
        if (engine.last_stats is not None
                or (isinstance(trunc, dict) and bool(trunc))
                or (isinstance(pframe, dict) and bool(pframe))):
            raise RuntimeError("Resident engine retained request state")
        return

    if kind == "embeddinggemma2":
        engine.last_stats = None
        for attr in ("_query_scratch", "_ane_scratch", "_ane_scratch_b", "_cpu_scratch"):
            _zero_coreml_scratch(getattr(engine, attr, None))
        tok = getattr(engine, "tokenizer", None)
        trunc = getattr(tok, "_trunc_cache", None)
        pframe = getattr(tok, "_prefix_frame_cache", None)
        if isinstance(trunc, dict):
            trunc.clear()
        if isinstance(pframe, dict):
            pframe.clear()
        if (engine.last_stats is not None
                or (isinstance(trunc, dict) and bool(trunc))
                or (isinstance(pframe, dict) and bool(pframe))):
            raise RuntimeError("Resident engine retained request state")
        return

    if kind == "pplx":
        latest = getattr(engine, "_latest_stats", None)
        if isinstance(latest, dict):
            latest.clear()
        local = getattr(engine, "_local_stats", None)
        if local is not None:
            setattr(local, "stats", None)
        tok = getattr(engine, "tokenizer", None)
        raw = getattr(tok, "_tokenizer", None)
        _clear_hf_tokenizer_model(getattr(raw, "model", None), required=False)
        if ((isinstance(latest, dict) and bool(latest))
                or (local is not None and getattr(local, "stats", None) is not None)):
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
    "reset_engine",
    "resolve_template",
    "template_for_factory",
    "template_for_model",
]
