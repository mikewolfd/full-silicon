"""External Objective Outcome Benchmark Suite for ``fast-silicon`` (zero LLM-judge, zero ``datasets``/``torch``/``scipy``)."""

from __future__ import annotations

# PEP 562 lazy submodule export map: keeps `import fast_shared.outcome_eval` and pure-stdlib
# submodules (`coding`, `evidence`, `qualification`, `rank_aggregate`) < 10 ms with zero eager
# `pyarrow`, `numpy`, or `mlx` imports so lightweight cross-repo consumers do not fail when
# optional deps are absent.
_PYARROW_OPTIONAL_MODULES: frozenset[str] = frozenset({
    ".hub_loader",
})

_LAZY_MODULES: dict[str, tuple[str, ...]] = {
    '.chat_reasoning': (
        'INSTRUCTION_VERIFIERS',
        'check_chat_validity',
        'evaluate_instruction_following',
        'evaluate_livebench_reasoning',
        'evaluate_math_500',
        'evaluate_mmlu_redux',
        'extract_boxed_answer',
        'extract_livebench_answer',
        'extract_mmlu_choice',
        'generate_loose_variants',
        'math_answers_equivalent',
        'normalize_math_expr',
        'repeat_4gram_rate',
        'split_sentences',
        'tokenize_words',
        'verify_instruction',
    ),
    '.hub_loader': (
        'ALLOWED_CODING_LICENSES',
        'ALLOWED_LEGALBENCH_SUBSETS',
        'ALLOWED_LONGEMBED_SUBSETS',
        'ALLOWED_REWARDBENCH2_SUBSETS',
        'CLINC150_DOMAINS',
        'CLINC150_INTENT_TO_DOMAIN',
        'DEFAULT_CACHE_DIR',
        'DEFAULT_LOCK_FILENAME',
        'DOCLAYNET_CLASS_LABELS',
        'FORBIDDEN_LEGALBENCH_SUBSETS',
        'FORBIDDEN_LONGEMBED_SUBSETS',
        'OLMOCR_BENCH_CATEGORIES',
        'OMNIDOC_SCORED_TEXT_CATEGORIES',
        'build_cord_v2_schema',
        'build_vrdu_schema',
        'compute_file_sha256',
        'download_pinned_file',
        'filter_legalbench_subsets',
        'filter_longembed_subsets',
        'load_banking77',
        'load_bfcl_v3',
        'load_clinc_oos',
        'load_cord_v2',
        'load_doclaynet_gov',
        'load_extractbench',
        'load_fintabnet_otsl',
        'load_humaneval_plus',
        'load_ifbench_test',
        'load_ifeval',
        'load_jsonschemabench',
        'load_legalbench_rag',
        'load_liquidai_extraction',
        'load_livebench_reasoning',
        'load_lockfile',
        'load_longembed_subset',
        'load_math_500',
        'load_mbpp',
        'load_mmlu_redux',
        'load_nanobeir_subset',
        'load_olmocr_bench',
        'load_omnidocbench_en',
        'load_puredocbench_en',
        'load_puredocbench_legal_gov',
        'load_ragtruth',
        'load_reward_bench_2',
        'load_vrdu',
        'normalize_cord_v2_parse',
        'omnidoc_layout_gold',
        'read_arrow_ipc_rows',
        'read_jsonl_rows',
        'read_parquet_class_names',
        'read_parquet_rows',
        'reconstruct_fintabnet_html',
        'resolve_cache_dir',
        'resolve_lockfile_path',
        'sha256_sort_key',
        'stage_tier_datasets',
        'stratified_sha256_sample',
    ),
}

_LAZY_ALIASES: dict[str, tuple[str, str]] = {
}

_LAZY_SYMBOL_MAP: dict[str, tuple[str, str]] = {
    **{sym: (mod_name, sym) for mod_name, syms in _LAZY_MODULES.items() for sym in syms},
    **_LAZY_ALIASES,
}
_LAZY_SUBMODULE_NAMES: frozenset[str] = frozenset({
    'chat_reasoning',
    'hub_loader',
})

__all__ = sorted(_LAZY_SYMBOL_MAP)


def _import_lazy_submodule(mod_rel: str, display_name: str) -> object:
    import importlib

    try:
        return importlib.import_module(mod_rel, package=__name__)
    except ImportError as exc:
        err_name = getattr(exc, "name", None) or ""
        if err_name == "mlx" or err_name.startswith("mlx."):
            raise ImportError(
                f"fast_shared.outcome_eval.{display_name} requires an optional dependency that is not installed ({exc})."
            ) from exc
        if mod_rel in _PYARROW_OPTIONAL_MODULES and (
            err_name == "pyarrow" or err_name.startswith("pyarrow.")
        ):
            raise ImportError(
                f"fast_shared.outcome_eval.{display_name} requires an optional dependency that is not installed ({exc})."
            ) from exc
        raise


def __getattr__(name: str) -> object:
    spec = _LAZY_SYMBOL_MAP.get(name)
    if spec is not None:
        mod_rel, attr_name = spec
        mod = _import_lazy_submodule(mod_rel, name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    if name in _LAZY_SUBMODULE_NAMES:
        mod = _import_lazy_submodule(f".{name}", name)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULE_NAMES))
