"""fast-worker: Zero-dependency hardware-aware multi-machine job queue.

Pure Python 3.12+ standard library core (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

__version__ = "0.1.0"

if False:  # pragma: no cover — static type-checking exports without eager `typing` import (~4.5 ms saved)
    from ._mlx_pause_hook import get_mlx_pause_hook_dir as get_mlx_pause_hook_dir
    from .agent import (
        AgentConfig as AgentConfig,
        WorkerAgent as WorkerAgent,
    )
    from .cli import (
        main as main,
        parse_duration_spec as parse_duration_spec,
    )
    from .client import (
        HttpCoordinatorClient as HttpCoordinatorClient,
        connect_or_autostart as connect_or_autostart,
    )
    from .coordinator import (
        CoordinatorConfig as CoordinatorConfig,
        CoordinatorServer as CoordinatorServer,
    )
    from .discovery import (
        DEFAULT_BONJOUR_SERVICE_TYPE as DEFAULT_BONJOUR_SERVICE_TYPE,
        BonjourAdvertiser as BonjourAdvertiser,
        DiscoveredCoordinator as DiscoveredCoordinator,
        decode_txt_record as decode_txt_record,
        discover_coordinators as discover_coordinators,
        encode_txt_record as encode_txt_record,
    )
    from .executor import (
        DarwinPowerAssertion as DarwinPowerAssertion,
        ExecutionReceipt as ExecutionReceipt,
        ExecutionSpec as ExecutionSpec,
        JobExecutor as JobExecutor,
        RunningProcessHandle as RunningProcessHandle,
    )
    from .models import (
        ACTIVE_JOB_STATES as ACTIVE_JOB_STATES,
        ANE_WORKLOAD_CLASSES as ANE_WORKLOAD_CLASSES,
        CPU_WORKLOAD_CLASSES as CPU_WORKLOAD_CLASSES,
        DEFAULT_HEADROOM_AGX_WAIT_SEC as DEFAULT_HEADROOM_AGX_WAIT_SEC,
        FAILED_JOB_STATES as FAILED_JOB_STATES,
        GPU_WORKLOAD_CLASSES as GPU_WORKLOAD_CLASSES,
        MEM_WORKLOAD_CLASSES as MEM_WORKLOAD_CLASSES,
        NON_PAUSABLE_WORKLOAD_CLASSES as NON_PAUSABLE_WORKLOAD_CLASSES,
        PREEMPT_REQUEUE_EXIT_CODE as PREEMPT_REQUEUE_EXIT_CODE,
        PROFILE_PRESETS as PROFILE_PRESETS,
        RECEIPT_SCHEMA_VERSION as RECEIPT_SCHEMA_VERSION,
        TERMINAL_JOB_STATES as TERMINAL_JOB_STATES,
        BurdenState as BurdenState,
        CoreTier as CoreTier,
        JobReceipt as JobReceipt,
        JobRecord as JobRecord,
        JobSpec as JobSpec,
        JobState as JobState,
        NodeCapabilities as NodeCapabilities,
        NodeConfig as NodeConfig,
        NodeRecord as NodeRecord,
        NodeTelemetry as NodeTelemetry,
        OwnerConfig as OwnerConfig,
        Profile as Profile,
        QueueConfig as QueueConfig,
        QuiesceMode as QuiesceMode,
        WorkloadClass as WorkloadClass,
        apply_profile as apply_profile,
        assess_launch_and_timing as assess_launch_and_timing,
        compute_code_fingerprint as compute_code_fingerprint,
        compute_valid_row61 as compute_valid_row61,
        effective_wall_timeout_sec as effective_wall_timeout_sec,
        evaluate_midrun_contention as evaluate_midrun_contention,
        sanitize_log_line as sanitize_log_line,
        sanitize_owner as sanitize_owner,
    )
    from .protocol import (
        API_PREFIX as API_PREFIX,
        API_VERSION as API_VERSION,
        DEFAULT_COORDINATOR_HOST as DEFAULT_COORDINATOR_HOST,
        DEFAULT_COORDINATOR_PORT as DEFAULT_COORDINATOR_PORT,
        DEFAULT_HEARTBEAT_INTERVAL_SEC as DEFAULT_HEARTBEAT_INTERVAL_SEC,
        DEFAULT_LEASE_TTL_SEC as DEFAULT_LEASE_TTL_SEC,
        MAX_BUNDLE_BYTES as MAX_BUNDLE_BYTES,
        MAX_LOG_READ_LIMIT as MAX_LOG_READ_LIMIT,
        ROUTE_GC as ROUTE_GC,
        ROUTE_STATS as ROUTE_STATS,
        AuthError as AuthError,
        ClaimResult as ClaimResult,
        ClusterStatus as ClusterStatus,
        ConflictError as ConflictError,
        CoordinatorClient as CoordinatorClient,
        FastWorkerError as FastWorkerError,
        FencingAbortError as FencingAbortError,
        GcRequest as GcRequest,
        GcResult as GcResult,
        JobHeartbeatPayload as JobHeartbeatPayload,
        LeaseHeartbeatResult as LeaseHeartbeatResult,
        LogChunk as LogChunk,
        NotFoundError as NotFoundError,
        SubmitJobResult as SubmitJobResult,
        ValidationError as ValidationError,
        error_from_http as error_from_http,
    )
    from .placement import (
        apply_darwin_io_policy as apply_darwin_io_policy,
        set_darwin_pid_bg as set_darwin_pid_bg,
    )
    from .scheduler import (
        AdmissionDecision as AdmissionDecision,
        BoPFAgedSJFPolicy as BoPFAgedSJFPolicy,
        JobScore as JobScore,
        NodeScore as NodeScore,
        SchedulingPolicy as SchedulingPolicy,
        SelectionResult as SelectionResult,
        estimate_queue_etas as estimate_queue_etas,
        find_gpu_pause_preemption_candidates as find_gpu_pause_preemption_candidates,
        find_headroom_cpu_pause_candidates as find_headroom_cpu_pause_candidates,
        resolve_headroom_agx_wait_sec as resolve_headroom_agx_wait_sec,
    )
    from .store import StateStore as StateStore
    from .sync import (
        HttpBundleSyncer as HttpBundleSyncer,
        LocalCwdSyncer as LocalCwdSyncer,
        clonefile_darwin as clonefile_darwin,
        pull_weight_pack as pull_weight_pack,
        push_weight_pack as push_weight_pack,
        set_fd_nocache as set_fd_nocache,
    )
    from .telemetry import DarwinKernelEventMonitor as DarwinKernelEventMonitor

_EXPORTS: dict[str, tuple[str, str]] = {
    # models
    "ACTIVE_JOB_STATES": ("models", "ACTIVE_JOB_STATES"),
    "ANE_WORKLOAD_CLASSES": ("models", "ANE_WORKLOAD_CLASSES"),
    "BurdenState": ("models", "BurdenState"),
    "CPU_WORKLOAD_CLASSES": ("models", "CPU_WORKLOAD_CLASSES"),
    "CoreTier": ("models", "CoreTier"),
    "DEFAULT_HEADROOM_AGX_WAIT_SEC": ("models", "DEFAULT_HEADROOM_AGX_WAIT_SEC"),
    "FAILED_JOB_STATES": ("models", "FAILED_JOB_STATES"),
    "GPU_WORKLOAD_CLASSES": ("models", "GPU_WORKLOAD_CLASSES"),
    "JobReceipt": ("models", "JobReceipt"),
    "JobRecord": ("models", "JobRecord"),
    "JobSpec": ("models", "JobSpec"),
    "JobState": ("models", "JobState"),
    "MEM_WORKLOAD_CLASSES": ("models", "MEM_WORKLOAD_CLASSES"),
    "NON_PAUSABLE_WORKLOAD_CLASSES": ("models", "NON_PAUSABLE_WORKLOAD_CLASSES"),
    "NodeCapabilities": ("models", "NodeCapabilities"),
    "NodeConfig": ("models", "NodeConfig"),
    "NodeRecord": ("models", "NodeRecord"),
    "NodeTelemetry": ("models", "NodeTelemetry"),
    "OwnerConfig": ("models", "OwnerConfig"),
    "PREEMPT_REQUEUE_EXIT_CODE": ("models", "PREEMPT_REQUEUE_EXIT_CODE"),
    "PROFILE_PRESETS": ("models", "PROFILE_PRESETS"),
    "Profile": ("models", "Profile"),
    "QueueConfig": ("models", "QueueConfig"),
    "QuiesceMode": ("models", "QuiesceMode"),
    "RECEIPT_SCHEMA_VERSION": ("models", "RECEIPT_SCHEMA_VERSION"),
    "TERMINAL_JOB_STATES": ("models", "TERMINAL_JOB_STATES"),
    "WorkloadClass": ("models", "WorkloadClass"),
    "apply_profile": ("models", "apply_profile"),
    "assess_launch_and_timing": ("models", "assess_launch_and_timing"),
    "compute_code_fingerprint": ("models", "compute_code_fingerprint"),
    "compute_valid_row61": ("models", "compute_valid_row61"),
    "effective_wall_timeout_sec": ("models", "effective_wall_timeout_sec"),
    "evaluate_midrun_contention": ("models", "evaluate_midrun_contention"),
    "sanitize_log_line": ("models", "sanitize_log_line"),
    "sanitize_owner": ("models", "sanitize_owner"),
    # protocol
    "API_PREFIX": ("protocol", "API_PREFIX"),
    "API_VERSION": ("protocol", "API_VERSION"),
    "AuthError": ("protocol", "AuthError"),
    "ClaimResult": ("protocol", "ClaimResult"),
    "ClusterStatus": ("protocol", "ClusterStatus"),
    "ConflictError": ("protocol", "ConflictError"),
    "CoordinatorClient": ("protocol", "CoordinatorClient"),
    "DEFAULT_COORDINATOR_HOST": ("protocol", "DEFAULT_COORDINATOR_HOST"),
    "DEFAULT_COORDINATOR_PORT": ("protocol", "DEFAULT_COORDINATOR_PORT"),
    "DEFAULT_HEARTBEAT_INTERVAL_SEC": ("protocol", "DEFAULT_HEARTBEAT_INTERVAL_SEC"),
    "DEFAULT_LEASE_TTL_SEC": ("protocol", "DEFAULT_LEASE_TTL_SEC"),
    "FastWorkerError": ("protocol", "FastWorkerError"),
    "FencingAbortError": ("protocol", "FencingAbortError"),
    "GcRequest": ("protocol", "GcRequest"),
    "GcResult": ("protocol", "GcResult"),
    "JobHeartbeatPayload": ("protocol", "JobHeartbeatPayload"),
    "LeaseHeartbeatResult": ("protocol", "LeaseHeartbeatResult"),
    "LogChunk": ("protocol", "LogChunk"),
    "MAX_BUNDLE_BYTES": ("protocol", "MAX_BUNDLE_BYTES"),
    "MAX_LOG_READ_LIMIT": ("protocol", "MAX_LOG_READ_LIMIT"),
    "NotFoundError": ("protocol", "NotFoundError"),
    "ROUTE_GC": ("protocol", "ROUTE_GC"),
    "ROUTE_STATS": ("protocol", "ROUTE_STATS"),
    "SubmitJobResult": ("protocol", "SubmitJobResult"),
    "ValidationError": ("protocol", "ValidationError"),
    "error_from_http": ("protocol", "error_from_http"),
    # scheduler
    "AdmissionDecision": ("scheduler", "AdmissionDecision"),
    "BoPFAgedSJFPolicy": ("scheduler", "BoPFAgedSJFPolicy"),
    "JobScore": ("scheduler", "JobScore"),
    "NodeScore": ("scheduler", "NodeScore"),
    "SchedulingPolicy": ("scheduler", "SchedulingPolicy"),
    "SelectionResult": ("scheduler", "SelectionResult"),
    "estimate_queue_etas": ("scheduler", "estimate_queue_etas"),
    "find_gpu_pause_preemption_candidates": ("scheduler", "find_gpu_pause_preemption_candidates"),
    "find_headroom_cpu_pause_candidates": ("scheduler", "find_headroom_cpu_pause_candidates"),
    "resolve_headroom_agx_wait_sec": ("scheduler", "resolve_headroom_agx_wait_sec"),
    # store
    "StateStore": ("store", "StateStore"),
    # stats
    "classify_stats_sample": ("stats", "classify_stats_sample"),
    "compute_cluster_stats": ("stats", "compute_cluster_stats"),
    "format_stats_text": ("stats", "format_stats_text"),
    "normalize_block_reason": ("stats", "normalize_block_reason"),
    "read_cluster_stats_from_db": ("stats", "read_cluster_stats_from_db"),
    # native Darwin & cooperative GPU pause primitives
    "BonjourAdvertiser": ("discovery", "BonjourAdvertiser"),
    "DEFAULT_BONJOUR_SERVICE_TYPE": ("discovery", "DEFAULT_BONJOUR_SERVICE_TYPE"),
    "DarwinKernelEventMonitor": ("telemetry", "DarwinKernelEventMonitor"),
    "DarwinPowerAssertion": ("executor", "DarwinPowerAssertion"),
    "DiscoveredCoordinator": ("discovery", "DiscoveredCoordinator"),
    "ExecutionReceipt": ("executor", "ExecutionReceipt"),
    "ExecutionSpec": ("executor", "ExecutionSpec"),
    "JobExecutor": ("executor", "JobExecutor"),
    "RunningProcessHandle": ("executor", "RunningProcessHandle"),
    "apply_darwin_io_policy": ("placement", "apply_darwin_io_policy"),
    "clonefile_darwin": ("sync", "clonefile_darwin"),
    "decode_txt_record": ("discovery", "decode_txt_record"),
    "discover_coordinators": ("discovery", "discover_coordinators"),
    "encode_txt_record": ("discovery", "encode_txt_record"),
    "get_mlx_pause_hook_dir": ("_mlx_pause_hook", "get_mlx_pause_hook_dir"),
    "set_darwin_pid_bg": ("placement", "set_darwin_pid_bg"),
    "set_fd_nocache": ("sync", "set_fd_nocache"),
    # coordinator & client (Wave 2A)
    "CoordinatorConfig": ("coordinator", "CoordinatorConfig"),
    "CoordinatorServer": ("coordinator", "CoordinatorServer"),
    "HttpCoordinatorClient": ("client", "HttpCoordinatorClient"),
    "connect_or_autostart": ("client", "connect_or_autostart"),
    # agent (Wave 2B)
    "AgentConfig": ("agent", "AgentConfig"),
    "WorkerAgent": ("agent", "WorkerAgent"),
    # sync & cli (Wave 2C)
    "HttpBundleSyncer": ("sync", "HttpBundleSyncer"),
    "LocalCwdSyncer": ("sync", "LocalCwdSyncer"),
    "main": ("cli", "main"),
    "parse_duration_spec": ("cli", "parse_duration_spec"),
    "pull_weight_pack": ("sync", "pull_weight_pack"),
    "push_weight_pack": ("sync", "push_weight_pack"),
}

__all__ = ["__version__", *sorted(_EXPORTS.keys())]


def __getattr__(name: str) -> object:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    from importlib import import_module

    module = import_module(f".{mod_name}", __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(__all__)
