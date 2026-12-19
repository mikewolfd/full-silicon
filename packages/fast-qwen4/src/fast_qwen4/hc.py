"""Qwen4 HyperConnections and zero-centered RMS normalization."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from fast_shared.exact_linear_kernels import (
    multi_row_gemv_exact_bf16,
    multi_row_qmv_exact_bf16,
)
from fast_shared.hw_check import supports_apple10_nax
from fast_shared.kv_quant import SpecBucketedLinearGroup
from fast_shared.mpp_linear import (
    MppBucketedLinearGroup,
    MppPackState,
    MppQuantizedLinear,
    can_dispatch_mpp,
    is_wide_mpp_w8a8_shape,
    resolve_mpp_env_bool,
    wrap_bucketed_group_if_mpp_eligible,
)

# Opt-in Apple10+ NAX wide-N `W8A8` `MPP::matmul2d` gate for the 40 Row-41 Qwen4 survivors
# (30L GDN `in_proj` 2048x12352 + 10L QSA `q_gate+k+v+index_qk_proj` 2048x9856 = +60.05 MB
# under `PACKS_META_ONLY=True`). Strictly default-OFF; excludes narrow `N < 8192`, `M <= 64`,
# `mHC`/`PLE` stems, custom `Xort`/`L5` linears, and `W4A8` (`allow_w4a8=False`).
QWEN4_MPP_W8A8_ENV: str = "FAST_SILICON_QWEN4_MPP_W8A8"
QWEN4_MPP_W8A8_MIN_OUT_FEATURES: int = 8192
QWEN4_MPP_W8A8_MIN_IN_FEATURES: int = 1536
QWEN4_MPP_W8A8_MIN_ELEMENTS: int = 8_000_000
QWEN4_MPP_W8A8_MIN_M: int = 128

_MPP_PACK_DISABLED = object()
_ACTIVE_MPP_PACK_STATE: ContextVar[Any] = ContextVar(
    "_qwen4_active_mpp_pack_state", default=None
)


def _validate_optional_bool(value: Any, *, name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} must be bool or None, got {type(value).__name__}")


def _is_gpu_default_device() -> bool:
    dev = mx.default_device()
    return getattr(dev, "type", dev) == mx.DeviceType.gpu


def resolve_qwen4_mpp_w8a8(
    mpp_w8a8: bool | None = None,
    *,
    apple10_nax: bool | None = None,
    on_gpu: bool | None = None,
) -> bool:
    """Resolve opt-in Apple10+ NAX wide-N `W8A8` MPP packing for Qwen4 (`fs-6gdc` Part C).

    Strictly default-OFF unless explicitly opted in via `mpp_w8a8=True` or
    `FAST_SILICON_QWEN4_MPP_W8A8=1` (explicit `mpp_w8a8=False` overrides the env var;
    unrecognized env values fail closed), not running CPU-only (`FAST_SILICON_CPU_ONLY=1`
    or non-GPU default MLX device), AND the host supports Apple10+ NAX.
    """
    explicit = _validate_optional_bool(mpp_w8a8, name="mpp_w8a8")
    nax_override = _validate_optional_bool(apple10_nax, name="apple10_nax")
    gpu_override = _validate_optional_bool(on_gpu, name="on_gpu")
    if explicit is not None:
        opted_in = explicit
    else:
        opted_in = resolve_mpp_env_bool(QWEN4_MPP_W8A8_ENV) is True
    if not opted_in:
        return False
    if resolve_mpp_env_bool("FAST_SILICON_CPU_ONLY") is True:
        return False
    eff_gpu = _is_gpu_default_device() if gpu_override is None else gpu_override
    if not eff_gpu:
        return False
    if nax_override is not None:
        return nax_override
    return bool(supports_apple10_nax())


def _qwen4_mpp_w8a8_min_m(k: int, n: int, bits: int) -> int | None:
    """Return runtime `M >= 128` threshold strictly for wide-N Q8 (`bits==8`) survivors."""
    if int(bits) != 8:
        return None
    if not is_wide_mpp_w8a8_shape(
        k,
        n,
        min_out_features=QWEN4_MPP_W8A8_MIN_OUT_FEATURES,
        min_in_features=QWEN4_MPP_W8A8_MIN_IN_FEATURES,
        min_elements=QWEN4_MPP_W8A8_MIN_ELEMENTS,
    ):
        return None
    return QWEN4_MPP_W8A8_MIN_M


def _qwen4_mpp_is_eligible(k: int, n: int, bits: int) -> bool:
    return _qwen4_mpp_w8a8_min_m(k, n, bits) is not None


def _qwen4_mpp_qualifies(
    m: int, k: int, n: int, bits: int, state: MppPackState
) -> bool:
    if not state.enabled or not state.allow_w8a8:
        return False
    min_m = _qwen4_mpp_w8a8_min_m(k, n, bits)
    return min_m is not None and int(m) >= min_m


def _new_qwen4_mpp_pack_state(
    *,
    max_pack_bytes: int | None = None,
    min_avail_bytes: int | None = None,
) -> MppPackState:
    return MppPackState(
        apple10_nax=True,
        allow_w8a8=True,
        enabled=True,
        min_m_fn=_qwen4_mpp_w8a8_min_m,
        min_out_features=QWEN4_MPP_W8A8_MIN_OUT_FEATURES,
        max_pack_bytes=max_pack_bytes,
        min_avail_bytes=min_avail_bytes,
    )


def create_qwen4_mpp_pack_state(
    *,
    mpp_w8a8: bool | None = None,
    apple10_nax: bool | None = None,
    on_gpu: bool | None = None,
    max_pack_bytes: int | None = None,
    min_avail_bytes: int | None = None,
) -> MppPackState | None:
    """Create a shared Qwen4 wide-N `W8A8` `MppPackState` when opted in on Apple10+ NAX, else `None`."""
    if not resolve_qwen4_mpp_w8a8(
        mpp_w8a8, apple10_nax=apple10_nax, on_gpu=on_gpu
    ):
        return None
    return _new_qwen4_mpp_pack_state(
        max_pack_bytes=max_pack_bytes,
        min_avail_bytes=min_avail_bytes,
    )


@contextmanager
def qwen4_mpp_pack_scope(
    state: MppPackState | None = None,
    *,
    enabled: bool = True,
):
    """Bind a shared `MppPackState` (or suppress MPP wrapping) across nested `.pack()` calls."""
    if not isinstance(enabled, bool):
        raise ValueError(f"enabled must be bool, got {type(enabled).__name__}")
    active = state if (enabled and state is not None) else _MPP_PACK_DISABLED
    token = _ACTIVE_MPP_PACK_STATE.set(active)
    try:
        yield state if (enabled and state is not None) else None
    finally:
        _ACTIVE_MPP_PACK_STATE.reset(token)


def clear_qwen4_mpp_pack_states(
    model: Any,
    *,
    skip_active_shared: bool = False,
) -> int:
    """Clear all unique `MppPackState` caches attached to `model` and its packed groups."""
    if model is None:
        return 0
    seen: set[int] = set()
    states: list[Any] = []

    def _opt(owner: Any, name: str) -> Any:
        try:
            return getattr(owner, name, None)
        except Exception:
            return None

    def _add(obj: Any, *, require_packed_weights: bool = False) -> None:
        if obj is None:
            return
        oid = id(obj)
        if oid in seen:
            return
        if not callable(_opt(obj, "clear")):
            return
        if require_packed_weights and _opt(obj, "packed_weights") is None:
            return
        seen.add(oid)
        states.append(obj)

    def _scan_packed(owner: Any) -> None:
        if owner is None:
            return
        _add(_opt(owner, "_mpp_state"))
        packed = _opt(owner, "_packed")
        if packed is None:
            return
        groups = packed if isinstance(packed, (tuple, list)) else (packed,)
        for grp in groups:
            if grp is None:
                continue
            _add(_opt(grp, "_mpp_state"))
            _add(_opt(grp, "_state"), require_packed_weights=True)
            buckets = _opt(grp, "buckets")
            if isinstance(buckets, (tuple, list)):
                for bucket in buckets:
                    if bucket is None:
                        continue
                    _add(_opt(bucket, "_mpp_state"))
                    _add(_opt(bucket, "_state"), require_packed_weights=True)

    def _scan_layer(layer: Any) -> None:
        if layer is None:
            return
        _add(_opt(layer, "_mpp_state"))
        for attr in (
            "linear_attn",
            "self_attn",
            "ple",
            "attn_hyper_connection",
            "mlp_hyper_connection",
        ):
            _scan_packed(_opt(layer, attr))
        mlp = _opt(layer, "mlp")
        if mlp is not None:
            _add(_opt(mlp, "_mpp_state"))
            _scan_packed(_opt(mlp, "shared_expert"))

    if isinstance(model, MppPackState):
        _add(model)
    else:
        _scan_packed(model)
        _scan_packed(_opt(model, "hyper_connection_mixer"))
        _scan_layer(model)
        layers = _opt(model, "layers")
        if isinstance(layers, (tuple, list)):
            for layer in layers:
                _scan_layer(layer)
        mtp = _opt(model, "mtp")
        if mtp is not None:
            _add(_opt(mtp, "_mpp_state"))
            _scan_packed(_opt(mtp, "hyper_connection_mixer"))
            _scan_layer(_opt(mtp, "layer"))
            mtp_layers = _opt(mtp, "layers")
            if isinstance(mtp_layers, (tuple, list)):
                for layer in mtp_layers:
                    _scan_layer(layer)

    released = 0
    for st in states:
        if skip_active_shared and _opt(st, "active_shared_xq") is not None:
            continue
        try:
            res = st.clear()
        except Exception:
            continue
        if isinstance(res, int):
            released += res
    return released


class Qwen4RMSNorm(nn.Module):
    def __init__(self, dims: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        if dims <= 0 or (
            group_size is not None and (group_size <= 0 or dims % group_size)
        ):
            raise ValueError("group_size must evenly divide dims")
        self.weight = mx.zeros((dims,), dtype=mx.float32)
        self.group_size = group_size
        self.eps = eps
        self._weight_source = None

    @property
    def scale(self) -> mx.array:
        if self._weight_source is not self.weight:
            # Derived arrays are not checkpoint parameters.
            object.__setattr__(self, "_scale", 1.0 + self.weight.astype(mx.float32))
            object.__setattr__(self, "_weight_source", self.weight)
        return self._scale

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        scale = self.scale
        if self.group_size is None:
            return mx.fast.rms_norm(x, scale, self.eps).astype(dtype)
        return _grouped_rms_norm(x, scale, self.group_size, self.eps)


@mx.compile
def _grouped_rms_norm(x, scale, group_size, eps):
    y = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group_size)
    y = mx.fast.rms_norm(y, None, eps) * scale.reshape(-1, group_size)
    return y.reshape(x.shape).astype(x.dtype)


@mx.compile
def _hc_read(up, normed, streams, hidden_size):
    shape = (*normed.shape[:-1], streams, hidden_size)
    return mx.mean(mx.sigmoid(up).reshape(shape) * normed.reshape(shape), axis=-2)


def _is_standard_linear(linear) -> bool:
    """True for plain MLX `nn.Linear` / `nn.QuantizedLinear` exposing `.weight`."""
    return type(linear) in (nn.Linear, nn.QuantizedLinear) and hasattr(linear, "weight")


def _resolve_pack_mpp_state(
    *,
    mpp_w8a8: bool | None,
    mpp_state: MppPackState | None,
    apple10_nax: bool | None,
    on_gpu: bool | None = None,
) -> tuple[MppPackState | None, bool]:
    explicit = _validate_optional_bool(mpp_w8a8, name="mpp_w8a8")
    nax_override = _validate_optional_bool(apple10_nax, name="apple10_nax")
    gpu_override = _validate_optional_bool(on_gpu, name="on_gpu")
    if explicit is False or nax_override is False or gpu_override is False:
        return None, False
    if mpp_state is not None:
        if not (mpp_state.enabled and mpp_state.allow_w8a8):
            return None, False
        return mpp_state, False
    if explicit is True:
        if not resolve_qwen4_mpp_w8a8(
            True, apple10_nax=nax_override, on_gpu=gpu_override
        ):
            return None, False
        return None, True
    scoped = _ACTIVE_MPP_PACK_STATE.get()
    if scoped is _MPP_PACK_DISABLED:
        return None, False
    if isinstance(scoped, MppPackState):
        if not (scoped.enabled and scoped.allow_w8a8):
            return None, False
        return scoped, False
    if resolve_qwen4_mpp_w8a8(
        None, apple10_nax=nax_override, on_gpu=gpu_override
    ):
        return None, True
    return None, False


def _has_eligible_qwen4_mpp_bucket(group: SpecBucketedLinearGroup) -> bool:
    for b in group.buckets:
        if (
            isinstance(b, nn.QuantizedLinear)
            and getattr(b, "biases", None) is not None
            and int(getattr(b, "bits", 0)) == 8
            and int(getattr(b, "group_size", 0)) == 64
            and str(getattr(b, "mode", "")) == "affine"
            and _qwen4_mpp_is_eligible(
                int(b.scales.shape[-1]) * 64, int(b.weight.shape[0]), 8
            )
        ):
            return True
    return False


def _wrap_group_mpp_w8a8(group: SpecBucketedLinearGroup, state: MppPackState):
    if not (state.enabled and state.allow_w8a8):
        return group
    wrapped = wrap_bucketed_group_if_mpp_eligible(
        group,
        state,
        is_eligible_fn=_qwen4_mpp_is_eligible,
        qualifies_fn=lambda m, k, n, b, _st=state: _qwen4_mpp_qualifies(
            m, k, n, b, _st
        ),
        min_shared_m=QWEN4_MPP_W8A8_MIN_M,
        min_out_features=QWEN4_MPP_W8A8_MIN_OUT_FEATURES,
    )
    has_mpp = isinstance(wrapped, MppBucketedLinearGroup) or any(
        isinstance(b, MppQuantizedLinear) for b in wrapped.buckets
    )
    if has_mpp:
        object.__setattr__(wrapped, "_mpp_state", state)
    return wrapped


def _pack_projections(
    projections,
    *,
    mpp_w8a8: bool | None = None,
    mpp_state: MppPackState | None = None,
    apple10_nax: bool | None = None,
    on_gpu: bool | None = None,
):
    """Use the shared spec-bucketing packer without merging unlike precision or modes."""
    from collections import defaultdict

    eff_mpp_state, lazy_create_mpp = _resolve_pack_mpp_state(
        mpp_w8a8=mpp_w8a8,
        mpp_state=mpp_state,
        apple10_nax=apple10_nax,
        on_gpu=on_gpu,
    )

    groups = defaultdict(list)
    for name, linear in projections:
        if _is_standard_linear(linear):
            if isinstance(linear, nn.QuantizedLinear) and linear.mode != "affine":
                # The shared packer builds affine modules.
                groups[("non_affine_q", name)].append((name, linear))
            else:
                params = linear.parameters()
                groups[
                    ("std", tuple((k, v.dtype) for k, v in sorted(params.items())))
                ].append((name, linear))
        elif isinstance(linear, (nn.Linear, nn.QuantizedLinear)):
            # Preserve custom subclass `__call__` overrides without merging into a plain layer.
            groups[("unfused", name)].append((name, linear))
        else:
            # Group non-affine modules (e.g. XortLinear, Xort3Linear, L5Linear,
            # L5D8Linear, BucketableLinear) by concrete type and bias dtype so
            # SpecBucketedLinearGroup fuses compatible stems without promoting
            # mixed-dtype biases (e.g. bf16 + fp16) to fp32.
            bias_dtype = getattr(getattr(linear, "bias", None), "dtype", None)
            groups[("custom", (type(linear), bias_dtype))].append((name, linear))

    packed = []
    for (kind, _), group in groups.items():
        if kind == "unfused":
            packed.extend(
                SpecBucketedLinearGroup([item], enable_fusion=False) for item in group
            )
        elif kind == "custom":
            try:
                packed.append(SpecBucketedLinearGroup(group))
            except TypeError as exc:
                if "Unsupported linear module for spec-bucketing" not in str(exc):
                    raise
                packed.extend(
                    SpecBucketedLinearGroup([item], enable_fusion=False)
                    for item in group
                )
        elif kind == "std":
            grp = SpecBucketedLinearGroup(group)
            if (eff_mpp_state is not None or lazy_create_mpp) and _has_eligible_qwen4_mpp_bucket(
                grp
            ):
                if eff_mpp_state is None:
                    eff_mpp_state = _new_qwen4_mpp_pack_state()
                grp = _wrap_group_mpp_w8a8(grp, eff_mpp_state)
            packed.append(grp)
        else:
            packed.append(SpecBucketedLinearGroup(group))
    return tuple(packed)


def _pack_into(
    module,
    projections,
    *,
    release_sources,
    sources,
    mpp_w8a8: bool | None = None,
    mpp_state: MppPackState | None = None,
    apple10_nax: bool | None = None,
    on_gpu: bool | None = None,
):
    if all(linear is not None for _, linear in projections):
        eff_mpp_w8a8 = mpp_w8a8
        eff_mpp_state = mpp_state
        # Strictly exclude mHC stems and PLE projections (including subclasses) from the 40 Row-41 wide-N survivors.
        if isinstance(module, Qwen4GatedResidual) or any(
            cls.__name__ == "Qwen4PLELayer" for cls in type(module).__mro__
        ):
            eff_mpp_w8a8 = False
            eff_mpp_state = None
        object.__setattr__(
            module,
            "_packed",
            _pack_projections(
                projections,
                mpp_w8a8=eff_mpp_w8a8,
                mpp_state=eff_mpp_state,
                apple10_nax=apple10_nax,
                on_gpu=on_gpu,
            ),
        )
    if release_sources:
        for owner, name in sources:
            setattr(owner, name, None)


def _linear_rows(linear, x, rows=slice(None)):
    if isinstance(linear, MppQuantizedLinear):
        linear = linear.linear
    if not _is_standard_linear(linear):
        out_features = getattr(linear, "out_features", None)
        all_rows = isinstance(rows, slice) and (
            rows == slice(None)
            or (out_features is not None and rows == slice(0, int(out_features)))
        )
        result = linear(x)
        return result if all_rows else result[..., rows]
    all_rows = rows == slice(None) or rows == slice(0, linear.weight.shape[0])
    if all_rows:
        return linear(x)
    weight = linear.weight[rows]
    if isinstance(linear, nn.QuantizedLinear):
        scales = linear.scales[rows]
        biases = linear.get("biases")
        biases = None if biases is None else biases[rows]
        spec = dict(group_size=linear.group_size, bits=linear.bits, mode=linear.mode)
        result = mx.quantized_matmul(
            x, weight, scales, biases, transpose=True, **spec
        )
    else:
        result = x @ weight.T
    bias = linear.get("bias")
    return result if bias is None else result + bias[rows]


def _exact_linear(linear, x, rows=slice(None)):
    """Project `x` with single-row MLX rounding across `R <= 5` rows without repacking."""
    if isinstance(linear, MppQuantizedLinear):
        linear = linear.linear
    orig_shape = x.shape
    in_dim = int(orig_shape[-1])
    if x.size == in_dim:
        return _linear_rows(linear, x, rows)
    if not _is_standard_linear(linear):
        flat = x.reshape(-1, in_dim)
        if int(flat.shape[0]) == 0:
            return _linear_rows(linear, x, rows)
        pieces = [
            _linear_rows(linear, flat[j : j + 1], rows)
            for j in range(int(flat.shape[0]))
        ]
        return mx.concatenate(pieces, axis=0).reshape(
            *orig_shape[:-1], int(pieces[0].shape[-1])
        )
    x_3d = x.reshape(1, -1, in_dim) if x.ndim != 3 else x
    all_rows = rows == slice(None) or rows == slice(0, linear.weight.shape[0])
    weight = linear.weight if all_rows else linear.weight[rows]
    bias = linear.get("bias")
    if bias is not None and not all_rows:
        bias = bias[rows]
    result = None
    if isinstance(linear, nn.QuantizedLinear):
        if linear.mode == "affine":
            scales = linear.scales if all_rows else linear.scales[rows]
            biases = linear.get("biases")
            if biases is not None:
                if not all_rows:
                    biases = biases[rows]
                result = multi_row_qmv_exact_bf16(
                    x_3d,
                    weight,
                    scales,
                    biases,
                    group_size=linear.group_size,
                    bits=linear.bits,
                )
    else:
        result = multi_row_gemv_exact_bf16(x_3d, weight)
    if result is not None:
        if bias is not None:
            result = result + bias
        return result.reshape(*orig_shape[:-1], int(weight.shape[0]))
    flat = x.reshape(-1, in_dim)
    pieces = [_linear_rows(linear, flat[j : j + 1], rows) for j in range(int(flat.shape[0]))]
    return mx.concatenate(pieces, axis=0).reshape(*orig_shape[:-1], int(weight.shape[0]))


def _project(x, projections, packed, *, exact=False):
    if exact:
        if packed is None:
            return {name: _exact_linear(linear, x) for name, linear in projections}
        out = {}
        for group in packed:
            inner = group.group if isinstance(group, MppBucketedLinearGroup) else group
            out.update(inner(x, project_fn=_exact_linear))
        return out
    if packed is None:
        return {name: _linear_rows(linear, x) for name, linear in projections}
    if x.size == x.shape[-1]:
        return {name: value for group in packed for name, value in group(x).items()}
    # Keep each prefill projection's original reduction shape without retaining
    # the unpacked checkpoint arrays, except when an opted-in wide-N MPP bucket
    # qualifies at runtime (`M >= 128`) and runs as one fused wide GEMM.
    out = {}
    k_dim = int(x.shape[-1])
    m_rows = (int(x.size) // k_dim) if (x.size > 0 and k_dim > 0) else 0
    mpp_dispatch_ok = can_dispatch_mpp(x)
    for group in packed:
        if isinstance(group, MppBucketedLinearGroup):
            if mpp_dispatch_ok and m_rows >= group._min_shared_m and group._state.enabled:
                out.update(group(x))
                continue
            group = group.group
        for bucket, (names, stops) in zip(group.buckets, group._bucket_meta):
            if isinstance(bucket, MppQuantizedLinear):
                if (
                    mpp_dispatch_ok
                    and bucket._mpp_state.enabled
                    and bucket._qualifies_for_m(m_rows)
                ):
                    y = bucket(x)
                    if not stops:
                        out[names[0]] = y
                    else:
                        out.update(zip(names, mx.split(y, stops, axis=-1)))
                    continue
                bucket = bucket.linear
            if not _is_standard_linear(bucket):
                y = bucket(x)
                if not stops:
                    out[names[0]] = y
                else:
                    out.update(zip(names, mx.split(y, stops, axis=-1)))
                continue
            bounds = (0, *stops, bucket.weight.shape[0])
            out.update(
                (name, _linear_rows(bucket, x, slice(lo, hi)))
                for name, lo, hi in zip(names, bounds, bounds[1:])
            )
    return out


@mx.compile
def hc_write(hyper_input: mx.array, branch: mx.array, weights: mx.array) -> mx.array:
    """Write a branch back into the streams using the reference operand dtypes."""
    injection = branch[..., None, :] * weights[..., None]
    return hyper_input + injection.reshape(hyper_input.shape)


class Qwen4GatedResidual(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        eps: float = 1e-6,
        use_combine: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.use_combine = use_combine
        dims = hidden_size * hc_count
        self.hc_norm = Qwen4RMSNorm(dims, group_size=hidden_size, eps=eps)
        self.input_mix_weight_down = nn.Linear(dims, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, dims, bias=False)
        if use_combine:
            self.block_inject_weight = nn.Linear(dims, hc_count, bias=False)
        self._packed = None

    def _projections(self):
        projections = [("down", self.input_mix_weight_down)]
        if self.use_combine:
            projections.append(("inject", self.block_inject_weight))
        return projections

    def pack(self, *, release_sources=False):
        """Call after loading or replacing the checkpoint projections."""
        names = ["input_mix_weight_down"]
        if self.use_combine:
            names.append("block_inject_weight")
        _pack_into(
            self,
            self._projections(),
            release_sources=release_sources,
            sources=[(self, name) for name in names],
            mpp_w8a8=False,
        )
        return self

    fuse = pack

    def mix_from_normed(self, normed: mx.array, *, exact: bool = False):
        from . import _decode_kernels as b1

        projected = _project(normed, self._projections(), self._packed, exact=exact)
        up_in = nn.silu(projected["down"] / self.hc_count)
        up = (
            _exact_linear(self.input_mix_weight_up, up_in)
            if exact
            else self.input_mix_weight_up(up_in)
        )
        if (
            self.hc_count == 4
            and self.hidden_size == 2048
            and up.dtype == mx.bfloat16
            and normed.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            mixed = b1.hc_read_prefill(up, normed)
        else:
            mixed = _hc_read(up, normed, self.hc_count, self.hidden_size)
        if not self.use_combine:
            return mixed
        return mixed, 2 * mx.sigmoid(projected["inject"] / self.hc_count)

    def __call__(self, hyper_input: mx.array, *, exact: bool = False):
        normed = self.hc_norm(hyper_input)
        projected = _project(normed, self._projections(), self._packed, exact=exact)
        up_in = nn.silu(projected["down"] / self.hc_count)
        up = (
            _exact_linear(self.input_mix_weight_up, up_in)
            if exact
            else self.input_mix_weight_up(up_in)
        )
        mixed = _hc_read(up, normed, self.hc_count, self.hidden_size)
        if not self.use_combine:
            return mixed
        return mixed, hyper_input, 2 * mx.sigmoid(projected["inject"] / self.hc_count)
