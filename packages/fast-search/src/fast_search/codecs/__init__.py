"""Compressed vector codecs for `.vpack v3` and standalone search (`OSQ`, `PQ4D`, `GW1B`, `E8`, `L5`, `Packed10`, `Grouped9`)."""

from __future__ import annotations

from .common import (
    DEFAULT_FWHT_SEED,
    VALID_QUERY_CONE_PROJ_MODES,
    VALID_VPACK_V3_CODECS,
    apply_query_cone_scale_cpu,
    compute_query_cone_proj_cpu,
    fwht128x2,
    l2_normalize_f32,
    make_fwht_signs,
    validate_query_cone_proj,
    validate_v3_dim,
)

__all__ = [
    "DEFAULT_FWHT_SEED",
    "VALID_QUERY_CONE_PROJ_MODES",
    "VALID_VPACK_V3_CODECS",
    "apply_query_cone_scale_cpu",
    "compute_query_cone_proj_cpu",
    "fwht128x2",
    "l2_normalize_f32",
    "make_fwht_signs",
    "validate_query_cone_proj",
    "validate_v3_dim",
]
