"""Keep MLX's normalization and winning-code metadata reductions around one fused code search."""

from functools import lru_cache
from fast_exact import encode_with_kernel, _finish_source


import mlx.core as mx

from candidates import encoder_source
from vectorized_fma import encode as reference_reductions


def source(dim):
    k = encoder_source(dim)
    s = k["source"]
    s = (
        s[: s.index("    float norm2 = ")]
        + "    float norm2 = norms[doc];\n"
        + s[s.index("    uint best_codes") :]
    )
    s = s.replace("(src[base+b*8+k]/rms)", "xn[base+b*8+k]")
    s = s.replace(
        "bool hi=d1<d0;",
        "if (abs(d1-d0)<5e-6f*(1.f+d1+d0)) trial_tie=true; bool hi=d1<d0;",
    )
    s = s.replace(
        "float dot=0, ynorm=0;", "float dot=0, ynorm=0; bool trial_tie=false;"
    )
    s = s.replace(
        "dot=simd_sum(dot);",
        "trial_tie=simd_any(trial_tie); any_tie|=trial_tie; dot=simd_sum(dot);",
    )
    s = s.replace(
        "float best_err = INFINITY, best_scale = 0;",
        "float best_err = INFINITY, best_scale = 0; bool uncertain=false, any_tie=false;",
    )
    s = s.replace(
        "if (err < best_err) {",
        """
        if (a>0 && err < best_err - 4e-6f*max(norm2,1e-30f)) uncertain=trial_tie;
        if (a==0) uncertain=trial_tie;
        if (a>0 && abs(err-best_err) <= 4e-6f*max(norm2,1e-30f)) {
            bool different=false;
            for(uint i=0;i<ITERS;++i) different |= trial[i]!=best_codes[i];
            uncertain |= simd_any(different) || trial_tie;
        }
        if (err < best_err) {""",
    )
    return _finish_source(dim, k, s, flag="uncertain || any_tie")


@lru_cache(None)
def kernel(d):
    return mx.fast.metal_kernel(**source(d))


def encode(
    arr, *, resolved_rows=None, symmetric=True, alpha_grid=(0.85, 0.95, 1.05, 1.15)
):
    return encode_with_kernel(
        kernel,
        reference_reductions,
        arr,
        resolved_rows=resolved_rows,
        symmetric=symmetric,
        alpha_grid=alpha_grid,
    )
