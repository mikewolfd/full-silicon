"""Generate scratch L5 Metal variants against the exact installed encoder sources."""

from fast_shared import l5_metal as lm
from fast_shared import spill_guard as sg


def replace_once(source, token, replacement):
    if source.count(token) != 1:
        raise ValueError(
            f"Expected one occurrence of {token}, found {source.count(token)}"
        )
    return source.replace(token, replacement)


def order_halves(src):
    # Unwarped R3/4/5 coordinates are a contiguous even-integer progression
    # before adding the half offset. The relaxed optimum is a true lower bound.
    src = replace_once(
        src,
        "for (uint h = 0u; h < 2u; ++h) {",
        """
    float hi = 2.0f*z_hi+1.0f;
    float err0 = v_my - 2.0f*clamp(rint(0.5f*v_my),0.0f,hi);
    float err1 = v_my - 1.0f - 2.0f*clamp(rint(0.5f*(v_my-1.0f)),0.0f,hi);
    float lb0 = simd_sum(err0*err0), lb1 = simd_sum(err1*err1);
    uint first = lb1 < lb0;
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint h = first ^ pass;
        float lb = h ? lb1 : lb0;
        if (pass && lb > simd_min(best_err) + max(0.002f, 0.0002f*lb)) break;
    """,
    )
    # Preserve the production preference for h=0 in distance ties.
    src = src.replace(
        "if (e < best_err)", "if (e < best_err || (e == best_err && h < best_h))"
    )
    return src.replace(
        "if (ea < best_err)", "if (ea < best_err || (ea == best_err && h < best_h))"
    )


def bound_lists(src):
    src = replace_once(
        src,
        "uint picked1 = 0u;",
        """
        float diff_here = fabs(tg_diff[sg][lane]);
        float diff_partner = simd_shuffle_xor(diff_here, 16u);
        float m1 = simd_sum(lane < 16u ? max(diff_here, diff_partner) : 0.0f);
        uint picked1 = 0u;""",
    )
    src = replace_once(
        src,
        "uint vm16 =",
        """
        if (simd_all(base - m1 - bv >= shared_best + eps)) break;
        uint vm16 =""",
    )
    src = replace_once(src, "float dv2[8];", "float dv2[8]; float m2 = 0.0f;")
    src = replace_once(
        src,
        "dv2[i] = minsum_comb",
        "m2 += max(fabs(du[i]), fabs(du[i+8u])); dv2[i] = minsum_comb",
    )
    return replace_once(
        src,
        "uint vm8 =",
        """
        if (simd_all(base - m2 - bv2 >= shared_best + eps)) break;
        uint vm8 =""",
    )


def screen_alphas(src):
    src = replace_once(
        src,
        "for (uint ai = 0u; ai < n_alphas; ++ai) {",
        """
        uint first_ai = 0u, second_ai = 1u;
        float first_error = INFINITY, second_error = INFINITY;
        for (uint trial = 0u; trial < n_alphas + 2u; ++trial) {
            bool screen = trial < n_alphas;
            uint ai = screen ? trial : (trial == n_alphas ? min(first_ai, second_ai) : max(first_ai, second_ai));
    """,
    )
    src = replace_once(src, "l1 < 4u;", "l1 < (screen ? 1u : 4u);")
    src = replace_once(src, "l2 < 2u;", "l2 < (screen ? 1u : 2u);")
    return replace_once(
        src,
        "if (err_v < best_v_err) {",
        """
        if (screen) {
            if (err_v < first_error) {
                second_error = first_error; second_ai = first_ai;
                first_error = err_v; first_ai = ai;
            } else if (err_v < second_error) {
                second_error = err_v; second_ai = ai;
            }
            continue;
        }
        if (err_v < best_v_err) {""",
    )


def stream_flips(src):
    # Iterate candidate bitmasks without the old five dynamically indexed
    # 32-element arrays per lane. Recover each correlation from the FHT.
    pos = src.index("uint fL_idx[32], fR_idx[32];")
    end = src.index("uint cL = q_base16 ^ uint(RM14_MASK16[fL_idx[a]]);", pos)
    src = (
        src[:pos]
        + """
        uint left = 0u, right = 0u;
        #pragma unroll
        for (uint k = 0; k < 16; ++k) {
            left |= uint(FL[k] > cut_L) << (2*k);
            left |= uint(-FL[k] > cut_L) << (2*k+1);
            right |= uint(FR[k] > cut_R) << (2*k);
            right |= uint(-FR[k] > cut_R) << (2*k+1);
        }
        while (left) {
            uint a = ctz(left); left &= left-1;
            float lv = 0.0f;
            #pragma unroll
            for(uint k = 0; k < 16; ++k) if(k == (a>>1)) lv = (a&1) ? -FL[k] : FL[k];
            uint lp = (popcount((a>>1)&lam_Lk)&1u) ^ ((a&1)*lam_L0);
            uint rem = right;
            while (rem) {
                uint b = ctz(rem); rem &= rem-1;
                uint rp = (popcount((b>>1)&lam_Rj)&1u) ^ ((b&1)*lam_R0);
                if ((lp ^ rp) == pi_mq) continue;
                float rv = 0.0f;
                #pragma unroll
                for(uint k = 0; k < 16; ++k) if(k == (b>>1)) rv = (b&1) ? -FR[k] : FR[k];
                if (base - (lv+rv) + d_lo >= shared_best+eps) continue;
        """
        + src[end:]
    )
    return src.replace("RM14_MASK16[fL_idx[a]]", "RM14_MASK16[a]").replace(
        "RM14_MASK16[fR_idx[b]]", "RM14_MASK16[b]"
    )


def capture(mode, bits):
    lm._ENC_KERNELS.clear()
    return sg._capture_kernels(
        lambda: lm._get_l5_fused_enc_kernel(
            encoder_mode=mode,
            box_bits=bits,
            apply_fwht64=True,
            use_subgain=True,
            dual_grid=False,
        )
    )[0]


def generate(variant, bits):
    exact = variant == "exact_bounds"
    rec = capture("accurate" if exact else "fast", bits)
    src = order_halves(rec["source"])
    if exact:
        src = stream_flips(src)
    else:
        src = bound_lists(src)
        if variant == "two_stage":
            src = screen_alphas(src)
    rec["source"] = src
    rec["name"] = "candidate_" + variant + "_r" + str(bits)
    return rec


def compact_temporaries(src):
    """Keep only ranked FHT coefficients live across the candidate search."""
    import re

    # Avoid an indirect lane-private load to recover the two selected parity bits.
    src = re.sub(
        r"(uchar|char) (z0_h|s0_h)\[2\], (z1_h|s1_h)\[2\];", r"uint \2=0, \3=0;", src
    )
    for name, value in (
        ("z0_h", "z0i"),
        ("z1_h", "z1i"),
        ("s0_h", "u0_p"),
        ("s1_h", "u1_p"),
    ):
        if name.startswith("z"):
            src = src.replace(
                f"{name}[h] = {value};", f"{name} |= uint({value}) << (4u*h);"
            )
            for half in ("wh", "win_h"):
                src = src.replace(f"{name}[{half}]", f"(({name} >> (4u*{half})) & 15u)")
        else:
            src = src.replace(
                f"{name}[h] = {value} ? char(1) : char(-1);",
                f"{name} |= uint({value}) << h;",
            )
            for half in ("wh", "win_h"):
                src = src.replace(
                    f"{name}[{half}]", f"((({name} >> {half}) & 1u) ? 1 : -1)"
                )
    # Fourier transforms are shared across ranks. Sort the four surviving
    # coefficients once and discard the remaining coefficients before decoding.
    for width, field, num in ((16, "dv", 4), (8, "dv2", 2)):
        suffix = "" if width == 16 else "2"
        tag = "1" if width == 16 else "2"
        start = src.index(f"uint picked{tag} = 0u;")
        info = src.index(f"uint vm{width} =", start)
        loop = src[src.index("for (uint l", start) :].split("{", 1)[0]
        rank = loop.split()[2]
        # The lower bound and candidate mask must use the selected rank.
        replacement = f"""
        uint order{tag} = 0u;
        float best{tag}[{num}];
        #pragma unroll
        for(uint r=0; r<{num}; ++r) best{tag}[r] = -1.0f;
        #pragma unroll
        for(uint k=0;k<{width};++k) {{
            uint idx = (k<<1) | uint({field}[k]<0.0f);
            float distance = fabs({field}[k]);
            #pragma unroll
            for(uint r=0;r<{num};++r) {{
                if(distance > best{tag}[r]) {{
                    float displaced=best{tag}[r]; best{tag}[r]=distance; distance=displaced;
                    uint prior=(order{tag}>>(r*5))&31;
                    order{tag}=(order{tag}&~(31u<<(r*5)))|(idx<<(r*5)); idx=prior;
                }}
            }}
        }}
        {loop}{{
            uint encoded = (order{tag} >> (5*{rank})) & 31;
            uint bk{suffix} = encoded >> 1;
            uint ba{('0' if width==16 else '2')} = encoded & 1;
            float bv{suffix} = 0.0f;
            #pragma unroll
            for(uint r=0;r<{num};++r) if(r=={rank}) bv{suffix}=best{tag}[r];
            if(simd_all(base-m{tag}-bv{suffix}>=shared_best+eps)) break;
        """
        src = src[:start] + replacement + src[info:]
    return src


def compact_capture(variant, bits):
    from fast_shared import vpack_compressed as vp

    if variant == "vpack":
        vp._build_l5_r4_block_encoder_kernel.cache_clear()
        rec = sg._capture_kernels(lambda: vp._build_l5_r4_block_encoder_kernel(4, 2))[0]
        rec["source"] = order_halves(rec["source"])
        rec["source"] = bound_lists(rec["source"])
    else:
        rec = generate("bounds", bits)
    rec["source"] = compact_temporaries(rec["source"])
    rec["name"] = "compact_" + variant + "_r" + str(bits)
    return rec


def streamed_capture(kind, bits):
    """Reload input differences to lower register pressure for the branch-bounded scan."""
    import re

    rec = compact_capture("vpack" if kind == "vpack_stream" else "compact", bits)
    s = rec["source"]
    start = s.index("float xd[32];")
    end = s.index("float dv[16];", start)
    # Volatile access here prevents the compiler from hoisting all 32 differences
    # across both decoder levels after the full loop unrolls.
    s = (
        s[:start]
        + """
        const volatile threadgroup float *z_diff = tg_diff[sg];
        #define Z_XD(I) (((um >> (I)) & 1u) ? -z_diff[I] : z_diff[I])
        #define Z_DU(I) (Z_XD(I) + (((vm16 >> (I)) & 1u) ? -Z_XD((I)+16u) : Z_XD((I)+16u)))
        #define Z_DU2(I) (Z_DU(I) + (((vm8 >> (I)) & 1u) ? -Z_DU((I)+8u) : Z_DU((I)+8u)))
        """
        + s[end:]
    )
    s = re.sub(r"float du\[16\];.*?float dv2\[8\];", "float dv2[8];", s, flags=re.S)
    s = s.replace("float du2[8];", "").replace("du2[i] = val;", "")
    s = re.sub(r"xd\[([^\]]+)\]", r"Z_XD(\1)", s)
    s = re.sub(r"du2\[([^\]]+)\]", r"Z_DU2(\1)", s)
    s = re.sub(r"du\[([^\]]+)\]", r"Z_DU(\1)", s)
    rec["source"] = s + "\n#undef Z_DU2\n#undef Z_DU\n#undef Z_XD\n"
    # Keep the exhaustive exact error and flip-distance sums as small loops.
    h = rec["header"]
    start = h.index("inline float compute_dmin_tg")
    end = (
        h.index("inline float minsum_comb", start)
        if "inline float minsum_comb" in h[start:]
        else len(h)
    )
    rec["header"] = (
        h[:start]
        + h[start:end].replace("#pragma unroll", "#pragma clang loop unroll(disable)")
        + h[end:]
    )
    rec["name"] = kind + "_r" + str(bits)
    return rec


def narrow_capture(kind):
    """Recompute FHT coefficients on demand; keep only the current rank winner live."""
    rec = streamed_capture(
        "vpack_stream" if kind == "vpack_narrow" else "weight_stream", 4
    )
    src = rec["source"]
    for width, tag, field, coordinate, nr in [
        (16, "1", "dv", "Z_XD", 4),
        (8, "2", "dv2", "Z_DU", 2),
    ]:
        # A balanced reduction over signed inputs has the same butterfly order
        # as the in-place FHT implementation. Volatile TG reads trade ALU for registers.
        leaves = []
        for i in range(width):
            val = f"minsum_comb({coordinate}({i}), {coordinate}({i+width}))"
            leaves.append(f"((popcount(k&{i}u)&1u) ? -{val} : {val})")
        while len(leaves) > 1:
            leaves = [f"({a} + {b})" for a, b in zip(leaves[::2], leaves[1::2])]
        begin = src.index("float " + field + "[")
        end = src.index(f"uint vm{width} =", begin)
        loopvar = f"rank{tag}"
        suffix = "" if width == 16 else "2"
        fold = (
            """
            float diff_here = fabs(tg_diff[sg][lane]);
            float partner = simd_shuffle_xor(diff_here,16u);
            float m1=simd_sum(lane<16u ? max(diff_here,partner) : 0.0f);
            """
            if width == 16
            else """
            float m2=0.0f;
            #pragma clang loop unroll(disable)
            for(uint i=0;i<8;++i) m2+=max(fabs(Z_DU(i)),fabs(Z_DU(i+8u)));
            """
        )
        src = (
            src[:begin]
            + fold
            + f"""
            uint chosen{tag}=0u;
            for(uint {loopvar}=0;{loopvar}<{nr};++{loopvar}) {{
                float bv{suffix}=-1.0f;
                uint bk{suffix}=0u, ba{'0' if width==16 else '2'}=0u;
                #pragma clang loop unroll(disable)
                for(uint k=0;k<{width};++k) {{
                    if (chosen{tag} & (1u<<k)) continue;
                    float cv={leaves[0]};
                    if(fabs(cv)>bv{suffix}) {{
                        bv{suffix}=fabs(cv); bk{suffix}=k; ba{'0' if width==16 else '2'}=uint(cv<0.0f);
                    }}
                }}
                chosen{tag}|=1u<<bk{suffix};
                if(simd_all(base-m{tag}-bv{suffix}>=shared_best+eps)) break;
        """
            + src[end:]
        )
    rec["source"] = src
    rec["name"] = kind
    return rec
