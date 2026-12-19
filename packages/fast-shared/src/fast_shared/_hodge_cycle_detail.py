"""Internal pure-stdlib Tarjan LCA localizer and [U2] inequality refiner for hodge_cycle_verifier.

Loaded lazily on rounded/disconnected/faulty graphs or `refine_suspects_with_inequalities`
so bare `import hodge_cycle_verifier` stays < 5 ms even under cold `python -B`.
Zero heavy imports (`math` + `itemgetter` only).
"""

from __future__ import annotations

import math

try:
    from _operator import itemgetter as _itemgetter
except ImportError:  # pragma: no cover
    from operator import itemgetter as _itemgetter

if __package__:
    from . import hodge_cycle_verifier as _hcv
else:
    import hodge_cycle_verifier as _hcv  # type: ignore[no-redef]

_IG0 = _itemgetter(0)
_LOG, _LOG1P, _EXP, _EXPM1, _ISFINITE, _FSUM = math.log, math.log1p, math.exp, math.expm1, math.isfinite, math.fsum
# 4 * unit-roundoff (2^-51): bounds cumulative float64 rounding in depth * tabs / depth * ttol.
_U4 = 4.440892098500626e-16
_MASK64 = (1 << 64) - 1


def parse_edges_slow(raw: list[object], mode: str, dt: float, tol_mode: str) -> tuple[list[object], list[object], list[float], list[float], list[str | None]]:
    m = len(raw)
    us_f: list[object] = [None] * m
    vs_f: list[object] = [None] * m
    ys_f, ts_f = [0.0] * m, [0.0] * m
    ls_f: list[str | None] = [None] * m
    is_lr = mode == "log_ratio"
    ce_cls = _hcv.CycleEdge
    for i, it in enumerate(raw):
        ti = type(it)
        if ti is ce_cls:
            u, v, wr, tr, lb = it.u, it.v, it.value, it.tol, it.label  # type: ignore[union-attr]
        elif ti is tuple or (hasattr(it, "__len__") and not isinstance(it, (str, bytes, bytearray, dict, set))):
            s = it if ti is tuple else list(it)  # type: ignore[call-overload]
            n = len(s)  # type: ignore[arg-type]
            if n not in (3, 4, 5):
                raise ValueError(f"edges[{i}] must have length 3..5, got {n}.")
            u, v, wr = s[0], s[1], s[2]  # type: ignore[index]
            tr = s[3] if n >= 4 else None  # type: ignore[index]
            lb = s[4] if n == 5 else None  # type: ignore[index]
        else:
            raise ValueError(f"edges[{i}] must be CycleEdge or 3..5-tuple, got {ti.__name__}.")
        us_f[i], vs_f[i] = _hcv._val_vertex(u, f"edges[{i}].u"), _hcv._val_vertex(v, f"edges[{i}].v")
        wf_i = _hcv._val_pos(wr, f"edges[{i}].ratio") if is_lr else _hcv._val_finite(wr, f"edges[{i}].value")
        tf_i = dt if tr is None else _hcv._val_nonneg(tr, f"edges[{i}].tol")
        if is_lr:
            if tol_mode == "relative":
                if tf_i >= 1.0:
                    raise ValueError(f"edges[{i}].tol must be < 1.0 in relative mode, got {tf_i!r}.")
                ts_f[i] = -_LOG1P(-tf_i) if tf_i > 0.0 else 0.0
            elif tol_mode == "absolute":
                if tf_i >= wf_i:
                    raise ValueError(f"edges[{i}].tol ({tf_i}) must be < ratio ({wf_i}) in absolute mode.")
                ts_f[i] = -_LOG1P(-tf_i / wf_i) if tf_i > 0.0 else 0.0
            else:
                ts_f[i] = tf_i
            ys_f[i] = _LOG(wf_i)
        else:
            ys_f[i], ts_f[i] = wf_i, tf_i
        ls_f[i] = None if lb is None else str(lb)
    return us_f, vs_f, ys_f, ts_f, ls_f


def _safe_expm1(x: float) -> float:
    return 0.0 if x <= 0.0 else (math.inf if x > 709.0 else _EXPM1(x))


def find_best_delta_mode(
    act_deltas: list[tuple[float, float, int, int]],
    rem_curls: list[float],
    rtol: float,
    cyc_scales: list[float],
) -> tuple[int, float, float]:
    """Exact O(k log k) 1D interval-stabbing sweep maximizing fixed cycles, then L1 reduction."""
    k = len(act_deltas)
    if k == 0:
        return 0, 0.0, 0.0
    if k == 1:
        d0, _, ci0, _ = act_deltas[0]
        return 1, d0, abs(rem_curls[ci0])

    events: list[tuple[float, int]] = []
    ds: list[float] = []
    for dj, tj, cij, _ in act_deltas:
        ds.append(dj)
        cj = tj + rtol * cyc_scales[cij]
        if rtol < 1.0:
            lo = (dj - cj) / (1.0 + rtol) if dj >= cj else (dj - cj) / (1.0 - rtol)
            hi = (dj + cj) / (1.0 + rtol) if dj <= -cj else (dj + cj) / (1.0 - rtol)
        else:
            lo = (dj - cj) / (1.0 + rtol) if dj >= cj else -math.inf
            hi = (dj + cj) / (1.0 + rtol) if dj <= -cj else math.inf
        events.append((lo, -1))
        events.append((hi, 1))
    events.sort()

    cur = max_c = 0
    plateaus: list[tuple[float, float]] = []
    open_l, in_max = 0.0, False
    for pos, ev in events:
        if ev == -1:
            cur += 1
            if cur > max_c:
                max_c, plateaus, open_l, in_max = cur, [], pos, True
            elif cur == max_c:
                open_l, in_max = pos, True
        else:
            if in_max:
                plateaus.append((open_l, pos))
                in_max = False
            cur -= 1

    ds.sort()
    pref = [0.0] * (k + 1)
    acc = tot_abs = 0.0
    for i, x in enumerate(ds):
        acc += x
        pref[i + 1] = acc
        tot_abs += abs(x)
    med = ds[k // 2]

    best_d, best_lr, best_est, ptr = med, (med, med), -math.inf, 0
    for lp, hp in plateaus:
        do = lp if med < lp else (hp if med > hp else med)
        if not _ISFINITE(do):
            do = med
        while ptr < k and ds[ptr] <= do:
            ptr += 1
        est = tot_abs - ((ptr * do - pref[ptr]) + ((acc - pref[ptr]) - (k - ptr) * do))
        if est > best_est:
            best_est, best_d, best_lr = est, do, (lp, hp)

    cands = [best_d]
    lb, hb = best_lr
    if _ISFINITE(lb) and _ISFINITE(hb) and lb < hb and 0.5 * (lb + hb) != best_d:
        cands.append(0.5 * (lb + hb))
    win_f, win_d, win_r = -1, best_d, -math.inf
    for dc in cands:
        fx, rd, ad = 0, 0.0, abs(dc)
        for _, tj, cij, sj in act_deltas:
            old_r = abs(rem_curls[cij])
            new_r = abs(rem_curls[cij] - sj * dc)
            if new_r <= tj + rtol * (cyc_scales[cij] + ad):
                fx += 1
            rd += old_r - new_r
        if fx > win_f or (fx == win_f and rd > win_r):
            win_f, win_d, win_r = fx, dc, rd
    return win_f, win_d, win_r


def _tarjan_lcas(roots: list[int], children: list[list[int]], par: list[int], chords: list[tuple[int, int, int]]) -> list[int]:
    """Single-pass iterative O(|V|+|E|) Tarjan offline LCA (leaf short-circuit + direct uf[u]=par[u])."""
    n = len(par)
    q_at: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for qi, (_, ui, vi) in enumerate(chords):
        q_at[ui].append((vi, qi))
        q_at[vi].append((ui, qi))
    uf = list(range(n))
    done = [False] * n
    lcas = [-1] * len(chords)
    for root in roots:
        st = [root]
        pop, app, ext = st.pop, st.append, st.extend
        while st:
            u = pop()
            if u >= 0:
                ch = children[u]
                if ch:
                    app(~u)
                    ext(ch)
                    continue
            else:
                u = ~u
            done[u] = True
            qu = q_at[u]
            if qu:
                for w, qi in qu:
                    if done[w]:
                        x = w
                        while uf[x] != x:
                            uf[x] = uf[uf[x]]
                            x = uf[x]
                        lcas[qi] = x
            pu = par[u]
            if pu != -1:
                uf[u] = pu
    return lcas


def tarjan_verify_and_localize(
    u_l: list[object], v_l: list[object], y_l: list[float], t_l: list[float],
    lbl_l: list[str | None], mode: str, rtol: float, max_suspects: int, dt: float, tol_mode: str,
) -> _hcv.CycleVerificationResult:
    """Unified O(|V|+|E|) spanning-forest + single-pass Tarjan LCA verifier & localizer."""
    m = len(y_l)
    nodes = dict.fromkeys(u_l)
    nodes.update(dict.fromkeys(v_l))
    nn = len(nodes)
    nid = dict(zip(nodes, range(nn)))
    u_ids = list(map(nid.__getitem__, u_l))
    v_ids = list(map(nid.__getitem__, v_l))

    # 2-tuple adjacency `(neighbor, encoded_edge)`: `enc >= 0` is forward (+1), `enc < 0` is reverse (-1, edge=~enc)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(nn)]
    self_loops: list[int] = []
    sl_app = self_loops.append
    for ei in range(m):
        ui = u_ids[ei]
        vi = v_ids[ei]
        if ui == vi:
            sl_app(ei)
        else:
            adj[ui].append((vi, ei))
            adj[vi].append((ui, ~ei))
    deg = list(map(len, adj))

    # par[v] == -2 means unvisited, -1 means root; par_enc[v] encodes edge+sign (>=0: +1, <0: ~ei, -1)
    par, par_enc, dep = [-2] * nn, [0] * nn, [0] * nn
    children: list[list[int]] = [[] for _ in range(nn)]
    pot, ttol, tabs = [0.0] * nn, [0.0] * nn, [0.0] * nn
    is_tree = [False] * m
    roots: list[int] = []
    bfs: list[int] = []
    b_app = bfs.append

    for root in sorted(range(nn), key=deg.__getitem__, reverse=True):
        if par[root] != -2:
            continue
        roots.append(root)
        par[root] = -1
        idx = len(bfs)
        b_app(root)
        while idx < len(bfs):
            u = bfs[idx]
            idx += 1
            pu, tu, au, du = pot[u], ttol[u], tabs[u], dep[u] + 1
            ch_app = children[u].append
            for v, enc in adj[u]:
                if par[v] == -2:
                    if enc >= 0:
                        ei = enc
                        yv = y_l[ei]
                        pot[v] = pu + yv
                    else:
                        ei = ~enc
                        yv = y_l[ei]
                        pot[v] = pu - yv
                    is_tree[ei] = True
                    par[v] = u
                    par_enc[v] = enc
                    dep[v] = du
                    ch_app(v)
                    ttol[v] = tu + t_l[ei]
                    tabs[v] = au + (yv if yv >= 0.0 else -yv)
                    b_app(v)

    nc, nfc = len(roots), m - nn + len(roots)
    chords = [(ei, u_ids[ei], v_ids[ei]) for ei in range(m) if not is_tree[ei] and u_ids[ei] != v_ids[ei]]

    viol_recs: list[tuple[int, tuple[int, ...], list[tuple[int, int]], float, float, float, float]] = []
    clean_self: list[tuple[int, int, int, int]] = []
    max_c = max_exc = 0.0
    u4 = _U4

    for ei in self_loops:
        y, tol = y_l[ei], t_l[ei]
        ac = abs(y)
        if ac > max_c:
            max_c = ac
        bnd = tol + rtol * ac
        if ac > bnd:
            ex = ac - bnd
            if ex > max_exc:
                max_exc = ex
            viol_recs.append((ei, (ei,), [(ei, 1)], y, tol, ac, ex))
        else:
            clean_self.append((ei, u_ids[ei], v_ids[ei], u_ids[ei]))

    # Only run own-tol skip-Tarjan check when disconnected (connected graphs already tried _fast_clean_pass)
    if nc > 1 and not viol_recs:
        all_own_clean = True
        tmp_max = max_c
        for ei, ui, vi in chords:
            y, tol = y_l[ei], t_l[ei]
            ay = y if y >= 0.0 else -y
            ac = abs((pot[ui] - pot[vi]) + y)
            cer = u4 * ((dep[ui] + 1) * tabs[ui] + (dep[vi] + 1) * tabs[vi] + ay)
            if (ac + cer) * 0.0 != 0.0 or not (ac + cer <= tol + rtol * ay):
                all_own_clean = False
                break
            if ac > tmp_max:
                tmp_max = ac
        if all_own_clean:
            return _hcv.CycleVerificationResult(True, mode, nn, m, nc, nfc, 0, tmp_max, 0.0, (), (), (), False, dt, tol_mode)

    # Single O(|V|+|E|) Tarjan LCA pass for ALL chords (reused directly by diff_clean if any fault exists!)
    clean_lca = clean_self
    if chords:
        lcas = _tarjan_lcas(roots, children, par, chords)
        for qi, (ei, ui, vi) in enumerate(chords):
            a = lcas[qi]
            y, tol = y_l[ei], t_l[ei]
            ay = y if y >= 0.0 else -y
            c = (pot[ui] - pot[vi]) + y
            ac = c if c >= 0.0 else -c
            du, dv = dep[ui] + 1, dep[vi] + 1
            au, av = tabs[ui], tabs[vi]
            cer = u4 * (du * au + dv * av + ay)
            if (ac + cer) * 0.0 == 0.0:
                if ac + cer <= tol + rtol * ay:
                    if ac > max_c:
                        max_c = ac
                    clean_lca.append((ei, ui, vi, a))
                    continue
                da = dep[a] + 1
                aa = tabs[a]
                tu, tv, ta = ttol[ui], ttol[vi], ttol[a]
                lt = tol + (tu + tv - 2.0 * ta)
                lte = u4 * (du * tu + dv * tv + 2.0 * da * ta + tol)
                ls = ay + (au + av - 2.0 * aa)
                lse = u4 * (du * au + dv * av + 2.0 * da * aa + ay)
                if (lt + lte + ls + lse) * 0.0 == 0.0 and ac + cer <= (lt - lte) + rtol * (ls - lse if ls > lse else 0.0):
                    if ac > max_c:
                        max_c = ac
                    clean_lca.append((ei, ui, vi, a))
                    continue
            terms, tols_c, abs_c, signed = [y], [tol], [ay], [(ei, 1)]
            for start, sm in ((ui, 1), (vi, -1)):
                x = start
                while x != a:
                    enc = par_enc[x]
                    if enc >= 0:
                        pe, ps = enc, sm
                    else:
                        pe, ps = ~enc, -sm
                    yp = y_l[pe]
                    terms.append(yp if ps == 1 else -yp)
                    tols_c.append(t_l[pe])
                    abs_c.append(abs(yp))
                    signed.append((pe, ps))
                    x = par[x]
            try:
                ec, et, es = _FSUM(terms), _FSUM(tols_c), _FSUM(abs_c)
            except OverflowError as exc:
                raise ValueError("Cycle weight accumulation overflowed float64 range.") from exc
            ace = abs(ec)
            if ace > max_c:
                max_c = ace
            bnd = et + rtol * es
            if not (ace <= bnd):
                ex = ace - bnd
                if ex > max_exc:
                    max_exc = ex
                viol_recs.append((ei, tuple(idx for idx, _ in signed), signed, ec, et, es, ex))
            else:
                clean_lca.append((ei, ui, vi, a))

    if not viol_recs:
        return _hcv.CycleVerificationResult(True, mode, nn, m, nc, nfc, 0, max_c, 0.0, (), (), (), False, dt, tol_mode)

    # Exact O(|V|+|E|) tree-difference clean-cycle count + 64-bit XOR clean-cycle set signature
    diff_c, diff_h = [0] * nn, [0] * nn
    clean_cnt, clean_h = [0] * m, [0] * m
    h_state = 0
    for ei, ui, vi, a in clean_lca:
        h_state = (h_state + 0x9E3779B97F4A7C15) & _MASK64
        h = ((h_state ^ (h_state >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        h ^= h >> 31
        clean_cnt[ei], clean_h[ei] = 1, h
        if ui != vi:
            diff_c[ui] += 1
            diff_c[vi] += 1
            diff_c[a] -= 2
            diff_h[ui] ^= h
            diff_h[vi] ^= h
    for u in reversed(bfs):
        pu = par[u]
        if pu != -1:
            enc = par_enc[u]
            pe = enc if enc >= 0 else ~enc
            ch_u, hh_u = diff_c[u], diff_h[u]
            clean_cnt[pe], clean_h[pe] = ch_u, hh_u
            diff_c[pu] += ch_u
            diff_h[pu] ^= hh_u

    v_objs: list[_hcv.ViolatedCycle] = []
    curls, ctols, cscales = [], [], []
    e2v: dict[int, list[tuple[int, int]]] = {}
    for ci, (cei, etup, sedges, curl, ctol, csc, exc_v) in enumerate(viol_recs):
        v_objs.append(_hcv.ViolatedCycle(cei, etup, curl, ctol, exc_v, lbl_l[cei]))
        curls.append(curl)
        ctols.append(ctol)
        cscales.append(csc)
        for ei, sg in sedges:
            e2v.setdefault(ei, []).append((ci, sg))

    init_st: dict[int, tuple[int, float, float, int, int]] = {}
    groups: dict[tuple[tuple[int, ...], int, int], list[int]] = {}
    for ei, cycs in e2v.items():
        ad = [(sg * curls[ci], ctols[ci], ci, sg) for ci, sg in cycs]
        fx, dc, rr = find_best_delta_mode(ad, curls, rtol, cscales)
        cc = clean_cnt[ei]
        init_st[ei] = (fx, dc, rr, cc, fx - cc)
        groups.setdefault((tuple(ci for ci, _ in cycs), cc, clean_h[ei]), []).append(ei)

    r_cls = []
    for (vtup, cc, _), eids in groups.items():
        eids.sort()
        et = tuple(eids)
        rfx = max(init_st[ei][0] for ei in et)
        rrr = max(init_st[ei][2] for ei in et)
        obj = _hcv.AmbiguityClass(et, tuple(lbl_l[ei] for ei in et), vtup, rfx, cc, rfx - cc, tuple(init_st[ei][1] for ei in et), rrr)
        r_cls.append(((*obj.rank_key(), -len(vtup), et[0]), obj))
    r_cls.sort(key=_IG0)
    ambig = tuple(x[1] for x in r_cls)
    uniq = bool(ambig) and len(ambig[0].edge_indices) == 1 and (len(ambig) == 1 or ambig[0].rank_key() < ambig[1].rank_key())

    suspects: list[_hcv.SuspectEdge] = []
    if max_suspects > 0:
        rem, act, used = list(curls), [True] * len(curls), set()
        for step in range(min(max_suspects, len(e2v))):
            if not any(act):
                break
            bkey, bei, bdel, bnet, bvc = None, -1, 0.0, 0, 0
            for ei, cycs in e2v.items():
                if ei in used:
                    continue
                if step == 0:
                    fx, dc, rr, cc, net = init_st[ei]
                else:
                    ad = [(sg * rem[ci], ctols[ci], ci, sg) for ci, sg in cycs if act[ci]]
                    if not ad:
                        continue
                    fx, dc, rr = find_best_delta_mode(ad, rem, rtol, cscales)
                    cc, net = clean_cnt[ei], fx - clean_cnt[ei]
                k = (net, -cc, fx, round(rr, 9), -ei)
                if bkey is None or k > bkey:
                    bkey, bei, bdel, bnet, bvc = k, ei, dc, net, len(cycs)
            if bei < 0:
                break
            used.add(bei)
            suspects.append(_hcv.SuspectEdge(bei, u_l[bei], v_l[bei], lbl_l[bei], bdel, bnet, bvc, clean_cnt[bei]))
            ab = abs(bdel)
            for ci, sg in e2v[bei]:
                rem[ci] -= sg * bdel
                act[ci] = abs(rem[ci]) > ctols[ci] + rtol * (cscales[ci] + ab)

    return _hcv.CycleVerificationResult(False, mode, nn, m, nc, nfc, len(v_objs), max_c, max_exc, tuple(v_objs), tuple(suspects), ambig, uniq, dt, tol_mode)


def _resolve_ref(ref: object, m: int, lmap: dict[str, int], amb: set[str], name: str) -> int:
    if type(ref) is int:
        if 0 <= ref < m:
            return ref
        raise ValueError(f"{name} edge index {ref} out of range [0, {m}).")
    if isinstance(ref, str):
        if ref in amb:
            raise ValueError(f"{name} label {ref!r} is ambiguous.")
        idx = lmap.get(ref)
        if idx is None:
            raise ValueError(f"{name} label {ref!r} not found.")
        return idx
    if not _hcv._is_bool(ref) and isinstance(ref, int) and 0 <= int(ref) < m:
        return int(ref)
    raise ValueError(f"{name} must be int edge index or unique str label, got {ref!r}.")


def _check_node_ineqs(u_l: list[object], v_l: list[object], vals: list[float], mode: str, nineqs: list[tuple[object, object, float | None, float | None, float]], slack: float, rtol: float) -> int:
    adj: dict[object, list[tuple[object, float]]] = {}
    for u, v, rv in zip(u_l, v_l, vals):
        if u == v:
            continue
        if mode == "log_ratio":
            if rv <= 0.0 or not _ISFINITE(rv):
                return len(nineqs)
            w = _LOG(rv)
        else:
            if not _ISFINITE(rv):
                return len(nineqs)
            w = rv
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, -w))
    comp: dict[object, int] = {}
    par: dict[object, object] = {}
    pw: dict[object, float] = {}
    dep: dict[object, int] = {}
    cid = 0
    for root in adj:
        if root in comp:
            continue
        cid += 1
        comp[root], par[root], pw[root], dep[root] = cid, None, 0.0, 0
        q = [root]
        for u in q:
            du = dep[u] + 1
            for v, w in adj[u]:
                if v not in comp:
                    comp[v], par[v], pw[v], dep[v] = cid, u, w, du
                    q.append(v)
    viols = 0
    for u, v, lo, hi, nt in nineqs:
        cu, cv = comp.get(u), comp.get(v)
        if cu is None or cv is None or cu != cv:
            continue
        a, b = u, v
        da, db = dep[a], dep[b]
        terms, aterms = [], []
        while da > db:
            w = pw[a]; terms.append(-w); aterms.append(abs(w)); a = par[a]; da -= 1
        while db > da:
            w = pw[b]; terms.append(w); aterms.append(abs(w)); b = par[b]; db -= 1
        while a != b:
            wa, wb = pw[a], pw[b]
            terms.append(-wa); terms.append(wb); aterms.append(abs(wa)); aterms.append(abs(wb))
            a, b = par[a], par[b]
        try:
            diff, pscale = _FSUM(terms), _FSUM(aterms)
        except OverflowError:
            viols += 1; continue
        if mode == "log_ratio":
            val = math.inf if diff > 709.0 else (0.0 if diff < -745.0 else _EXP(diff))
            if not _ISFINITE(val):
                viols += 1; continue
            margin = nt + (val * _safe_expm1(slack) if val > 0.0 else 0.0) + rtol * val
        else:
            val, margin = diff, nt + slack + rtol * pscale
        if margin != math.inf and (not _ISFINITE(margin) or (lo is not None and not (val >= lo - margin)) or (hi is not None and not (val <= hi + margin))):
            viols += 1
    return viols


def refine_inconsistent(
    result: _hcv.CycleVerificationResult, edges: object, edge_bounds: object,
    dlo: float | None, dhi: float | None, inequalities: object, node_inequalities: object,
    ci: int, tov: float | None, rt: float, prefer_direct_violators: bool, include_tied_top_classes: bool,
) -> _hcv.InequalityRefinementResult:
    if not result.ambiguity_classes:
        return _hcv.InequalityRefinementResult(False, False, ci, (), (), (), (), (), False, {}, {})
    if ci >= len(result.ambiguity_classes):
        raise ValueError(f"class_index ({ci}) out of range.")

    t_classes = [c for c in result.ambiguity_classes if c.rank_key() == result.ambiguity_classes[0].rank_key()] if (ci == 0 and include_tied_top_classes) else [result.ambiguity_classes[ci]]
    cands: list[tuple[int, float, float]] = []
    seen: set[int] = set()
    for tc in t_classes:
        mct = max((result.violated_cycles[k].tolerance for k in tc.violated_cycle_indices), default=0.0)
        for ei, dlt in zip(tc.edge_indices, tc.estimated_deltas):
            if ei not in seen:
                seen.add(ei); cands.append((ei, dlt, mct))
    cands.sort(key=_IG0)
    orig = tuple(x[0] for x in cands)

    u_l, v_l, vals, rtols, lopt = _hcv._parse_edges(edges, "additive", result.default_tol, "additive")
    m = len(vals)
    if m != result.n_edges:
        raise ValueError(f"edges length ({m}) != result.n_edges ({result.n_edges}).")
    lbl_l = lopt if lopt is not None else [None] * m
    if result.mode == "log_ratio":
        for i, val in enumerate(vals):
            if val <= 0.0:
                raise ValueError(f"edges[{i}].ratio must be > 0 in log_ratio mode.")
    ntols = [
        rtols[i] if (result.mode != "log_ratio" or result.tol_mode == "absolute")
        else (vals[i] * rtols[i] if result.tol_mode == "relative" else vals[i] * _safe_expm1(rtols[i]))
        for i in range(m)
    ]

    lmap: dict[str, int] = {}
    amb: set[str] = set()
    for ei, lb in enumerate(lbl_l):
        if lb is not None:
            if lb in lmap:
                amb.add(lb)
            else:
                lmap[lb] = ei

    bmap: dict[int, tuple[float | None, float | None, float]] = {}
    if dlo is not None or dhi is not None:
        for ei in range(m):
            bmap[ei] = (dlo, dhi, tov if tov is not None else ntols[ei])
    exp_seen: set[int] = set()
    if edge_bounds is not None:
        entries: list[tuple[int, float | None, float | None, float]] = []
        if isinstance(edge_bounds, dict):
            for ref, pair in edge_bounds.items():
                ei = _resolve_ref(ref, m, lmap, amb, "edge_bounds")
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(f"edge_bounds[{ref!r}] must be a 2-tuple.")
                lo, hi = _hcv._val_bounds(pair[0], pair[1], f"edge_bounds[{ref!r}]")
                entries.append((ei, lo, hi, tov if tov is not None else ntols[ei]))
        elif not isinstance(edge_bounds, (str, bytes, bytearray)):
            for bi, it in enumerate(edge_bounds):  # type: ignore[union-attr]
                if isinstance(it, _hcv.EdgeBound):
                    ei = _resolve_ref(it.edge, m, lmap, amb, f"edge_bounds[{bi}]")
                    lo, hi = _hcv._val_bounds(it.min_value, it.max_value, f"edge_bounds[{bi}]")
                    bt = _hcv._val_nonneg(it.tol, f"edge_bounds[{bi}].tol") if it.tol is not None else (tov if tov is not None else ntols[ei])
                elif isinstance(it, (tuple, list)) and len(it) in (3, 4):
                    ei = _resolve_ref(it[0], m, lmap, amb, f"edge_bounds[{bi}]")
                    lo, hi = _hcv._val_bounds(it[1], it[2], f"edge_bounds[{bi}]")
                    bt = _hcv._val_nonneg(it[3], f"edge_bounds[{bi}][3]") if len(it) == 4 and it[3] is not None else (tov if tov is not None else ntols[ei])
                else:
                    raise ValueError(f"edge_bounds[{bi}] must be EdgeBound or 3..4-tuple.")
                entries.append((ei, lo, hi, bt))
        else:
            raise ValueError("edge_bounds must be mapping or sequence.")
        for ei, lo, hi, bt in entries:
            if ei in exp_seen:
                olo, ohi, obt = bmap[ei]
                nlo = lo if olo is None else (olo if lo is None else max(olo, lo))
                nhi = hi if ohi is None else (ohi if hi is None else min(ohi, hi))
                if nlo is not None and nhi is not None and nlo > nhi:
                    raise ValueError(f"Contradictory duplicate edge_bounds for edge {ei}: [{nlo}, {nhi}].")
                bmap[ei] = (nlo, nhi, min(obt, bt))
            else:
                exp_seen.add(ei); bmap[ei] = (lo, hi, bt)

    pineqs: list[tuple[int, int, float, float, float, float, bool]] = []
    if inequalities is not None:
        if isinstance(inequalities, (str, bytes, bytearray)):
            raise ValueError("inequalities must be a sequence.")
        for qi, it in enumerate(inequalities):  # type: ignore[union-attr]
            if isinstance(it, _hcv.EdgeInequality):
                lhs, rhs = _resolve_ref(it.lhs_edge, m, lmap, amb, f"ineq[{qi}].lhs"), _resolve_ref(it.rhs_edge, m, lmap, amb, f"ineq[{qi}].rhs")
                sc, off = _hcv._val_finite(it.rhs_scale, f"ineq[{qi}].rhs_scale"), _hcv._val_finite(it.rhs_offset, f"ineq[{qi}].rhs_offset")
                if it.sense not in ("<=", ">="):
                    raise ValueError(f"ineq[{qi}].sense must be '<=' or '>='.")
                w, isle = _hcv._val_pos(it.weight, f"ineq[{qi}].weight"), it.sense == "<="
                itol = _hcv._val_nonneg(it.tol, f"ineq[{qi}].tol") if it.tol is not None else ((1.0 + abs(sc)) * tov if tov is not None else ntols[lhs] + abs(sc) * ntols[rhs])
            elif isinstance(it, (tuple, list)) and len(it) in (2, 3, 4):
                lhs, rhs = _resolve_ref(it[0], m, lmap, amb, f"ineq[{qi}]"), _resolve_ref(it[1], m, lmap, amb, f"ineq[{qi}]")
                sc = 1.0 if len(it) < 3 else _hcv._val_finite(it[2], f"ineq[{qi}][2]")
                off = 0.0 if len(it) < 4 else _hcv._val_finite(it[3], f"ineq[{qi}][3]")
                w, isle = 1.0, True
                itol = (1.0 + abs(sc)) * tov if tov is not None else ntols[lhs] + abs(sc) * ntols[rhs]
            else:
                raise ValueError(f"inequalities[{qi}] must be EdgeInequality or 2..4-tuple.")
            pineqs.append((lhs, rhs, sc, off, itol, w, isle))

    nineqs: list[tuple[object, object, float | None, float | None, float]] = []
    if node_inequalities is not None:
        if isinstance(node_inequalities, (str, bytes, bytearray)):
            raise ValueError("node_inequalities must be a sequence.")
        for ni, it in enumerate(node_inequalities):  # type: ignore[union-attr]
            if isinstance(it, _hcv.NodeInequality):
                nu, nv = _hcv._val_vertex(it.u, f"nineq[{ni}].u"), _hcv._val_vertex(it.v, f"nineq[{ni}].v")
                lo, hi = _hcv._val_bounds(it.min_diff, it.max_diff, f"nineq[{ni}]")
                nt = _hcv._val_nonneg(it.tol, f"nineq[{ni}].tol") if it.tol is not None else (tov if tov is not None else 0.0)
            elif isinstance(it, (tuple, list)) and len(it) in (2, 3, 4):
                nu, nv = _hcv._val_vertex(it[0], f"nineq[{ni}]"), _hcv._val_vertex(it[1], f"nineq[{ni}]")
                lo, hi = _hcv._val_bounds(0.0 if len(it) < 3 else it[2], None if len(it) < 4 else it[3], f"nineq[{ni}]")
                nt = tov if tov is not None else 0.0
            else:
                raise ValueError(f"node_inequalities[{ni}] must be NodeInequality or 2..4-tuple.")
            nineqs.append((nu, nv, lo, hi, nt))

    if len(orig) <= 1 or (not bmap and not pineqs and not nineqs):
        return _hcv.InequalityRefinementResult(False, False, ci, orig, orig, (), orig, tuple(lbl_l[e] for e in orig), len(orig) == 1, {e: 0.0 for e in orig}, {e: 0 for e in orig})

    cf: dict[int, int] = {}
    for cei, dlt, mct in cands:
        ov = vals[cei]
        if result.mode == "log_ratio":
            lr = _LOG(ov) - dlt
            rv = math.inf if lr > 709.0 else (0.0 if lr < -745.0 else _EXP(lr))
            rsl = (rv * _safe_expm1(mct) + rt * rv) if (rv > 0.0 and _ISFINITE(rv)) else 0.0
        else:
            rv, rsl = ov - dlt, mct + rt * (abs(ov) + abs(dlt))
        vals[cei] = rv
        viols = 0
        for bei, (lo, hi, bt) in bmap.items():
            vc = vals[bei]
            if not _ISFINITE(vc):
                viols += 1; continue
            mg = bt + (rsl if bei == cei else 0.0) + rt * abs(vc)
            if mg != math.inf and (not _ISFINITE(mg) or (lo is not None and not (vc >= lo - mg)) or (hi is not None and not (vc <= hi + mg))):
                viols += 1
        for lhs, rhs, sc, off, itol, _, isle in pineqs:
            vl, vr = vals[lhs], vals[rhs]
            if not (_ISFINITE(vl) and _ISFINITE(vr)):
                viols += 1; continue
            rval = sc * vr + off
            if not _ISFINITE(rval):
                viols += 1; continue
            mg = itol + (rsl if lhs == cei else 0.0) + (abs(sc) * rsl if rhs == cei else 0.0) + rt * (abs(vl) + abs(rval))
            if mg != math.inf and (not _ISFINITE(mg) or (not (vl <= rval + mg) if isle else not (vl >= rval - mg))):
                viols += 1
        if nineqs:
            viols += _check_node_ineqs(u_l, v_l, vals, result.mode, nineqs, mct, rt)
        vals[cei] = ov
        cf[cei] = viols

    mcf = min(cf.values())
    feas = [e for e in orig if cf[e] == mcf]
    fset = set(feas)
    elim = [e for e in orig if e not in fset]

    obs: dict[int, float] = {e: 0.0 for e in orig}
    itot: dict[int, float] = {}
    iviol: dict[int, float] = {}
    for lhs, rhs, sc, off, itol, w, isle in pineqs:
        itot[lhs], itot[rhs] = itot.get(lhs, 0.0) + w, itot.get(rhs, 0.0) + w
        vl, vr = vals[lhs], vals[rhs]
        rval = sc * vr + off
        mg = itol + rt * (abs(vl) + abs(rval))
        if mg != math.inf and (not _ISFINITE(rval) or not _ISFINITE(mg) or (not (vl <= rval + mg) if isle else not (vl >= rval - mg))):
            iviol[lhs], iviol[rhs] = iviol.get(lhs, 0.0) + w, iviol.get(rhs, 0.0) + w
    for e in orig:
        scv = 0.0
        bnd = bmap.get(e)
        if bnd is not None:
            lo, hi, bt = bnd
            vc = vals[e]
            mg = bt + rt * abs(vc)
            if mg != math.inf and ((lo is not None and not (vc >= lo - mg)) or (hi is not None and not (vc <= hi + mg))):
                scv += 3.0
        tw = itot.get(e, 0.0)
        if tw > 0.0:
            scv += iviol.get(e, 0.0) / tw
        obs[e] = scv

    if prefer_direct_violators and len(feas) > 1:
        mo = max(obs[e] for e in feas)
        ref = [e for e in feas if obs[e] >= mo - 1e-12] if mo > 0.0 else feas
    else:
        ref = feas
    rtup = tuple(ref)
    return _hcv.InequalityRefinementResult(True, False, ci, orig, tuple(feas), tuple(elim), rtup, tuple(lbl_l[e] for e in rtup), len(rtup) == 1, obs, cf)
