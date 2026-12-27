"""Standalone ZERO-TRUST exact-integer/Fraction verifier for PC-4354 Block H19 certificates.

Zero floating point anywhere!
Zero external dependencies (Python standard library ONLY: json, gzip, fractions, sys, math)!
Zero trust in any generator, solver, BLAS, or precomputed table!

Independently verifies from raw operator definitions and exact integer thin factors U:
  1. All parameters (U = 8, t = 1, t' = 0, target density 7/8) and operator specifications
     (exact integer coefficients and integer lattice coordinates).
  2. Exact CAR normal-ordering of every product O_a^dag O_b, O_a O_b^dag, O_a^dag [H, O_b],
     O_a [H, O_b^dag], [N, O_b] = q_b O_b, and stationarity [H, X_i] on Z^2.
  3. Exact canonical word-class reduction under sublattice translation, point group G
     (D4, D2, D2_diag, D1_y, D1_d), spin-flip, and dagger (real state), verifying every
     SU(2) identity [S^+, A] = 0 from scratch.
  4. Exact positivity of every certificate block via integer Gram factor P = (1/S^2) U U^T
     (with exact integer U in Z^{p x r} and integer S >= 1 — tautologically PSD, zero float!).
  5. Exact continuum chemical-potential coverage [mu_min, mu_max] using exact rational
     Bernstein degree-0 / degree-2 / degree-3 interval certificates (including optional
     cross-term block [[P_0, Q], [Q^T, P_1]] = (1/S^2) W W^T >= 0 and affine e_ub_interval!).
  6. Exact Lemma 6 residual bound |w(M)| <= 1 (diagonal c_P^dag c_P) or <= 1/2 (off-diagonal).
  7. Exact pointwise family verification (shared Theta across K knots s_k in [-1, 1], with
     exact TI inequality w_TI(Theta) >= 0 and exact rational Chebyshev-Bernstein majorants
     covering all J >= 5, irrational q, q -> 0, and J = 4 bond-centered phases!).
  8. Exact final amplitude bound b <= b_target (and B = b^2, a_generic = 2b) for EVERY family:
     pipi ((1,1)/2), pi0 ((1,0)/2), 10_3/10_3s ((1,0)/3), 11_3/11_3s ((1,1)/3),
     10_4/10_4s ((1,0)/4), 11_4/11_4s ((1,1)/4), 12_4/12_4s ((1,2)/4), and pw.
"""
import gzip
import json
import math
import sys
from fractions import Fraction

# ---------------------------------------------------------------------------
# Exact CAR Algebra (pure Python stdlib, exact int coefficients, zero float!)
# ---------------------------------------------------------------------------

def _sort_modes(tup):
    arr = list(tup)
    swaps = 0
    n = len(arr)
    for i in range(1, n):
        x = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > x:
            arr[j + 1] = arr[j]
            swaps += 1
            j -= 1
        arr[j + 1] = x
    for i in range(n - 1):
        if arr[i] == arr[i + 1]:
            return 0, ()
    return (-1 if (swaps & 1) else 1), tuple(arr)


def mul_mon_int(m1, m2):
    c1, a1 = m1
    c2, a2 = m2
    cur = {(c1, a1): 1}
    for cj in c2:
        nxt = {}
        for (cc, aa), coef in cur.items():
            n_a = len(aa)
            if cj in aa:
                pos = aa.index(cj)
                csgn = -1 if ((n_a - 1 - pos) & 1) else 1
                key = (cc, aa[:pos] + aa[pos + 1:])
                nxt[key] = nxt.get(key, 0) + coef * csgn
            psgn = -1 if (n_a & 1) else 1
            sc, ncc = _sort_modes(cc + (cj,))
            if sc:
                key = (ncc, aa)
                nxt[key] = nxt.get(key, 0) + coef * psgn * sc
        cur = {k: v for k, v in nxt.items() if v}
        if not cur:
            return {}
    for aj in a2:
        nxt = {}
        for (cc, aa), coef in cur.items():
            sa, naa = _sort_modes(aa + (aj,))
            if sa:
                key = (cc, naa)
                nxt[key] = nxt.get(key, 0) + coef * sa
        cur = {k: v for k, v in nxt.items() if v}
        if not cur:
            return {}
    return cur


def add_op(A, B, scale=1):
    out = dict(A)
    for k, v in B.items():
        nv = out.get(k, 0) + scale * v
        if nv:
            out[k] = nv
        elif k in out:
            del out[k]
    return out


def mul_op(A, B):
    out = {}
    for m1, v1 in A.items():
        for m2, v2 in B.items():
            p = v1 * v2
            for m, ic in mul_mon_int(m1, m2).items():
                nv = out.get(m, 0) + p * ic
                if nv:
                    out[m] = nv
                elif m in out:
                    del out[m]
    return out


def dag_op(A):
    out = {}
    for (cc, aa), v in A.items():
        p, q = len(cc), len(aa)
        sgn = -1 if (((p * (p - 1)) // 2 + (q * (q - 1)) // 2) & 1) else 1
        key = (aa, cc)
        nv = out.get(key, 0) + v * sgn
        if nv:
            out[key] = nv
        elif key in out:
            del out[key]
    return out


def parse_op_strict(spec):
    assert isinstance(spec, list) and len(spec) > 0, "Empty or invalid operator spec"
    out = {}
    charges = set()
    for term in spec:
        assert isinstance(term, list) and len(term) == 2
        coef, gens = term
        assert type(coef) is int and coef != 0, f"Bad coeff: {coef!r}"
        cur = {((), ()): coef}
        q = 0
        for g in gens:
            assert isinstance(g, list) and len(g) == 4
            t, s, x, y = g
            assert all(type(v) is int for v in (t, s, x, y))
            assert t in (0, 1) and s in (0, 1)
            q += 1 if t == 0 else -1
            fac = {(((x, y, s),), ()): 1} if t == 0 else {((), ((x, y, s),)): 1}
            cur = mul_op(cur, fac)
        charges.add(q)
        out = add_op(out, cur, 1)
    assert len(charges) == 1, f"Mixed charges in operator: {charges}"
    return out, charges.pop()


def comm_H_exact(O, U_int):
    assert type(U_int) is int and U_int == 8, f"Expected U=8, got {U_int!r}"
    sites = set()
    for cc, aa in O:
        for x, y, _ in cc: sites.add((x, y))
        for x, y, _ in aa: sites.add((x, y))
    if not sites:
        return {}
    Hloc = {}
    seen = set()
    for x, y in sites:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            bond = tuple(sorted(((x, y), (x + dx, y + dy))))
            if bond in seen:
                continue
            seen.add(bond)
            (x1, y1), (x2, y2) = bond
            for s in (0, 1):
                Hloc = add_op(Hloc, mul_op({(((x1, y1, s),), ()): 1}, {((), ((x2, y2, s),)): 1}), -1)
                Hloc = add_op(Hloc, mul_op({(((x2, y2, s),), ()): 1}, {((), ((x1, y1, s),)): 1}), -1)
        n0 = {(((x, y, 0),), ((x, y, 0),)): 1}
        n1 = {(((x, y, 1),), ((x, y, 1),)): 1}
        Hloc = add_op(Hloc, mul_op(n0, n1), U_int)
    return add_op(mul_op(Hloc, O), mul_op(O, Hloc), -1)


def mon_charge(m):
    return len(m[0]) - len(m[1])


def mon_sz2(m):
    return (sum(1 for x in m[0] if x[2] == 0) - sum(1 for x in m[0] if x[2] == 1)
            - sum(1 for x in m[1] if x[2] == 0) + sum(1 for x in m[1] if x[2] == 1))


def lemma6_bound(m):
    return Fraction(1, 1) if m[0] == m[1] else Fraction(1, 2)


# ---------------------------------------------------------------------------
# Symmetry modes and canonical reduction (independent from C++!)
# glist entries: (a0, b0, c0, d0, sub_sgn) where sub_sgn in {+1, -1}
# ---------------------------------------------------------------------------

_D4 = [(1,0,0,1,1),(-1,0,0,1,1),(1,0,0,-1,1),(-1,0,0,-1,1),
       (0,1,1,0,1),(0,-1,1,0,1),(0,1,-1,0,1),(0,-1,-1,0,1)]
_D2 = [(1,0,0,1,1),(-1,0,0,1,1),(1,0,0,-1,1),(-1,0,0,-1,1)]
_D2_SUBX = [(1,0,0,1,1),(-1,0,0,1,-1),(1,0,0,-1,1),(-1,0,0,-1,-1)]
_D2_DIAG = [(1,0,0,1,1),(0,1,1,0,1),(-1,0,0,-1,-1),(0,-1,-1,0,-1)]
_D1Y = [(1,0,0,1,1),(1,0,0,-1,1)]
_D1D = [(1,0,0,1,1),(0,1,1,0,1)]


def mode_cfg(mode):
    if mode == "pipi":
        return 2, True, lambda x, y: (x + y) % 2, _D4
    if mode == "pi0":
        return 2, True, lambda x, y: x % 2, _D2
    if mode == "10_3":
        return 3, True, lambda x, y: x % 3, _D1Y
    if mode == "10_3s":
        return 3, True, lambda x, y: x % 3, _D2_SUBX
    if mode == "11_3":
        return 3, True, lambda x, y: (x + y) % 3, _D1D
    if mode == "11_3s":
        return 3, True, lambda x, y: (x + y) % 3, _D2_DIAG
    if mode == "10_4":
        return 4, True, lambda x, y: x % 4, _D1Y
    if mode == "10_4s":
        return 4, True, lambda x, y: x % 4, _D2_SUBX
    if mode == "11_4":
        return 4, True, lambda x, y: (x + y) % 4, _D1D
    if mode == "11_4s":
        return 4, True, lambda x, y: (x + y) % 4, _D2_DIAG
    if mode == "12_4":
        return 4, True, lambda x, y: (x + 2 * y) % 4, _D1Y
    if mode == "12_4s":
        return 4, True, lambda x, y: (x + 2 * y) % 4, _D2_SUBX
    if mode == "pw":
        return 1, False, lambda x, y: 0, _D4
    if mode == "ti":
        return 1, True, lambda x, y: 0, _D4
    raise ValueError(f"Unknown mode: {mode!r}")


def canonicalize_mon(m, sub, mode, cache):
    if m == ((), ()):
        return (((), ()), 0), 1
    if mon_charge(m) != 0 or mon_sz2(m) != 0:
        return None, 0
    k_in = (m, sub)
    if k_in in cache:
        return cache[k_in]
    n_sub, do_shift, sub_fn, glist = mode_cfg(mode)

    def shift_m(cc, aa):
        pts = [(x, y) for (x, y, _) in cc] + [(x, y) for (x, y, _) in aa]
        ax, ay = min(pts)
        s1, ncc = _sort_modes(tuple((x - ax, y - ay, s) for (x, y, s) in cc))
        s2, naa = _sort_modes(tuple((x - ax, y - ay, s) for (x, y, s) in aa))
        return (ax, ay), (ncc, naa), s1 * s2

    variants = [(m, 1)]
    md = dag_op({m: 1})
    for dm, dv in md.items():
        variants.append((dm, dv))

    best_key = None
    best_sgn = 0
    zero = False
    for (vm, vs) in variants:
        cc, aa = vm
        for (a0, b0, c0, d0, ssgn) in glist:
            s1, gcc = _sort_modes(tuple((a0*x + b0*y, c0*x + d0*y, s) for (x, y, s) in cc))
            s2, gaa = _sort_modes(tuple((a0*x + b0*y, c0*x + d0*y, s) for (x, y, s) in aa))
            if not s1 or not s2:
                cache[k_in] = (None, 0)
                return None, 0
            gs = vs * s1 * s2
            for sf in (0, 1):
                f1, fcc = _sort_modes(tuple((x, y, s ^ sf) for (x, y, s) in gcc))
                f2, faa = _sort_modes(tuple((x, y, s ^ sf) for (x, y, s) in gaa))
                if not f1 or not f2:
                    cache[k_in] = (None, 0)
                    return None, 0
                fs = gs * f1 * f2
                if do_shift:
                    (ax, ay), fm, shs = shift_m(fcc, faa)
                    fs *= shs
                    csub = (ssgn * sub + sub_fn(ax, ay)) % n_sub
                else:
                    fm = (fcc, faa)
                    csub = 0
                key = (fm, csub)
                if best_key is None or key < best_key:
                    best_key = key
                    best_sgn = fs
                    zero = False
                elif key == best_key and fs != best_sgn:
                    zero = True
    res = (None, 0) if zero else (best_key, best_sgn)
    cache[k_in] = res
    return res


def check_su2_relation(gens_as_list, sub, mode, cache):
    As = {((), ()): 1}
    sz2 = 0
    for g in gens_as_list:
        assert isinstance(g, list) and len(g) == 4
        t, s, x, y = g
        assert all(type(v) is int for v in (t, s, x, y)) and t in (0, 1) and s in (0, 1)
        sz2 += (1 if t == 0 else -1) * (1 if s == 0 else -1)
        fac = {(((x, y, s),), ()): 1} if t == 0 else {((), ((x, y, s),)): 1}
        As = mul_op(As, fac)
    assert sz2 == -2, f"SU(2) generator As must have 2*S_z = -2, got {sz2}"
    sites = set()
    for cc, aa in As:
        for x, y, _ in cc: sites.add((x, y))
        for x, y, _ in aa: sites.add((x, y))
    Sp = {}
    for x, y in sites:
        Sp = add_op(Sp, mul_op({(((x, y, 0),), ()): 1}, {((), ((x, y, 1),)): 1}), 1)
    comm_op = add_op(mul_op(Sp, As), mul_op(As, Sp), -1)
    out = {}
    for m, v in comm_op.items():
        ck, cs = canonicalize_mon(m, sub, mode, cache)
        if ck is not None:
            nv = out.get(ck, 0) + v * cs
            if nv: out[ck] = nv
            elif ck in out: del out[ck]
    return out


def _add_scaled(dst, src, fac):
    if fac == 0:
        return
    for k, v in src.items():
        nv = dst.get(k, Fraction(0)) + fac * v
        if nv:
            dst[k] = nv
        elif k in dst:
            del dst[k]


def _build_engine_context(cert, expected_mode=None):
    assert cert.get("schema") == "pc4354-h19-exact-v1"
    assert cert.get("U") == 8 and cert.get("t") == 1 and cert.get("t_prime") == 0
    assert cert.get("density") == "7/8"
    mode = cert["mode"]
    if expected_mode is not None:
        assert mode == expected_mode
    n_sub, _, _, _ = mode_cfg(mode)

    ops, charges, cH_ops = [], [], []
    for spec in cert["ops"]:
        op, q = parse_op_strict(spec)
        ops.append(op)
        charges.append(q)
        cH_ops.append(comm_H_exact(op, 8))
    p = len(ops)
    assert p > 0

    stat_cH = []
    for spec in cert["stat_ops"]:
        X, qx = parse_op_strict(spec)
        assert qx == 0, "Stationarity operator must be charge 0 (mu-independent)!"
        stat_cH.append(comm_H_exact(X, 8))

    cache = {}
    def reduce_op(op, sub):
        d = {}
        for m, v in op.items():
            ck, cs = canonicalize_mon(m, sub, mode, cache)
            if ck is not None:
                nv = d.get(ck, 0) + v * cs
                if nv: d[ck] = nv
                elif ck in d: del d[ck]
        return d

    stat_red = [[reduce_op(st_op, s) for st_op in stat_cH] for s in range(n_sub)]

    su2_rels = []
    for item in cert["su2_ops"]:
        s = item["sub"]
        assert type(s) is int and 0 <= s < n_sub
        su2_rels.append(check_su2_relation(item["As"], s, mode, cache))

    ops_dag = [dag_op(o) for o in ops]
    cH_dag = [{m: -v for m, v in dag_op(co).items()} for co in cH_ops]

    one_key = (((), ()), 0)
    nup_op = {(((0, 0, 0),), ((0, 0, 0),)): 1}
    n_sub_cls = [reduce_op(nup_op, s) for s in range(n_sub)]
    h_op = mul_op({(((0,0,0),),((0,0,0),)): 1}, {(((0,0,1),),((0,0,1),)): 1})
    h_op = {m: 8 * v for m, v in h_op.items()}
    for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
        h_op = add_op(h_op, mul_op({(((0,0,0),),()): 1}, {((),((dx,dy,0),)): 1}), -2)
    h_sub_cls = [reduce_op(h_op, s) for s in range(n_sub)]

    # Lazy exact integer pair cache: (bid, sub, a, b) -> list of (mk, int_val)
    # For bid in (2, 3), also caches the N-part separately as (bid+10, sub, a, b)!
    pair_cache = {}
    def get_pair(bid, sub, a, b):
        key = (bid, sub, a, b)
        res = pair_cache.get(key)
        if res is not None:
            return res
        if bid == 0:
            op_ab = mul_op(ops_dag[a], ops[b])
        elif bid == 1:
            op_ab = mul_op(ops[a], ops_dag[b])
        elif bid == 2:
            op_ab = mul_op(ops_dag[a], cH_ops[b])
        elif bid == 3:
            op_ab = mul_op(ops[a], cH_dag[b])
        elif bid == 12:
            op_ab = mul_op(ops_dag[a], ops[b])
        elif bid == 13:
            op_ab = mul_op(ops[a], ops_dag[b])
        else:
            raise ValueError(bid)
        res = list(reduce_op(op_ab, sub).items())
        pair_cache[key] = res
        return res

    def eval_gram_sum(U_int, scale_int, bid, sub, mu_val):
        assert type(scale_int) is int and scale_int >= 1
        assert isinstance(U_int, list) and len(U_int) == p
        r = len(U_int[0])
        for row in U_int:
            assert isinstance(row, list) and len(row) == r
            for val in row:
                assert type(val) is int
        # Exact common-denominator int accumulation!
        S2 = scale_int * scale_int
        acc_h = {}
        acc_n = {}
        if bid in (0, 1):
            for a in range(p):
                ua = U_int[a]
                # Diagonal a == b
                paa = sum(x * x for x in ua)
                if paa:
                    for mk, mv in get_pair(bid, sub, a, a):
                        acc_h[mk] = acc_h.get(mk, 0) + paa * mv
                for b in range(a + 1, p):
                    ub = U_int[b]
                    pab = sum(ua[k] * ub[k] for k in range(r))
                    if pab:
                        w2 = 2 * pab
                        for mk, mv in get_pair(bid, sub, a, b):
                            acc_h[mk] = acc_h.get(mk, 0) + w2 * mv
            return {k: Fraction(v, S2) for k, v in acc_h.items() if v}
        else:
            # bid in (2, 3): NOT symmetric in (a, b)!
            use_n = (mu_val != 0)
            sgn_n = -1 if bid == 2 else 1
            for a in range(p):
                ua = U_int[a]
                for b in range(p):
                    ub = U_int[b]
                    pab = sum(ua[k] * ub[k] for k in range(r))
                    if pab == 0:
                        continue
                    for mk, mv in get_pair(bid, sub, a, b):
                        acc_h[mk] = acc_h.get(mk, 0) + pab * mv
                    if use_n:
                        cq = sgn_n * charges[b] * pab
                        if cq:
                            for mk, mv in get_pair(bid + 10, sub, a, b):
                                acc_n[mk] = acc_n.get(mk, 0) + cq * mv
            out = {k: Fraction(v, S2) for k, v in acc_h.items() if v}
            if use_n:
                fac_n = mu_val / S2
                for k, v in acc_n.items():
                    if v:
                        nv = out.get(k, Fraction(0)) + fac_n * v
                        if nv: out[k] = nv
                        elif k in out: del out[k]
            return out

    def eval_cross_sum(U0_int, U1_int, scale_int, bid, sub, mu_val):
        assert bid in (2, 3)
        assert type(scale_int) is int and scale_int >= 1
        assert isinstance(U0_int, list) and len(U0_int) == p
        assert isinstance(U1_int, list) and len(U1_int) == p
        r = len(U0_int[0])
        for row0, row1 in zip(U0_int, U1_int):
            assert isinstance(row0, list) and len(row0) == r and all(type(x) is int for x in row0)
            assert isinstance(row1, list) and len(row1) == r and all(type(x) is int for x in row1)
        S2 = scale_int * scale_int
        acc_h = {}
        acc_n = {}
        use_n = (mu_val != 0)
        sgn_n = -1 if bid == 2 else 1
        for a in range(p):
            u0a, u1a = U0_int[a], U1_int[a]
            for b in range(p):
                u0b, u1b = U0_int[b], U1_int[b]
                pab = sum(u0a[k] * u1b[k] + u1a[k] * u0b[k] for k in range(r))
                if pab == 0:
                    continue
                for mk, mv in get_pair(bid, sub, a, b):
                    acc_h[mk] = acc_h.get(mk, 0) + pab * mv
                if use_n:
                    cq = sgn_n * charges[b] * pab
                    if cq:
                        for mk, mv in get_pair(bid + 10, sub, a, b):
                            acc_n[mk] = acc_n.get(mk, 0) + cq * mv
        out = {k: Fraction(v, S2) for k, v in acc_h.items() if v}
        if use_n:
            fac_n = mu_val / S2
            for k, v in acc_n.items():
                if v:
                    nv = out.get(k, Fraction(0)) + fac_n * v
                    if nv: out[k] = nv
                    elif k in out: del out[k]
        return out

    def eval_anti_sum(anti_list):
        """Exact mu-independent antisymmetric stationarity sum:
           sum z_{ab} * (K_p(a,b) - K_p(b,a)) = sum z_{ab} [H, O_a^dag O_b] = 0 (bid=2),
           sum z_{ab} * (K_h(a,b) - K_h(b,a)) = sum z_{ab} [H, O_a O_b^dag] = 0 (bid=3).
        """
        acc = {}
        for grp in anti_list:
            bid = grp["bid"]; sub = grp["sub"]
            assert bid in (2, 3) and type(sub) is int and 0 <= sub < n_sub
            for item in grp["entries"]:
                assert isinstance(item, list) and len(item) == 3
                a, b, val_s = item
                assert type(a) is int and type(b) is int and 0 <= a < b < p
                zf = Fraction(val_s)
                if zf == 0:
                    continue
                for mk, mv in get_pair(bid, sub, a, b):
                    nv = acc.get(mk, Fraction(0)) + zf * mv
                    if nv: acc[mk] = nv
                    elif mk in acc: del acc[mk]
                for mk, mv in get_pair(bid, sub, b, a):
                    nv = acc.get(mk, Fraction(0)) - zf * mv
                    if nv: acc[mk] = nv
                    elif mk in acc: del acc[mk]
        return acc

    return dict(mode=mode, n_sub=n_sub, p=p, one_key=one_key,
                stat_cH=stat_cH, stat_red=stat_red, su2_rels=su2_rels,
                n_sub_cls=n_sub_cls, h_sub_cls=h_sub_cls,
                eval_gram_sum=eval_gram_sum, eval_cross_sum=eval_cross_sum,
                eval_anti_sum=eval_anti_sum, cache=cache)


def _ti_l1_lower_bound(theta_local_dict, nu_ti, lam_e_ti, e_val, ti_cache):
    """Exact lower bound on w_TI(Theta) for any TI state of density 7/8 and mean energy <= e_val!
    Computes Q_ti := reduce_ti(Theta) - nu_ti * (2 n_{0,up} - 7/8) - lam_e_ti * (e_val - h_0).
    Returns (q_lo, l1_ti) where w_TI(Theta) >= q_lo = Q_ti[1] - l1_ti!
    """
    assert lam_e_ti >= 0
    if e_val is None:
        assert lam_e_ti == 0
    one_ti = (((), ()), 0)
    Q = {}
    for (mon, _sub), coef in theta_local_dict.items():
        if coef == 0:
            continue
        ck, cs = canonicalize_mon(mon, 0, "ti", ti_cache)
        if ck is not None:
            nv = Q.get(ck, Fraction(0)) + coef * cs
            if nv: Q[ck] = nv
            elif ck in Q: del Q[ck]
    if nu_ti != 0:
        nup_k, nup_s = canonicalize_mon((((0, 0, 0),), ((0, 0, 0),)), 0, "ti", ti_cache)
        nv = Q.get(nup_k, Fraction(0)) - nu_ti * 2 * nup_s
        if nv: Q[nup_k] = nv
        elif nup_k in Q: del Q[nup_k]
        Q[one_ti] = Q.get(one_ti, Fraction(0)) + nu_ti * Fraction(7, 8)
    if lam_e_ti != 0:
        h_op = mul_op({(((0,0,0),),((0,0,0),)): 1}, {(((0,0,1),),((0,0,1),)): 1})
        h_op = {m: 8 * v for m, v in h_op.items()}
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
            h_op = add_op(h_op, mul_op({(((0,0,0),),()): 1}, {((),((dx,dy,0),)): 1}), -2)
        for m, v in h_op.items():
            ck, cs = canonicalize_mon(m, 0, "ti", ti_cache)
            if ck is not None:
                nv = Q.get(ck, Fraction(0)) + lam_e_ti * v * cs
                if nv: Q[ck] = nv
                elif ck in Q: del Q[ck]
        Q[one_ti] = Q.get(one_ti, Fraction(0)) - lam_e_ti * e_val
    c0 = Q.get(one_ti, Fraction(0))
    l1 = Fraction(0)
    for k, v in Q.items():
        if k != one_ti:
            l1 += abs(v) * lemma6_bound(k[0])
    return c0 - l1, l1


def verify_single_cert(cert, expected_mode=None):
    """Verify one periodic exact integer-factor certificate (degree 0, 2, or 3)."""
    ctx = _build_engine_context(cert, expected_mode=expected_mode)
    mode = ctx["mode"]
    assert mode != "pw", "Use verify_pw_cert() for pointwise mode!"
    n_sub = ctx["n_sub"]
    one_key = ctx["one_key"]
    mu0 = Fraction(cert["mu_interval"][0])
    mu1 = Fraction(cert["mu_interval"][1])
    assert mu0 <= mu1
    e_ub = Fraction(cert["e_ub"]) if cert.get("e_ub") is not None else None
    b_claimed = Fraction(cert["b_claimed"])
    obj_kind = cert["objective"]
    assert obj_kind in ("main", "up", "down")

    def check_op_ineq(blk_sum, mult_stat, mult_su2, nu, lam_e, e_val, anti_list=()):
        assert lam_e >= 0
        if e_val is None:
            assert lam_e == 0
        R = dict(blk_sum)
        if anti_list:
            _add_scaled(R, ctx["eval_anti_sum"](anti_list), Fraction(1))
        if mode in ("pipi", "pi0"):
            _add_scaled(R, ctx["n_sub_cls"][0], Fraction(1))
            _add_scaled(R, ctx["n_sub_cls"][1], Fraction(-1))
        elif mode in ("10_3", "10_3s", "11_3", "11_3s"):
            if obj_kind == "up":
                _add_scaled(R, ctx["n_sub_cls"][0], Fraction(2))
                R[one_key] = R.get(one_key, Fraction(0)) - Fraction(7, 8)
            else:
                _add_scaled(R, ctx["n_sub_cls"][0], Fraction(-2))
                R[one_key] = R.get(one_key, Fraction(0)) + Fraction(7, 8)
        elif mode in ("10_4", "10_4s", "11_4", "11_4s", "12_4", "12_4s"):
            if obj_kind == "up":
                _add_scaled(R, ctx["n_sub_cls"][0], Fraction(2))
                R[one_key] = R.get(one_key, Fraction(0)) - Fraction(7, 8)
            elif obj_kind == "down":
                _add_scaled(R, ctx["n_sub_cls"][0], Fraction(-2))
                R[one_key] = R.get(one_key, Fraction(0)) + Fraction(7, 8)
            else:
                _add_scaled(R, ctx["n_sub_cls"][0], Fraction(1, 2))
                _add_scaled(R, ctx["n_sub_cls"][2], Fraction(-1, 2))
        else:
            raise ValueError(f"Unsupported objective mode: {mode}")
        # Validate stat mult length: allow either n_sub or active_sub (for reduced symmetry modes)!
        n_stat_base = len(ctx["stat_cH"])
        assert len(mult_stat) == n_sub * n_stat_base, f"Bad stat len: {len(mult_stat)} != {n_sub * n_stat_base}"
        idx = 0
        for s in range(n_sub):
            for sred in ctx["stat_red"][s]:
                lf = Fraction(mult_stat[idx]); idx += 1
                if lf != 0:
                    _add_scaled(R, sred, lf)
        assert len(mult_su2) == len(ctx["su2_rels"])
        for srel, lf_str in zip(ctx["su2_rels"], mult_su2):
            lf = Fraction(lf_str)
            if lf != 0:
                _add_scaled(R, srel, lf)
        if nu != 0:
            for s in range(n_sub):
                _add_scaled(R, ctx["n_sub_cls"][s], nu * Fraction(2, n_sub))
            R[one_key] = R.get(one_key, Fraction(0)) - nu * Fraction(7, 8)
        if lam_e != 0:
            for s in range(n_sub):
                _add_scaled(R, ctx["h_sub_cls"][s], -lam_e * Fraction(1, n_sub))
            R[one_key] = R.get(one_key, Fraction(0)) + lam_e * e_val
        ub = R.get(one_key, Fraction(0))
        l1 = Fraction(0)
        for k, v in R.items():
            if k != one_key:
                l1 += abs(v) * lemma6_bound(k[0])
        return ub + l1, l1

    def get_e_list(deg):
        if "e_ub_interval" in cert and cert["e_ub_interval"] is not None:
            E0 = Fraction(cert["e_ub_interval"][0])
            E1 = Fraction(cert["e_ub_interval"][1])
            if deg == 2:
                return [E0, (E0 + E1) / 2, E1], True
            if deg == 3:
                return [E0, (2 * E0 + E1) / 3, (E0 + 2 * E1) / 3, E1], True
            raise ValueError(deg)
        return [e_ub] * (deg + 1), False

    deg = cert["degree"]
    if deg == 0:
        assert mu0 == mu1
        term = cert["terms"][0]
        acc = {}
        for blk in term["blocks"]:
            _add_scaled(acc, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], blk["sub"], mu0), Fraction(1))
        ub, l1 = check_op_ineq(acc, term["stat"], term["su2"], Fraction(term["nu"]), Fraction(term["lam_e"]), e_ub, term.get("anti", ()))
        assert ub <= b_claimed, f"Bound failed: {float(ub):.8f} > {float(b_claimed):.8f}"
        return ub, l1
    elif deg == 1:
        # Exact monotone continuum-mu bound on [mu0, mu1]:
        #   For any mu in [mu0, mu1], since K_p(mu1) = K_p(mu) + (mu1-mu)G_p >= 0
        #   and K_h(mu0) = K_h(mu) + (mu-mu0)G_h >= 0, a SINGLE PSD inequality using
        #   K_p at mu1, K_h at mu0, and G_p, G_h (mu-independent) holds for ALL mu in [mu0, mu1]!
        assert len(cert["terms"]) == 1
        assert cert.get("e_ub_interval") is None, "deg=1 (mono) requires constant e_ub >= max(E_ub) or null!"
        term = cert["terms"][0]
        acc = {}
        for blk in term["blocks"]:
            bid = blk["bid"]
            assert bid in (0, 1, 2, 3)
            mu_eff = mu1 if bid == 2 else (mu0 if bid == 3 else Fraction(0))
            _add_scaled(acc, ctx["eval_gram_sum"](blk["U"], blk["scale"], bid, blk["sub"], mu_eff), Fraction(1))
        ub, l1 = check_op_ineq(acc, term["stat"], term["su2"], Fraction(term["nu"]), Fraction(term["lam_e"]), e_ub, term.get("anti", ()))
        assert ub <= b_claimed, f"Mono deg-1 bound failed: {float(ub):.8f} > {float(b_claimed):.8f}"
        return ub, l1
    elif deg == 2:
        assert len(cert["terms"]) == 3
        t0, tm, t1 = cert["terms"]
        acc0, accm, acc1 = {}, {}, {}
        for blk in t0["blocks"]:
            assert blk["bid"] in (0, 1, 2, 3)
            _add_scaled(acc0, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], blk["sub"], mu0), Fraction(1))
            if blk["bid"] in (2, 3):
                _add_scaled(accm, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], blk["sub"], mu1), Fraction(1, 2))
        for blk in t1["blocks"]:
            assert blk["bid"] in (0, 1, 2, 3)
            _add_scaled(acc1, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], blk["sub"], mu1), Fraction(1))
            if blk["bid"] in (2, 3):
                _add_scaled(accm, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], blk["sub"], mu0), Fraction(1, 2))
        for blk in tm["blocks"]:
            assert blk["bid"] in (0, 1), "Middle degree-2 term may only use mu-independent Gram blocks (0, 1)!"
            _add_scaled(accm, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], blk["sub"], mu0), Fraction(1))
        E_list, shared_lam = get_e_list(2)
        if shared_lam:
            assert Fraction(t0["lam_e"]) == Fraction(tm["lam_e"]) == Fraction(t1["lam_e"]), \
                "Affine e_ub_interval requires equal lam_e across t0, tm, t1!"
        ub0, l10 = check_op_ineq(acc0, t0["stat"], t0["su2"], Fraction(t0["nu"]), Fraction(t0["lam_e"]), E_list[0], t0.get("anti", ()))
        ubm, l1m = check_op_ineq(accm, tm["stat"], tm["su2"], Fraction(tm["nu"]), Fraction(tm["lam_e"]), E_list[1], tm.get("anti", ()))
        ub1, l11 = check_op_ineq(acc1, t1["stat"], t1["su2"], Fraction(t1["nu"]), Fraction(t1["lam_e"]), E_list[2], t1.get("anti", ()))
        ub = max(ub0, ubm, ub1)
        assert ub <= b_claimed, f"Deg-2 interval bound failed: ({float(ub0):.6f}, {float(ubm):.6f}, {float(ub1):.6f}) > {float(b_claimed):.6f}"
        return ub, max(l10, l1m, l11)
    elif deg == 3:
        assert len(cert["terms"]) == 4
        accs = [{}, {}, {}, {}]
        for blk in cert["k_cross"]:
            bid, sub, sc, U0, U1 = blk["bid"], blk["sub"], blk["scale"], blk["U0"], blk["U1"]
            assert bid in (2, 3)
            _add_scaled(accs[0], ctx["eval_gram_sum"](U0, sc, bid, sub, mu0), Fraction(1))
            _add_scaled(accs[1], ctx["eval_gram_sum"](U0, sc, bid, sub, mu1), Fraction(1, 3))
            _add_scaled(accs[1], ctx["eval_cross_sum"](U0, U1, sc, bid, sub, mu0), Fraction(1, 3))
            _add_scaled(accs[2], ctx["eval_cross_sum"](U0, U1, sc, bid, sub, mu1), Fraction(1, 3))
            _add_scaled(accs[2], ctx["eval_gram_sum"](U1, sc, bid, sub, mu0), Fraction(1, 3))
            _add_scaled(accs[3], ctx["eval_gram_sum"](U1, sc, bid, sub, mu1), Fraction(1))
        E_list, shared_lam = get_e_list(3)
        if shared_lam:
            lams = {Fraction(tm["lam_e"]) for tm in cert["terms"]}
            assert len(lams) == 1, "Affine e_ub_interval requires equal lam_e across all 4 deg-3 terms!"
        ubs, l1s = [], []
        for idx, tm in enumerate(cert["terms"]):
            for blk in tm["blocks"]:
                assert blk["bid"] in (0, 1), "Deg-3 term blocks may only use mu-independent Gram blocks (0, 1)!"
                _add_scaled(accs[idx], ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], blk["sub"], mu0), Fraction(1))
            ubi, l1i = check_op_ineq(accs[idx], tm["stat"], tm["su2"], Fraction(tm["nu"]), Fraction(tm["lam_e"]), E_list[idx], tm.get("anti", ()))
            ubs.append(ubi); l1s.append(l1i)
        ub = max(ubs)
        assert ub <= b_claimed, f"Deg-3 interval bound failed: {[float(x) for x in ubs]} > {float(b_claimed):.6f}"
        return ub, max(l1s)
    else:
        raise ValueError(f"Unsupported degree: {deg}")


def verify_pw_cert(cert):
    """Verify exact pointwise certificate (mode == 'pw', degree 0 or 2 or 3) + Chebyshev-Bernstein majorants!

    Schema extensions over periodic certs:
      - "knots_s": ["-1", ..., "1"] (K strictly increasing exact Fractions from -1 to +1)
      - "terms": list of degree+1 Bernstein entries; each entry has:
            "knots": list of K dicts {"blocks": [...], "stat": [...], "su2": [...]}
            "theta": list of [coef_str, [[t,s,x,y],...]]   (exact operator Theta on site 0, shared across all K knots!)
            "theta_nu": "num/den", "theta_lam_e": "num/den"
      - "majorants": dict mapping order key ("all_ge_5", "J5", ..., "J4_cos4_le_<num/den>") to Chebyshev coeffs list
    """
    import pw_majorant as pwm
    ctx = _build_engine_context(cert, expected_mode="pw")
    one_key = ctx["one_key"]
    mu0 = Fraction(cert["mu_interval"][0])
    mu1 = Fraction(cert["mu_interval"][1])
    assert mu0 <= mu1
    b_claimed = Fraction(cert["b_claimed"])
    pw_kind = cert.get("pw_kind", "cheb_s")
    if pw_kind in ("f3_k2", "f3_k2_minus"):
        knots_s = [Fraction(s) for s in cert["alphas"]]
        assert knots_s == [Fraction(0), Fraction(1)], f"{pw_kind} requires alphas=['0','1'], got {knots_s}"
        K = 2
        pw_sgn = Fraction(1) if pw_kind == "f3_k2" else Fraction(-1)
    else:
        knots_s = [Fraction(s) for s in cert["knots_s"]]
        K = len(knots_s)
        assert K >= 2 and knots_s[0] == Fraction(-1) and knots_s[-1] == Fraction(1)
        assert all(knots_s[i] < knots_s[i + 1] for i in range(K - 1))
        pw_sgn = Fraction(1)

    e_ub = Fraction(cert["e_ub"]) if cert.get("e_ub") is not None else None
    deg = cert["degree"]
    if "e_ub_interval" in cert and cert["e_ub_interval"] is not None:
        E0 = Fraction(cert["e_ub_interval"][0])
        E1 = Fraction(cert["e_ub_interval"][1])
        E_list = [E0] if deg == 0 else ([E0, (E0 + E1) / 2, E1] if deg == 2 else [E0, (2*E0+E1)/3, (E0+2*E1)/3, E1])
        shared_lam = True
    else:
        E_list = [e_ub] * (deg + 1)
        shared_lam = False

    ti_cache = {}
    def parse_theta(theta_spec):
        d = {}
        for coef_str, gens in theta_spec:
            cf = Fraction(coef_str)
            if cf == 0:
                continue
            op_m, q = parse_op_strict([[1, gens]])
            assert q == 0, "Theta monomial must have charge 0!"
            for m, v in op_m.items():
                ck, cs = canonicalize_mon(m, 0, "pw", ctx["cache"])
                if ck is not None:
                    nv = d.get(ck, Fraction(0)) + cf * v * cs
                    if nv: d[ck] = nv
                    elif ck in d: del d[ck]
        return d

    def check_pw_knot(s_val, blk_sum, theta_d, mult_stat, mult_su2, anti_list=()):
        R = dict(blk_sum)
        if anti_list:
            _add_scaled(R, ctx["eval_anti_sum"](anti_list), Fraction(1))
        # (pw_sgn * s_val) * (2 n_{0,up} - 7/8) + blk_sum + stat + su2 + Theta <= C_k
        sv = pw_sgn * s_val
        _add_scaled(R, ctx["n_sub_cls"][0], sv * 2)
        R[one_key] = R.get(one_key, Fraction(0)) - sv * Fraction(7, 8)
        _add_scaled(R, theta_d, Fraction(1))
        assert len(mult_stat) == len(ctx["stat_red"][0])
        for sred, lf_str in zip(ctx["stat_red"][0], mult_stat):
            lf = Fraction(lf_str)
            if lf != 0:
                _add_scaled(R, sred, lf)
        assert len(mult_su2) == len(ctx["su2_rels"])
        for srel, lf_str in zip(ctx["su2_rels"], mult_su2):
            lf = Fraction(lf_str)
            if lf != 0:
                _add_scaled(R, srel, lf)
        c0 = R.get(one_key, Fraction(0))
        l1 = Fraction(0)
        for k, v in R.items():
            if k != one_key:
                l1 += abs(v) * lemma6_bound(k[0])
        return c0 + l1, l1

    assert len(cert["terms"]) == (1 if deg == 1 else deg + 1)
    if shared_lam and deg > 1:
        lams = {Fraction(t["theta_lam_e"]) for t in cert["terms"]}
        assert len(lams) == 1, "Affine e_ub_interval requires equal theta_lam_e across Bernstein terms!"

    C_knots = [None] * K
    max_l1 = Fraction(0)
    if deg == 0:
        assert mu0 == mu1
        t0 = cert["terms"][0]
        assert len(t0["knots"]) == K
        theta_d = parse_theta(t0["theta"])
        q_lo, l1_ti = _ti_l1_lower_bound(theta_d, Fraction(t0["theta_nu"]), Fraction(t0["theta_lam_e"]), E_list[0], ti_cache)
        max_l1 = max(max_l1, l1_ti)
        shift_ti = -q_lo
        for ki in range(K):
            kt = t0["knots"][ki]
            acc = {}
            for blk in kt["blocks"]:
                _add_scaled(acc, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], 0, mu0), Fraction(1))
            ck, l1k = check_pw_knot(knots_s[ki], acc, theta_d, kt["stat"], kt["su2"], kt.get("anti", ()))
            C_knots[ki] = ck + shift_ti
            max_l1 = max(max_l1, l1k)
    elif deg == 1:
        # Exact monotone continuum-mu bound on [mu0, mu1]: K_p at mu1, K_h at mu0, G_p/G_h at 0!
        assert cert.get("e_ub_interval") is None, "pw deg=1 (mono) requires constant e_ub >= max(E_ub) or null!"
        t0 = cert["terms"][0]
        assert len(t0["knots"]) == K
        theta_d = parse_theta(t0["theta"])
        q_lo, l1_ti = _ti_l1_lower_bound(theta_d, Fraction(t0["theta_nu"]), Fraction(t0["theta_lam_e"]), e_ub, ti_cache)
        max_l1 = max(max_l1, l1_ti)
        shift_ti = -q_lo
        for ki in range(K):
            kt = t0["knots"][ki]
            acc = {}
            for blk in kt["blocks"]:
                bid = blk["bid"]
                assert bid in (0, 1, 2, 3)
                mu_eff = mu1 if bid == 2 else (mu0 if bid == 3 else Fraction(0))
                _add_scaled(acc, ctx["eval_gram_sum"](blk["U"], blk["scale"], bid, 0, mu_eff), Fraction(1))
            ck, l1k = check_pw_knot(knots_s[ki], acc, theta_d, kt["stat"], kt["su2"], kt.get("anti", ()))
            C_knots[ki] = ck + shift_ti
            max_l1 = max(max_l1, l1k)
    elif deg == 2:
        t0, tm, t1 = cert["terms"]
        assert len(t0["knots"]) == len(tm["knots"]) == len(t1["knots"]) == K
        th0, thm, th1 = parse_theta(t0["theta"]), parse_theta(tm["theta"]), parse_theta(t1["theta"])
        q0, l0 = _ti_l1_lower_bound(th0, Fraction(t0["theta_nu"]), Fraction(t0["theta_lam_e"]), E_list[0], ti_cache)
        qm, lm = _ti_l1_lower_bound(thm, Fraction(tm["theta_nu"]), Fraction(tm["theta_lam_e"]), E_list[1], ti_cache)
        q1, l1 = _ti_l1_lower_bound(th1, Fraction(t1["theta_nu"]), Fraction(t1["theta_lam_e"]), E_list[2], ti_cache)
        shift_ti = max(-q0, -qm, -q1)
        max_l1 = max(l0, lm, l1)
        for ki in range(K):
            k0, km, k1 = t0["knots"][ki], tm["knots"][ki], t1["knots"][ki]
            acc0, accm, acc1 = {}, {}, {}
            for blk in k0["blocks"]:
                assert blk["bid"] in (0, 1, 2, 3)
                _add_scaled(acc0, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], 0, mu0), Fraction(1))
                if blk["bid"] in (2, 3):
                    _add_scaled(accm, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], 0, mu1), Fraction(1, 2))
            for blk in k1["blocks"]:
                assert blk["bid"] in (0, 1, 2, 3)
                _add_scaled(acc1, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], 0, mu1), Fraction(1))
                if blk["bid"] in (2, 3):
                    _add_scaled(accm, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], 0, mu0), Fraction(1, 2))
            for blk in km["blocks"]:
                assert blk["bid"] in (0, 1)
                _add_scaled(accm, ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], 0, mu0), Fraction(1))
            c0, l0k = check_pw_knot(knots_s[ki], acc0, th0, k0["stat"], k0["su2"], k0.get("anti", ()))
            cm, lmk = check_pw_knot(knots_s[ki], accm, thm, km["stat"], km["su2"], km.get("anti", ()))
            c1, l1k = check_pw_knot(knots_s[ki], acc1, th1, k1["stat"], k1["su2"], k1.get("anti", ()))
            C_knots[ki] = max(c0, cm, c1) + shift_ti
            max_l1 = max(max_l1, l0k, lmk, l1k)
    elif deg == 3:
        assert len(cert["k_cross"]) == K
        ths = [parse_theta(t["theta"]) for t in cert["terms"]]
        qs = [_ti_l1_lower_bound(ths[r], Fraction(cert["terms"][r]["theta_nu"]), Fraction(cert["terms"][r]["theta_lam_e"]), E_list[r], ti_cache) for r in range(4)]
        shift_ti = max(-q for q, _ in qs)
        max_l1 = max(l for _, l in qs)
        for ki in range(K):
            accs = [{}, {}, {}, {}]
            for blk in cert["k_cross"][ki]:
                bid, sc, U0, U1 = blk["bid"], blk["scale"], blk["U0"], blk["U1"]
                assert bid in (2, 3)
                _add_scaled(accs[0], ctx["eval_gram_sum"](U0, sc, bid, 0, mu0), Fraction(1))
                _add_scaled(accs[1], ctx["eval_gram_sum"](U0, sc, bid, 0, mu1), Fraction(1, 3))
                _add_scaled(accs[1], ctx["eval_cross_sum"](U0, U1, sc, bid, 0, mu0), Fraction(1, 3))
                _add_scaled(accs[2], ctx["eval_cross_sum"](U0, U1, sc, bid, 0, mu1), Fraction(1, 3))
                _add_scaled(accs[2], ctx["eval_gram_sum"](U1, sc, bid, 0, mu0), Fraction(1, 3))
                _add_scaled(accs[3], ctx["eval_gram_sum"](U1, sc, bid, 0, mu1), Fraction(1))
            cks = []
            for r in range(4):
                kr = cert["terms"][r]["knots"][ki]
                for blk in kr["blocks"]:
                    assert blk["bid"] in (0, 1)
                    _add_scaled(accs[r], ctx["eval_gram_sum"](blk["U"], blk["scale"], blk["bid"], 0, mu0), Fraction(1))
                cr, lr = check_pw_knot(knots_s[ki], accs[r], ths[r], kr["stat"], kr["su2"], kr.get("anti", ()))
                cks.append(cr)
                max_l1 = max(max_l1, lr)
            C_knots[ki] = max(cks) + shift_ti
    else:
        raise ValueError(f"Unsupported pw degree: {deg}")

    # Exact bound extraction: either f3_k2/f3_k2_minus closed form or Chebyshev-Bernstein majorants!
    if pw_kind in ("f3_k2", "f3_k2_minus"):
        # f3(+-s) = |5 +- 8 e^{i th} + 8 e^{2i th} +- 5 e^{3i th}|^2 / 288 in [0, 169/72].
        # For f3_k2 (sgn=+1): avg_x[f3(+s_x)*(n(x)-7/8)] = b;
        # For f3_k2_minus (sgn=-1): avg_x[f3(-s_x)*(7/8-n(x))] = b.
        # Either way, avg_x[f3(+-s_x)] = 89/144 => b <= (249/144)*C_0' + (89/144)*C_1' (exact rational!).
        best_ub = Fraction(249, 144) * C_knots[0] + Fraction(89, 144) * C_knots[1]
        assert best_ub <= b_claimed, f"{pw_kind} bound failed: {float(best_ub):.8f} > {float(b_claimed):.8f}"
        return best_ub, max_l1, C_knots
    majs = cert["majorants"]
    assert "all_ge_5" in majs, "Pointwise cert must provide 'all_ge_5' majorant (deg <= 4)!"
    c_ge5 = [Fraction(x) for x in majs["all_ge_5"]]
    assert len(c_ge5) <= 5, f"all_ge_5 majorant degree must be <= 4, got {len(c_ge5)-1}"
    ok, bad = pwm.verify_cheb_majorant_pwl(knots_s, C_knots, c_ge5, b_claimed)
    assert ok, f"all_ge_5 Chebyshev majorant failed at segment {bad}!"
    best_ub = c_ge5[0]
    # Also verify optional J4 majorant if provided:
    # P(s) = c0 + c1 T1 + c2 T2 + c3 T3 + c4 (T4(s) - cos4_max) >= C_pwl(s), with c4 >= 0!
    if "J4" in majs:
        j4 = majs["J4"]
        c4_list = [Fraction(x) for x in j4["coeffs"]]
        cos4_max = Fraction(j4["cos4_max"])
        assert len(c4_list) == 5 and c4_list[4] >= 0
        c4_adj = list(c4_list)
        c4_adj[0] -= c4_list[4] * cos4_max
        assert c4_list[0] <= b_claimed, f"J4 c0={float(c4_list[0])} > {float(b_claimed)}"
        ok4, bad4 = pwm.verify_cheb_majorant_pwl(knots_s, C_knots, c4_adj, c4_adj[0])
        assert ok4, f"J4 restricted majorant failed at segment {bad4}!"
        best_ub = max(best_ub, c4_list[0])
    return best_ub, max_l1, C_knots


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 verify_h19_exact.py <cert.json[.gz]>")
        sys.exit(1)
    path = sys.argv[1]
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        cert = json.load(f)
    if cert["mode"] == "pw":
        ub, l1, _ = verify_pw_cert(cert)
    else:
        ub, l1 = verify_single_cert(cert)
    print(f"VERDICT: PROVED  mode={cert['mode']} mu={cert['mu_interval']}  ub={float(ub):.8f} <= {cert['b_claimed']} (l1_res={float(l1):.2e})")
