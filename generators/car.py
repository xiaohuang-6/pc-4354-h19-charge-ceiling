"""Exact fermionic CAR algebra on Z^2 with exact integer/Fraction arithmetic."""
from fractions import Fraction

# Mode = (x, y, s) with s in {0, 1} (0 = up, 1 = down)
# Monomial = (cc, aa), strictly sorted tuples of modes, representing prod(c^dag) * prod(c).
# Operator = dict {monomial: Fraction}


def _sort_sign(tup):
    """Sort tuple of modes with fermionic sign; return (0, ()) if duplicate."""
    arr = list(tup)
    swaps = 0
    n = len(arr)
    for i in range(n):
        for j in range(0, n - 1 - i):
            if arr[j] == arr[j + 1]:
                return 0, ()
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swaps += 1
    for i in range(n - 1):
        if arr[i] == arr[i + 1]:
            return 0, ()
    return (-1 if swaps & 1 else 1), tuple(arr)


def c_dag(x, y, s):
    return {(((x, y, s),), ()): Fraction(1)}


def c_ann(x, y, s):
    return {((), ((x, y, s),)): Fraction(1)}


def one_op(val=1):
    v = Fraction(val)
    return {((), ()): v} if v else {}


def n_op(x, y, s):
    m = (x, y, s)
    return {((m,), (m,)): Fraction(1)}


def scale_op(A, f):
    f = Fraction(f)
    if not f:
        return {}
    return {k: v * f for k, v in A.items() if v * f}


def add_ops(A, B, coeff=1):
    c = Fraction(coeff)
    if not c:
        return dict(A)
    out = dict(A)
    for k, v in B.items():
        nv = out.get(k, Fraction(0)) + c * v
        if nv:
            out[k] = nv
        elif k in out:
            del out[k]
    return out


def _mul_mon(m1, m2):
    """Multiply two normal-ordered monomials; return dict {mon: int_coeff}."""
    c1, a1 = m1
    c2, a2 = m2
    # Recursively commute elements of a1 (from right to left) past c2
    terms = [(1, a1, c2)]
    for _ in range(len(a1)):
        new_terms = []
        for sgn, rem_a, rem_c in terms:
            a = rem_a[-1]
            rest_a = rem_a[:-1]
            # Move a past all of rem_c:
            # First term: no contraction, sign (-1)^len(rem_c)
            # We store as (sgn, left_c, right_a) instead — cleaner!
            pass
    # Direct iterative expansion: move a_last rightwards past c2
    # state: dict {(left_c, right_a): coeff}
    cur = {(c1, a1): 1}
    # Multiply on right by each c_j^dag in c2
    for cj in c2:
        nxt = {}
        for (cc, aa), coef in cur.items():
            # Move cj^dag leftwards through aa
            # Check if cj in aa
            n_a = len(aa)
            if cj in aa:
                pos = aa.index(cj)
                # Contraction sign: (-1)^(n_a - 1 - pos)
                csgn = -1 if ((n_a - 1 - pos) & 1) else 1
                new_aa = aa[:pos] + aa[pos + 1:]
                key = (cc, new_aa)
                nxt[key] = nxt.get(key, 0) + coef * csgn
            # Pass all the way through aa: sign (-1)^n_a
            psgn = -1 if (n_a & 1) else 1
            sc, new_cc = _sort_sign(cc + (cj,))
            if sc:
                key = (new_cc, aa)
                nxt[key] = nxt.get(key, 0) + coef * psgn * sc
        cur = {k: v for k, v in nxt.items() if v}
        if not cur:
            return {}
    # Multiply on right by each a_j in a2
    for aj in a2:
        nxt = {}
        for (cc, aa), coef in cur.items():
            sa, new_aa = _sort_sign(aa + (aj,))
            if sa:
                key = (cc, new_aa)
                nxt[key] = nxt.get(key, 0) + coef * sa
        cur = {k: v for k, v in nxt.items() if v}
        if not cur:
            return {}
    return cur


def mul_ops(A, B):
    out = {}
    for m1, v1 in A.items():
        for m2, v2 in B.items():
            prod = v1 * v2
            if not prod:
                continue
            for m, ic in _mul_mon(m1, m2).items():
                nv = out.get(m, Fraction(0)) + prod * ic
                if nv:
                    out[m] = nv
                elif m in out:
                    del out[m]
    return out


def dagger(A):
    out = {}
    for (cc, aa), v in A.items():
        # (c_1^dag ... c_p^dag a_1 ... a_q)^dag = a_q^dag ... a_1^dag c_p ... c_1
        # reversing each gives (-1)^(p(p-1)/2 + q(q-1)/2)
        p, q = len(cc), len(aa)
        sgn = -1 if (((p * (p - 1)) // 2 + (q * (q - 1)) // 2) & 1) else 1
        key = (aa, cc)
        nv = out.get(key, Fraction(0)) + v * sgn
        if nv:
            out[key] = nv
        elif key in out:
            del out[key]
    return out


def anticom(A, B):
    return add_ops(mul_ops(A, B), mul_ops(B, A), 1)


def comm(A, B):
    return add_ops(mul_ops(A, B), mul_ops(B, A), -1)


def translate(A, dx, dy):
    if dx == 0 and dy == 0:
        return dict(A)
    out = {}
    for (cc, aa), v in A.items():
        s1, ncc = _sort_sign(tuple((x + dx, y + dy, s) for (x, y, s) in cc))
        s2, naa = _sort_sign(tuple((x + dx, y + dy, s) for (x, y, s) in aa))
        key = (ncc, naa)
        nv = out.get(key, Fraction(0)) + v * s1 * s2
        if nv:
            out[key] = nv
        elif key in out:
            del out[key]
    return out


def spin_flip(A):
    out = {}
    for (cc, aa), v in A.items():
        s1, ncc = _sort_sign(tuple((x, y, 1 - s) for (x, y, s) in cc))
        s2, naa = _sort_sign(tuple((x, y, 1 - s) for (x, y, s) in aa))
        key = (ncc, naa)
        nv = out.get(key, Fraction(0)) + v * s1 * s2
        if nv:
            out[key] = nv
        elif key in out:
            del out[key]
    return out


def point_map(A, fn):
    """Apply site map fn(x, y) -> (x', y') to operator A."""
    out = {}
    for (cc, aa), v in A.items():
        s1, ncc = _sort_sign(tuple(fn(x, y) + (s,) for (x, y, s) in cc))
        s2, naa = _sort_sign(tuple(fn(x, y) + (s,) for (x, y, s) in aa))
        key = (ncc, naa)
        nv = out.get(key, Fraction(0)) + v * s1 * s2
        if nv:
            out[key] = nv
        elif key in out:
            del out[key]
    return out


def canonical_mon(cc, aa):
    """Shift monomial so lexicographically smallest site is (0, 0).
    Returns (canon_mon, shift_xy, sign).
    """
    modes = cc + aa
    if not modes:
        return ((), ()), (0, 0), 1
    sx, sy = min((m[0], m[1]) for m in modes)
    if sx == 0 and sy == 0:
        return (cc, aa), (0, 0), 1
    s1, ncc = _sort_sign(tuple((x - sx, y - sy, s) for (x, y, s) in cc))
    s2, naa = _sort_sign(tuple((x - sx, y - sy, s) for (x, y, s) in aa))
    return (ncc, naa), (sx, sy), s1 * s2


def mon_charge(m):
    return len(m[0]) - len(m[1])


def mon_sz2(m):
    c0 = sum(1 for x in m[0] if x[2] == 0)
    c1 = len(m[0]) - c0
    a0 = sum(1 for x in m[1] if x[2] == 0)
    a1 = len(m[1]) - a0
    return (c0 - a0) - (c1 - a1)


def support_sites(A):
    pts = set()
    for cc, aa in A:
        for x, y, _ in cc:
            pts.add((x, y))
        for x, y, _ in aa:
            pts.add((x, y))
    return pts


def comm_H(O, U=Fraction(8), mu=Fraction(0)):
    """Exact commutator [H - mu N, O] on infinite lattice."""
    sites = support_sites(O)
    if not sites:
        return {}
    U = Fraction(U)
    mu = Fraction(mu)
    Hloc = {}
    # Nearest-neighbor bonds touching sites
    seen_bonds = set()
    for x, y in sites:
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nx, ny = x + dx, y + dy
            bond = tuple(sorted([(x, y), (nx, ny)]))
            if bond in seen_bonds:
                continue
            seen_bonds.add(bond)
            (x1, y1), (x2, y2) = bond
            for s in (0, 1):
                Hloc = add_ops(Hloc, mul_ops(c_dag(x1, y1, s), c_ann(x2, y2, s)), -1)
                Hloc = add_ops(Hloc, mul_ops(c_dag(x2, y2, s), c_ann(x1, y1, s)), -1)
        if U:
            Hloc = add_ops(Hloc, mul_ops(n_op(x, y, 0), n_op(x, y, 1)), U)
        if mu:
            Hloc = add_ops(Hloc, n_op(x, y, 0), -mu)
            Hloc = add_ops(Hloc, n_op(x, y, 1), -mu)
    return comm(Hloc, O)


def comm_H_split(O, U=Fraction(8)):
    """Return (comm_H0, comm_N) where [H - mu N, O] = comm_H0 - mu * comm_N."""
    cH = comm_H(O, U=U, mu=0)
    cN = {}
    for m, v in O.items():
        q = mon_charge(m)
        if q:
            cN[m] = v * q
    return cH, cN
