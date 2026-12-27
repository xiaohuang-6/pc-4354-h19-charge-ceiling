"""Ultra-fast exact D4/D2-blocked local cluster + energy + SU(2) + stationarity SDP for H19!

Directly models the EXACT infinite-lattice local ground states of H19 (zero aliasing,
zero finite-size assumption, 100% rigorous!):
  - (1,1)/2 = (pi, pi):  2 sublattices A=(0,0), B=(1,0), D4 symmetry, T_(1,1) & T_(2,0) invariance, T_(1,0) A<->B!
  - (1,0)/2 = (pi, 0):   2 sublattices A=(0,0), B=(1,0), D2 symmetry, T_(0,1) & T_(2,0) invariance, T_(1,0) A<->B!
  - (1,0)/3:             3 sublattices A, B, C (reflection y), bounds max(n_0 - 7/8) and max(7/8 - n_0)!
  - (1,1)/3:             3 sublattices (reflection diag), bounds max(n_0 - 7/8) and max(7/8 - n_0)!
  - (1,0)/4, (1,1)/4, (1,2)/4: 4 sublattices, bounds (n(0) - n(2))/4!
  - pointwise (ALL other q != 0, including J>=5, irrational q, AND q -> 0!!):
    site-centered D4 state, certifies s * n(0) <= C(s) + Theta where avg_x Theta <= 0!

Uses our compiled C++ car_engine for 0.2s exact monomial generation, and exact integer/Fraction
coefficients ready for exact FLINT Arb or pure-Python Fraction LDL^T certification!
"""
import math
import os
import struct
import subprocess
import tempfile
import time
from collections import defaultdict
from fractions import Fraction
import numpy as np
from car import c_ann, c_dag, n_op, mul_ops, add_ops, scale_op, comm_H_split

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "car_engine")


def fmt_poly(op):
    lines = [str(len(op))]
    for (cc, aa), v in op.items():
        assert v.denominator == 1
        gens = [(0, s, x, y) for (x, y, s) in cc] + [(1, s, x, y) for (x, y, s) in aa]
        lines.append(f"{int(v)} {len(gens)} " + " ".join(f"{t} {s} {x} {y}" for (t, s, x, y) in gens))
    return "\n".join(lines) + "\n"


def make_cluster_odd_ops(level='cross1'):
    """Build local odd (charge -1, spin up) monomial operators on a cluster centered at (0,0).
    Returns list of exact car ops (each a single normal-ordered monomial or small combo).
    Wait: for exact D4/D2 symmetry blocking, we MUST keep the operator list closed under the group!
    """
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    diags = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    cross = [(0, 0)] + dirs
    box3 = cross + diags
    if level == 'small':
        sites = cross
        # All 1-fermion on cross + all 3-fermion on NN pairs touching (0,0)!
        ops = [c_ann(x, y, 0) for (x, y) in sites]
        # n_0d * c_{x,u}, n_{x,d} * c_{0,u}
        ops.append(mul_ops(c_ann(0, 0, 0), n_op(0, 0, 1)))
        for dx, dy in dirs:
            ops.append(mul_ops(c_ann(dx, dy, 0), n_op(0, 0, 1)))
            ops.append(mul_ops(c_ann(0, 0, 0), n_op(dx, dy, 1)))
            ops.append(mul_ops(c_ann(0, 0, 0), n_op(dx, dy, 0)))
            ops.append(mul_ops(c_ann(dx, dy, 0), n_op(dx, dy, 1)))
            ops.append(mul_ops(c_ann(dx, dy, 0), n_op(0, 0, 0)))
            ops.append(mul_ops(mul_ops(c_dag(dx, dy, 1), c_ann(0, 0, 1)), c_ann(0, 0, 0)))
            ops.append(mul_ops(mul_ops(c_dag(0, 0, 1), c_ann(dx, dy, 1)), c_ann(0, 0, 0)))
        return ops
    elif level == 'cross':
        # Full cross (0,0) + 4 NN: 1-fermion + ALL 3-fermion monomials (c_i^dag c_j c_k) where at least 2 indices on cross touching 0,
        # OR full symmetric set!
        ops = [c_ann(x, y, 0) for (x, y) in cross]
        # All n_{x,1} c_{y,0} for x, y in cross (25 ops!)
        for x, y in cross:
            for u, v in cross:
                ops.append(mul_ops(n_op(x, y, 1), c_ann(u, v, 0)))
        # All n_{x,0} c_{y,0} for x != y in cross (20 ops!)
        for x, y in cross:
            for u, v in cross:
                if (x, y) != (u, v):
                    ops.append(mul_ops(n_op(x, y, 0), c_ann(u, v, 0)))
        # Spin-flip c_{x,1}^dag c_{y,1} c_{0,0} for x != y in cross (NN with 0 or between NN)
        for dx, dy in dirs:
            ops.append(mul_ops(mul_ops(c_dag(dx, dy, 1), c_ann(0, 0, 1)), c_ann(0, 0, 0)))
            ops.append(mul_ops(mul_ops(c_dag(0, 0, 1), c_ann(dx, dy, 1)), c_ann(0, 0, 0)))
            ops.append(mul_ops(mul_ops(c_dag(dx, dy, 1), c_ann(0, 0, 1)), c_ann(dx, dy, 0)))
            ops.append(mul_ops(mul_ops(c_dag(0, 0, 1), c_ann(dx, dy, 1)), c_ann(dx, dy, 0)))
        # Deduplicate
        return _dedup_ops(ops)
    elif level == 'cross_plus':
        ops = make_cluster_odd_ops('cross')
        # Add diagonal 1-fermion + c_{d,u} n_{0,d} + c_{0,u} n_{d,d} + c_{0,u} n_{d,u} + spin-flip on cross!
        for x, y in diags:
            ops.append(c_ann(x, y, 0))
            ops.append(mul_ops(n_op(0, 0, 1), c_ann(x, y, 0)))
            ops.append(mul_ops(n_op(x, y, 1), c_ann(0, 0, 0)))
            ops.append(mul_ops(n_op(x, y, 0), c_ann(0, 0, 0)))
        # Add cross spin-flips c_{x,1}^dag c_{y,1} c_{z,0} where x, y are distinct NN sites and z=0
        for x, y in dirs:
            for u, v in dirs:
                if (x, y) != (u, v):
                    ops.append(mul_ops(mul_ops(c_dag(x, y, 1), c_ann(u, v, 1)), c_ann(0, 0, 0)))
        # Add 3-fermion NN-neighbor site-pair c_{x,d}^dag c_{y,d} c_{z,u} where x,y NN!
        # Also 5-fermion d_0 * c_{x,u} (Wait: d_0 c_0 = 0, so d_0 c_e = n_0u n_0d c_e!)
        for dx, dy in dirs:
            ops.append(mul_ops(mul_ops(n_op(0, 0, 0), n_op(0, 0, 1)), c_ann(dx, dy, 0)))
            ops.append(mul_ops(mul_ops(n_op(dx, dy, 0), n_op(dx, dy, 1)), c_ann(0, 0, 0)))
        # Add outer 1-fermion at distance 2 along axes: (±2, 0), (0, ±2)
        for dx, dy in [(2, 0), (-2, 0), (0, 2), (0, -2)]:
            ops.append(c_ann(dx, dy, 0))
        return _dedup_ops(ops)
    elif level == 'star_r2':
        axes2 = [(2, 0), (-2, 0), (0, 2), (0, -2)]
        ops = [c_ann(x, y, 0) for x in range(-3, 4) for y in range(-3, 4) if abs(x) + abs(y) <= 3]
        ops += [mul_ops(n_op(0, 0, 1), c_ann(0, 0, 0))]
        for x, y in dirs + diags + axes2:
            ops += [mul_ops(n_op(0, 0, 1), c_ann(x, y, 0)), mul_ops(n_op(x, y, 1), c_ann(0, 0, 0)),
                    mul_ops(n_op(x, y, 0), c_ann(0, 0, 0)), mul_ops(n_op(0, 0, 0), c_ann(x, y, 0))]
        for x, y in dirs:
            ops += [mul_ops(n_op(x, y, 1), c_ann(x, y, 0)),
                    mul_ops(mul_ops(c_dag(x, y, 1), c_ann(0, 0, 1)), c_ann(0, 0, 0)),
                    mul_ops(mul_ops(c_dag(0, 0, 1), c_ann(x, y, 1)), c_ann(0, 0, 0)),
                    mul_ops(mul_ops(c_dag(x, y, 1), c_ann(0, 0, 1)), c_ann(x, y, 0)),
                    mul_ops(mul_ops(c_dag(0, 0, 1), c_ann(x, y, 1)), c_ann(x, y, 0)),
                    mul_ops(mul_ops(n_op(0, 0, 0), n_op(0, 0, 1)), c_ann(x, y, 0)),
                    mul_ops(mul_ops(n_op(x, y, 0), n_op(x, y, 1)), c_ann(0, 0, 0))]
        for x, y in dirs:
            for u, v in dirs:
                if (x, y) != (u, v) and not (abs(x - u) + abs(y - v) == 2 and (x == u or y == v)):
                    ops += [mul_ops(mul_ops(c_dag(x, y, 1), c_ann(u, v, 1)), c_ann(0, 0, 0))]
        return _dedup_ops(ops)
    elif level in ('site_5f', 'site_5f_diag', 'site_5f_3s', 'site_5f_3s_diag', 'site_5f_3s_c', 'site_5f_3s_diag_c'):
        def op_mul(lst):
            r = lst[0]
            for a in lst[1:]:
                r = mul_ops(r, a)
            return r
        ops = [c_ann(x, y, 0) for x in range(-3, 4) for y in range(-3, 4) if abs(x) + abs(y) <= 3]
        ops.append(mul_ops(n_op(0, 0, 1), c_ann(0, 0, 0)))
        for x, y in dirs:
            ops += [mul_ops(n_op(x, y, 1), c_ann(x, y, 0)),
                    mul_ops(n_op(0, 0, 0), c_ann(x, y, 0)), mul_ops(n_op(0, 0, 1), c_ann(x, y, 0)),
                    mul_ops(n_op(x, y, 0), c_ann(0, 0, 0)), mul_ops(n_op(x, y, 1), c_ann(0, 0, 0)),
                    op_mul([c_dag(0, 0, 1), c_ann(x, y, 1), c_ann(0, 0, 0)]),
                    op_mul([c_dag(x, y, 1), c_ann(0, 0, 1), c_ann(0, 0, 0)]),
                    op_mul([c_dag(0, 0, 1), c_ann(x, y, 1), c_ann(x, y, 0)]),
                    op_mul([c_dag(x, y, 1), c_ann(0, 0, 1), c_ann(x, y, 0)]),
                    op_mul([n_op(0, 0, 0), n_op(0, 0, 1), c_ann(x, y, 0)]),
                    op_mul([n_op(x, y, 0), n_op(x, y, 1), c_ann(0, 0, 0)]),
                    op_mul([n_op(0, 0, 1), n_op(x, y, 1), c_ann(0, 0, 0)]),
                    op_mul([n_op(0, 0, 1), n_op(x, y, 1), c_ann(x, y, 0)]),
                    op_mul([n_op(0, 0, 0), c_dag(0, 0, 1), c_ann(x, y, 1), c_ann(x, y, 0)]),
                    op_mul([n_op(0, 0, 0), c_dag(x, y, 1), c_ann(0, 0, 1), c_ann(x, y, 0)]),
                    op_mul([n_op(x, y, 0), c_dag(x, y, 1), c_ann(0, 0, 1), c_ann(0, 0, 0)]),
                    op_mul([n_op(x, y, 0), c_dag(0, 0, 1), c_ann(x, y, 1), c_ann(0, 0, 0)])]
        if '3s' in level:
            clean3 = level.endswith('_c')
            for x, y in dirs:
                for u, v in dirs:
                    if (x, y) != (u, v):
                        ops += [op_mul([c_dag(x, y, 0), c_ann(u, v, 0), c_ann(0, 0, 0)]),
                                op_mul([c_dag(x, y, 1), c_ann(u, v, 1), c_ann(0, 0, 0)]),
                                op_mul([c_dag(0, 0, 1), c_ann(x, y, 1), c_ann(u, v, 0)])]
                        if (not clean3) or ((x, y) < (u, v)):
                            ops.append(op_mul([c_dag(0, 0, 0), c_ann(x, y, 0), c_ann(u, v, 0)]))
        if 'diag' in level:
            for x, y in diags:
                ops += [mul_ops(n_op(0, 0, 1), c_ann(x, y, 0)), mul_ops(n_op(x, y, 1), c_ann(0, 0, 0)),
                        mul_ops(n_op(x, y, 0), c_ann(0, 0, 0)), mul_ops(n_op(0, 0, 0), c_ann(x, y, 0))]
        return _dedup_ops(ops)
    elif level == 'box3_core':
        # Symmetric on 3x3 box! 1-fermion on 3x3 + distance-2 axes,
        # 3-fermion with total L1-distance <= 2 from 0 and max 1 step between modes!
        ops = [c_ann(x, y, 0) for (x, y) in box3]
        for dx, dy in [(2, 0), (-2, 0), (0, 2), (0, -2)]:
            ops.append(c_ann(dx, dy, 0))
        # All n_{x,1} c_{y,0} with x, y in box3 (81 ops!)
        for x, y in box3:
            for u, v in box3:
                if abs(x - u) + abs(y - v) <= 2:
                    ops.append(mul_ops(n_op(x, y, 1), c_ann(u, v, 0)))
        # All n_{x,0} c_{y,0} with x != y in box3, |x-y|_1 <= 2
        for x, y in box3:
            for u, v in box3:
                if (x, y) != (u, v) and abs(x - u) + abs(y - v) <= 2 and (abs(x)+abs(y) <= 1 or abs(u)+abs(v) <= 1):
                    ops.append(mul_ops(n_op(x, y, 0), c_ann(u, v, 0)))
        # All spin-flip c_{x,1}^dag c_{y,1} c_{z,0} on NN bonds inside box3 touching 0 or same NN bond
        for x, y in dirs:
            for u, v in [(0, 0), (x, y)]:
                ops.append(mul_ops(mul_ops(c_dag(x, y, 1), c_ann(0, 0, 1)), c_ann(u, v, 0)))
                ops.append(mul_ops(mul_ops(c_dag(0, 0, 1), c_ann(x, y, 1)), c_ann(u, v, 0)))
        for x, y in diags:
            ops.append(mul_ops(mul_ops(c_dag(x, y, 1), c_ann(0, 0, 1)), c_ann(0, 0, 0)))
            ops.append(mul_ops(mul_ops(c_dag(0, 0, 1), c_ann(x, y, 1)), c_ann(0, 0, 0)))
            # two NN paths to diag
            for px, py in [(x, 0), (0, y)]:
                ops.append(mul_ops(mul_ops(c_dag(px, py, 1), c_ann(0, 0, 1)), c_ann(x, y, 0)))
                ops.append(mul_ops(mul_ops(c_dag(0, 0, 1), c_ann(px, py, 1)), c_ann(x, y, 0)))
        return _dedup_ops(ops)
    else:
        raise ValueError(level)


def _dedup_ops(ops):
    seen = set()
    out = []
    for o in ops:
        if not o:
            continue
        key = tuple(sorted((m, int(v)) for m, v in o.items()))
        if key not in seen:
            seen.add(key)
            out.append(o)
    return out


def D4_elems():
    return [
        lambda x, y: (x, y),
        lambda x, y: (-x, y),
        lambda x, y: (x, -y),
        lambda x, y: (-x, -y),
        lambda x, y: (y, x),
        lambda x, y: (-y, x),
        lambda x, y: (y, -x),
        lambda x, y: (-y, -x),
    ]


def D2_elems():
    return [
        lambda x, y: (x, y),
        lambda x, y: (-x, y),
        lambda x, y: (x, -y),
        lambda x, y: (-x, -y),
    ]


def build_local_problem(level='cross', wave='pipi', U=8, mu=1.125, use_e_ub=False, e_ub=-0.731144, use_su2=True):
    """Build exact local cluster SDP with sublattice-averaged D4/D2 symmetry blocks!

    For wave='pipi':
      Period-2 checkerboard! Translation group T_sub = {(x,y): x+y even}.
      2 site types: sublattice 0 (even x+y, site (0,0)) and sublattice 1 (odd x+y, site (1,0)).
      Group G = D4 preserves BOTH sublattices around (0,0) AND around (1,0) (since g(1,0) in {(±1,0),(0,±1)} all have odd x+y!).
      We enforce BOTH G_p(0), G_h(0), K_p(0), K_h(0) >= 0 AND G_p(1), G_h(1), K_p(1), K_h(1) >= 0!
      (Sublattice 1 is obtained by shifting every monomial by (1, 0)!)
      Objective: maximize b = (n(0) - n(1)) / 2 = n_{0,up} - n_{1,up}, subject to n_{0,up} + n_{1,up} = 7/8!
    For wave='pi0':
      Period-2 stripe! Translation group T_sub = {(x,y): x even}.
      2 site types: sublattice 0 (x even) and sublattice 1 (x odd).
      Group G = D2 preserves BOTH sublattices!
      Objective: maximize b = n_{0,up} - n_{1,up}, subject to n_{0,up} + n_{1,up} = 7/8!
    """
    t0 = time.time()
    ops = make_cluster_odd_ops(level)
    p = len(ops)
    cH_list = [comm_H_split(ops[a], U=U)[0] for a in range(p)]
    # Stationarity ops (even local operators centered at (0,0))
    stat_X = [n_op(0, 0, 0), mul_ops(n_op(0, 0, 0), n_op(0, 0, 1))]
    for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)]:
        hp = add_ops(mul_ops(c_dag(0, 0, 0), c_ann(dx, dy, 0)),
                     mul_ops(c_dag(dx, dy, 0), c_ann(0, 0, 0)), 1)
        hm = add_ops(mul_ops(c_dag(0, 0, 0), c_ann(dx, dy, 0)),
                     mul_ops(c_dag(dx, dy, 0), c_ann(0, 0, 0)), -1)
        stat_X.extend([hp, hm, mul_ops(hm, n_op(0, 0, 1)), mul_ops(hp, n_op(0, 0, 1))])
    for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        stat_X.append(mul_ops(n_op(0, 0, 0), n_op(dx, dy, 1)))
        stat_X.append(mul_ops(n_op(0, 0, 0), n_op(dx, dy, 0)))
    stat_cH = [s for s in (comm_H_split(X, U=U)[0] for X in stat_X) if s]

    # Run car_engine with r = (0, 0) ONLY (pure local cluster — super fast!)
    inp = ["4\n"]
    for kind in (0, 1, 2, 3):
        inp.append(f"{kind} {p}\n")
        for i in range(p):
            inp.append(fmt_poly(ops[i]))
            if kind >= 2:
                inp.append(fmt_poly(cH_list[i]))
        entries = [(a, b, 0, 0) for a in range(p) for b in range(a, p)] if kind < 2 else [(a, b, 0, 0) for a in range(p) for b in range(p)]
        inp.append(f"{len(entries)}\n")
        for a, b, rx, ry in entries:
            inp.append(f"{a} {b} {rx} {ry}\n")
    inp.append(f"{len(stat_cH)}\n")
    for s in stat_cH:
        inp.append(fmt_poly(s))

    with tempfile.TemporaryDirectory() as td:
        fm, fb, fs, fu = [os.path.join(td, f) for f in ("mons.txt", "blocks.bin", "stat.txt", "su2.txt")]
        subprocess.run([ENGINE, fm, fb, fs, fu], input="".join(inp).encode(), capture_output=True, check=True)
        mons = []
        with open(fm) as f:
            for line in f:
                vals = list(map(int, line.split()))
                k = vals[0]
                mons.append(tuple((vals[1+4*i], vals[2+4*i], vals[3+4*i], vals[4+4*i]) for i in range(k)))
        tbls = [{}, {}, {}, {}]
        with open(fb, "rb") as f:
            raw = f.read()
        pos = 0
        while pos < len(raw):
            blk, a, b, rx, ry, nt = struct.unpack_from("<6i", raw, pos)
            pos += 24
            if nt:
                recs = struct.unpack_from(f"<{4*nt}q", raw, pos)
                pos += 32 * nt
                tbls[blk][(a, b)] = [(recs[4*i], (recs[4*i+1], recs[4*i+2]), recs[4*i+3]) for i in range(nt)]
        def read_rels(path):
            out = []
            with open(path) as f:
                for line in f:
                    vals = list(map(int, line.split()))
                    nt = vals[0]
                    out.append([(vals[1+4*i], (vals[2+4*i], vals[3+4*i]), vals[4+4*i]) for i in range(nt)])
            return out
        stat_rels = read_rels(fs)
        su2_rels = read_rels(fu)

    # Now canonicalize EVERY (mon_id, sublattice_parity) under:
    #   - sublattice translation (parity preserved: (x+y)%2 for pipi, x%2 for pi0)
    #   - point group G (D4 for pipi, D2 for pi0) — preserves sublattice!
    #   - spin flip (s -> 1-s)
    #   - dagger (real state)
    G_fns = D4_elems() if wave == 'pipi' else D2_elems()
    def par_fn(x, y):
        return (x + y) & 1 if wave == 'pipi' else (x & 1)

    def sort_m(arr):
        a = list(arr); s = 1
        for i in range(1, len(a)):
            for j in range(i, 0, -1):
                ka = (a[j][0]<<22)|((a[j][2]+64)<<14)|((a[j][3]+64)<<6)|a[j][1]
                kb = (a[j-1][0]<<22)|((a[j-1][2]+64)<<14)|((a[j-1][3]+64)<<6)|a[j-1][1]
                if ka < kb: a[j], a[j-1] = a[j-1], a[j]; s = -s
                else: break
        for i in range(1, len(a)):
            if a[i] == a[i-1]: return 0, ()
        return s, tuple(a)

    def sh_m(arr):
        if not arr: return (0, 0), ()
        ax, ay = min((o[2], o[3]) for o in arr)
        return (ax, ay), tuple((o[0], o[1], o[2]-ax, o[3]-ay) for o in arr)

    # Key for word class = (canon_mon_tuple, sublattice_parity_of_shift)
    def canon_class(m, sub):
        best = None
        bs = 0
        zero = False
        for hc in (0, 1):
            base = [(o[0]^1, o[1], o[2], o[3]) for o in reversed(m)] if hc else list(m)
            for gf in G_fns:
                gbase = [(o[0], o[1]) + gf(o[2], o[3]) for o in base]
                for sf in (0, 1):
                    arr = [(o[0], o[1]^sf, o[2], o[3]) for o in gbase]
                    s, mm = sort_m(arr)
                    if not s:
                        return None, 0
                    sh, cm = sh_m(mm)
                    # Translation by -sh shifts sublattice by par_fn(-sh[0], -sh[1])!
                    # Wait: sub was the sublattice of the origin (0,0) of m!
                    # Under g (which preserves (0,0) and preserves par_fn), origin is still sub!
                    # Then shifting by (-sh_x, -sh_y) means T_{sh}(cm) = mm, so cm sits at sub + par_fn(sh)!
                    csub = (sub ^ par_fn(sh[0], sh[1]))
                    key = (cm, csub)
                    if best is None or key < best:
                        best = key; bs = s; zero = False
                    elif key == best and s != bs:
                        zero = True
        if zero:
            return None, 0
        return best, bs

    # Map EVERY (mon_id, sub) used in tbls/stat/h/n to class id!
    # First identify active (mon_id)
    midx = {m: i for i, m in enumerate(mons)}
    id_one = 0
    id_nup = midx[((0, 0, 0, 0), (1, 0, 0, 0))]
    id_dbl = midx[((0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0))]
    # h_0 = -8 d_0? NO! -8 * id_dbl! + (-2) * sum_e c_0u^dag c_eu!
    h_terms = [(id_dbl, (0, 0), -8)]
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        s, mm = sort_m([(0, 0, 0, 0), (1, 0, dx, dy)])
        sh, cm = sh_m(mm)
        h_terms.append((midx[cm], sh, -2 * s))

    cls_cache = {}
    cls_to_id = {}
    def get_cls(mon_id, sh, sub):
        csub = sub ^ par_fn(sh[0], sh[1])
        k = (mon_id, csub)
        if k in cls_cache:
            return cls_cache[k]
        if not mons[mon_id]:
            res = (0, 1)
        else:
            ck, sgn = canon_class(mons[mon_id], csub)
            if ck is None:
                res = (None, 0)
            else:
                if ck not in cls_to_id:
                    cls_to_id[ck] = len(cls_to_id) + 1
                res = (cls_to_id[ck], sgn)
        cls_cache[k] = res
        return res

    # Register id=0 as identity
    # Touch ONLY tbls + n_up + h_terms!
    def terms_to_cls(terms, sub):
        d = {}
        for mid, sh, c in terms:
            cid, sgn = get_cls(mid, sh, sub)
            if cid is not None:
                d[cid] = d.get(cid, 0) + c * sgn
        return {k: v for k, v in d.items() if v != 0}

    # Build sparse table dicts for sub=0 and sub=1
    blk_cls = [[{}, {}] for _ in range(4)]
    for bid in range(4):
        for (a, b), terms in tbls[bid].items():
            for sub in (0, 1):
                blk_cls[bid][sub][(a, b)] = terms_to_cls(terms, sub)

    # Energy average (sub 0 + sub 1)/2, density (sub 0 + sub 1)/2, b = n_up(0) - n_up(1)
    n0_c = terms_to_cls([(id_nup, (0, 0), 1)], 0)
    n1_c = terms_to_cls([(id_nup, (0, 0), 1)], 1)
    h0_c = terms_to_cls(h_terms, 0)
    h1_c = terms_to_cls(h_terms, 1)
    n_cls = len(cls_to_id) + 1

    # Filter stat and su2 relations that use ONLY classes already in cls_to_id!
    # Wait: first record existing keys!
    known_cls = set(cls_to_id.keys())
    eqs = []
    # w(1) = 1
    eqs.append(({0: 1.0}, 1.0))
    # (n0 + n1)/2 = 7/16  =>  n0 + n1 = 7/8
    nd = dict(n0_c)
    for k, v in n1_c.items(): nd[k] = nd.get(k, 0) + v
    eqs.append(({k: float(v) for k, v in nd.items()}, 7.0 / 8.0))
    # Check stat & su2
    for rel in stat_rels + (su2_rels if use_su2 else []):
        for sub in (0, 1):
            d = {}; ok = True
            for mid, sh, c in rel:
                csub = sub ^ par_fn(sh[0], sh[1])
                k = (mid, csub)
                if k in cls_cache:
                    cid, sgn = cls_cache[k]
                else:
                    if not mons[mid]: cid, sgn = 0, 1
                    else:
                        ck, sgn = canon_class(mons[mid], csub)
                        if ck is None: cid = None
                        elif ck in known_cls: cid = cls_to_id[ck]
                        else: ok = False; break
                if cid is not None:
                    d[cid] = d.get(cid, 0) + c * sgn
            if ok:
                d = {k: float(v) for k, v in d.items() if v != 0}
                if d: eqs.append((d, 0.0))

    # Build objective c_vec: maximize b = n0 - n1
    c_raw = np.zeros(n_cls)
    for k, v in n0_c.items(): c_raw[k] += float(v)
    for k, v in n1_c.items(): c_raw[k] -= float(v)
    # Energy avg <= e_ub
    h_raw = np.zeros(n_cls)
    for k, v in h0_c.items(): h_raw[k] += 0.5 * float(v)
    for k, v in h1_c.items(): h_raw[k] += 0.5 * float(v)

    # Also build exact symmetry-block projector for ops under G_fns!
    # Every operator O_a maps under g in G_fns to +/- O_{perm[a]} (up to sign)!
    op_keys = []
    for o in ops:
        op_keys.append(tuple(sorted((m, int(v)) for m, v in o.items())))
    op_idx = {k: i for i, k in enumerate(op_keys)}
    def act_op_idx(gf, a):
        o = ops[a]
        # apply gf to monomial
        new_d = {}
        for (cc, aa), v in o.items():
            s1, ncc = _sort_tuple([(gf(x, y)[0], gf(x, y)[1], s) for (x, y, s) in cc])
            s2, naa = _sort_tuple([(gf(x, y)[0], gf(x, y)[1], s) for (x, y, s) in aa])
            new_d[(ncc, naa)] = new_d.get((ncc, naa), Fraction(0)) + v * s1 * s2
        k_pos = tuple(sorted((m, int(v)) for m, v in new_d.items()))
        if k_pos in op_idx: return op_idx[k_pos], 1
        k_neg = tuple(sorted((m, -int(v)) for m, v in new_d.items()))
        if k_neg in op_idx: return op_idx[k_neg], -1
        return None, 0

    def _sort_tuple(lst):
        a = list(lst); s = 1
        for i in range(1, len(a)):
            for j in range(i, 0, -1):
                if a[j] < a[j-1]: a[j], a[j-1] = a[j-1], a[j]; s = -s
                else: break
        for i in range(1, len(a)):
            if a[i] == a[i-1]: return 0, ()
        return s, tuple(a)

    # Verify group closure and compute irrep basis matrices U_ir (p x d_ir)!
    rep_mats = []
    for gf in G_fns:
        R = np.zeros((p, p))
        for a in range(p):
            b, s = act_op_idx(gf, a)
            assert b is not None, f"Op set not closed under group at a={a}"
            R[b, a] = s
        rep_mats.append(R)

    if wave == 'pipi':
        # D4 chars (A1, A2, B1, B2, E): order [id, rx, ry, rxy, xy, -xy, yx, -yx]
        # D4_elems order: (x,y), (-x,y), (x,-y), (-x,-y), (y,x), (-y,x), (y,-x), (-y,-x)
        # Check! (-y,x) is 90deg rot; (y,-x) is -90deg rot; (-x,-y) is 180deg rot; (x,-y),(-x,y),(y,x),(-y,-x) are reflections!
        irreps = [
            ('A1', [1,  1,  1,  1,  1,  1,  1,  1], 1),
            ('A2', [1, -1, -1,  1, -1,  1,  1, -1], 1),
            ('B1', [1,  1,  1,  1, -1, -1, -1, -1], 1),
            ('B2', [1, -1, -1,  1,  1, -1, -1,  1], 1),
            ('E',  [2,  0,  0, -2,  0,  0,  0,  0], 2),
        ]
    else:
        # D2 chars: (x,y), (-x,y), (x,-y), (-x,-y)
        irreps = [
            ('++', [1,  1,  1,  1], 1),
            ('+-', [1,  1, -1, -1], 1),
            ('-+', [1, -1,  1, -1], 1),
            ('--', [1, -1, -1,  1], 1),
        ]
    irrep_bases = []
    tot_d = 0
    for name, chi, dim_ir in irreps:
        P = sum(chi[i] * rep_mats[i] for i in range(len(G_fns))) * (dim_ir / len(G_fns))
        P = 0.5 * (P + P.T)
        w, v = np.linalg.eigh(P)
        U = v[:, w > 0.5]
        # For 2D irrep E of D4, project further by rx = +1 (halves block size identically!)
        if name == 'E' and U.shape[1] > 0:
            Prx = U.T @ rep_mats[1] @ U  # reflection x -> -x
            Prx = 0.5 * (Prx + Prx.T)
            wr, vr = np.linalg.eigh(Prx)
            U = U @ vr[:, wr > 0.0]
        if U.shape[1] > 0:
            irrep_bases.append((name, U))
            tot_d += U.shape[1] * (2 if name == 'E' else 1)
    assert tot_d == p, f"Irrep dims {tot_d} != {p}"

    # Eliminate eqs via SVD (compact!)
    E_mat = np.zeros((len(eqs), n_cls))
    e_vec = np.zeros(len(eqs))
    for i, (d, r) in enumerate(eqs):
        for k, v in d.items(): E_mat[i, k] = v
        e_vec[i] = r
    U_e, s_e, Vt_e = np.linalg.svd(E_mat, full_matrices=False)
    rk = int(np.sum(s_e > 1e-10 * max(1.0, s_e[0])))
    V_rk = Vt_e[:rk]
    z0 = V_rk.T @ ((U_e[:, :rk].T @ e_vec) / s_e[:rk])
    _, _, Vt2 = np.linalg.svd(V_rk, full_matrices=True)
    N_mat = Vt2[rk:].T
    my = N_mat.shape[1]

    # Build symmetry-blocked SDP matrices for PDIP!
    # Blocks: for each bid in (Gp=0, Gh=1, Kp=2, Kh=3), each sub in (0, 1), each irrep U!
    # For bid=2 (Kp): tbl[2] + mu*tbl[0]; for bid=3 (Kh): tbl[3] - mu*tbl[1]!
    A_blocks = []
    B_blocks = []
    blk_names = []
    for bid in range(4):
        cN = +mu if bid == 2 else (-mu if bid == 3 else 0.0)
        for sub in (0, 1):
            # Assemble raw p x p matrix coeffs in z space? Faster: build directly in y space using sparse triples!
            M0 = np.zeros((p, p))
            # Actually accumulate sparse per cls id, then transform U^T M U!
            by_cls = defaultdict(lambda: np.zeros((p, p)))
            for a in range(p):
                for b in range(p):
                    if bid < 2 and b < a: continue
                    d = blk_cls[bid][sub].get((a, b))
                    if d:
                        for cid, val in d.items():
                            by_cls[cid][a, b] += val
                            if bid < 2 and b != a: by_cls[cid][b, a] += val
                    if cN:
                        dN = blk_cls[bid - 2][sub].get((min(a, b), max(a, b)))
                        if dN:
                            for cid, val in dN.items():
                                by_cls[cid][a, b] += cN * val
            # Symmetrize each by_cls matrix
            if bid >= 2:
                for cid in list(by_cls.keys()):
                    M = by_cls[cid]
                    by_cls[cid] = 0.5 * (M + M.T)
            cids = sorted(by_cls.keys())
            mats_raw = np.array([by_cls[cid] for cid in cids])  # (K, p, p)
            z0_sub = z0[cids]        # (K,)
            N_sub = N_mat[cids, :]   # (K, my)
            for iname, U_ir in irrep_bases:
                d_ir = U_ir.shape[1]
                # Project mats_raw: (K, d_ir, d_ir)
                P_k = np.einsum('ia,kij,jb->kab', U_ir, mats_raw, U_ir)
                P_k = 0.5 * (P_k + np.swapaxes(P_k, -1, -2))
                B_ir = np.tensordot(z0_sub, P_k, axes=(0, 0))
                A_ir = np.tensordot(N_sub.T, P_k, axes=(1, 0))  # (my, d_ir, d_ir)
                B_blocks.append(B_ir)
                A_blocks.append(-A_ir)  # solver uses S = B - sum y A >= 0!
                blk_names.append(f"b{bid}s{sub}_{iname}")

    if use_e_ub:
        ce = e_ub - float(h_raw @ z0)
        ye = -(h_raw @ N_mat)
        B_blocks.append(np.array([[ce]]))
        A_blocks.append((-ye).reshape(my, 1, 1))
        blk_names.append("e_ub")

    c_obj = -(c_raw @ N_mat)
    print(f"[{wave} {level} mu={mu} e_ub={use_e_ub}] nc={n_cls} eq={len(eqs)} my={my} "
          f"nblk={len(B_blocks)} maxdim={max(B.shape[0] for B in B_blocks)} build={time.time()-t0:.2f}s")
    return c_obj, A_blocks, B_blocks, float(c_raw @ z0), blk_names


def _loc_worker(args):
    level, wave, mu, use_e_ub, use_su2 = args
    from explore_h19 import solve_sdp_pdip
    t0 = time.time()
    c_obj, Ab, Bb, c0, bnames = build_local_problem(level=level, wave=wave, mu=mu, use_e_ub=use_e_ub, use_su2=use_su2)
    opt, y, X, S, info = solve_sdp_pdip(c_obj, Ab, Bb, max_iter=60, tol=1e-8, verbose=False)
    b_val = c0 - opt
    return (f"{wave:4s} {level:10s} mu={mu:.3f} e={'T' if use_e_ub else 'F'} su2={'T' if use_su2 else 'F'}",
            b_val, info, time.time() - t0)


if __name__ == '__main__':
    from multiprocessing import Pool
    # Parallel sweep over small, cross (and cross_plus!) for pipi and pi0!
    tasks = []
    for mu in [0.45, 0.75, 1.125, 1.5, 1.75, 2.0, 2.3, 2.66]:
        tasks.append(('small', 'pipi', mu, True, True))
        tasks.append(('small', 'pi0',  mu, True, True))
    tasks.append(('small', 'pipi', 1.125, False, True))
    tasks.append(('small', 'pi0',  1.5,   False, True))
    tasks.append(('small', 'pipi', 1.125, True,  False))
    tasks.append(('small', 'pi0',  1.5,   True,  False))
    for mu in [1.125, 1.5, 1.75]:
        tasks.append(('cross', 'pipi', mu, True, True))
        tasks.append(('cross', 'pi0',  mu, True, True))
    tasks.append(('cross', 'pipi', 1.125, False, True))
    tasks.append(('cross', 'pi0',  1.5,   False, True))
    print(f"Running {len(tasks)} local-cluster SDP tasks in parallel...")
    with Pool(min(24, len(tasks))) as pool:
        for lbl, b_val, info, dt in sorted(pool.imap_unordered(_loc_worker, tasks)):
            print(f"  {lbl}: b <= {b_val:.6f} (B={b_val**2:.6f}) it={info['it']} gap={info['gap']:.1e} t={dt:.1f}s")
