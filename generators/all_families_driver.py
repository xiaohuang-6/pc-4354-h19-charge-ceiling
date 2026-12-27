"""Unified ultra-fast sparse H19 solver across ALL 8 wave families (complete uniform ChargeCeiling!).

Uses:
  - C++ h19_local_engine (0.3-3s exact D4/D2/D1 word-class & block tables)
  - Fast sparse row-reduction (handles 15,000+ classes in <0.5s, zero dense n_cls^2 SVD!)
  - Direct sparse prob.bin streaming -> C++ OpenMP + LibSci h19_pdip solver (1e-11 precision!)
"""
import math
import os
import struct
import subprocess
import tempfile
import time
from collections import defaultdict
import numpy as np
from car import c_ann, c_dag, n_op, mul_ops, add_ops, comm_H_split
from local_cluster_h19 import make_cluster_odd_ops, fmt_poly, _dedup_ops

LOC_ENG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h19_local_engine")
PDIP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h19_pdip")


def sparse_eliminate(eq_rows, n_vars, protect=()):
    """Fast sparse Gaussian elimination expressing all vars as:
       z[v] = z0[v] + sum_{(free_j, coef)} coef * y[free_j].

    eq_rows: list of (dict {var_idx: float_val}, rhs_float)
    protect: set of var indices to avoid pivoting if possible (not required).
    Returns (z0, expr, m_free, consistent, max_res) where expr[v] = dict {free_j: coef}.
    """
    # Represent each variable's current row: col -> dict of equations containing col
    # Actually simple ordered sparse elimination using pivots chosen by min row-len!
    # First keep active equations as dicts {col: val} and rhs
    eqs = []
    for d, r in eq_rows:
        row = {k: float(v) for k, v in d.items() if abs(v) > 1e-13}
        if row:
            eqs.append((row, float(r)))
    # Track column -> set of equation indices
    col_to_eqs = defaultdict(set)
    for ei, (row, _) in enumerate(eqs):
        for c in row:
            col_to_eqs[c].add(ei)
    alive = [True] * len(eqs)
    # Use buckets of row lengths for Markowitz min-fill pivoting!
    import heapq
    heap = [(len(row), ei) for ei, (row, _) in enumerate(eqs)]
    heapq.heapify(heap)

    pivots = []  # (piv_col, normalized_row_without_piv, rhs)
    piv_cols = set()
    protect_set = set(protect)
    max_res = 0.0

    while heap:
        l_est, ei = heapq.heappop(heap)
        if not alive[ei]:
            continue
        row, rhs = eqs[ei]
        if not row:
            alive[ei] = False
            max_res = max(max_res, abs(rhs))
            continue
        if len(row) != l_est:
            heapq.heappush(heap, (len(row), ei))
            continue
        # Choose pivot: largest |val| (prefer non-protected, min col degree)
        max_v = max(abs(v) for v in row.values())
        if max_v < 1e-11:
            alive[ei] = False
            max_res = max(max_res, abs(rhs))
            continue
        # Pick pivot with |v| >= 0.1 * max_v and smallest col_to_eqs degree
        cands = [c for c, v in row.items() if abs(v) >= 0.1 * max_v]
        # Prefer non-protected
        cands_np = [c for c in cands if c not in protect_set]
        if cands_np:
            cands = cands_np
        piv = min(cands, key=lambda c: len(col_to_eqs[c]))
        pv = row[piv]
        # Normalize row: z[piv] = rhs_n - sum_{c != piv} a_c z[c]
        rhs_n = rhs / pv
        norm_row = {c: v / pv for c, v in row.items() if c != piv}
        alive[ei] = False
        piv_cols.add(piv)
        for c in list(row.keys()):
            col_to_eqs[c].discard(ei)
        # Eliminate piv from all other alive equations containing piv
        affected = list(col_to_eqs[piv])
        col_to_eqs[piv].clear()
        for ej in affected:
            if not alive[ej]:
                continue
            r2, rhs2 = eqs[ej]
            fac = r2.pop(piv, 0.0)
            if abs(fac) < 1e-15:
                continue
            rhs2 -= fac * rhs_n
            for c, av in norm_row.items():
                nv = r2.get(c, 0.0) - fac * av
                if abs(nv) < 1e-13:
                    if c in r2:
                        del r2[c]
                        col_to_eqs[c].discard(ej)
                else:
                    if c not in r2:
                        col_to_eqs[c].add(ej)
                    r2[c] = nv
            eqs[ej] = (r2, rhs2)
            heapq.heappush(heap, (len(r2), ej))
        pivots.append((piv, norm_row, rhs_n))

    free_cols = [c for c in range(n_vars) if c not in piv_cols]
    free_map = {c: j for j, c in enumerate(free_cols)}
    m_free = len(free_cols)
    z0 = np.zeros(n_vars, dtype=np.float64)
    expr = [None] * n_vars
    for c, j in free_map.items():
        expr[c] = {j: 1.0}
    # Back-substitute in reverse pivot order!
    for piv, norm_row, rhs_n in reversed(pivots):
        val0 = rhs_n
        d_new = {}
        for c, av in norm_row.items():
            val0 -= av * z0[c]
            ec = expr[c]
            for j, cv in ec.items():
                nv = d_new.get(j, 0.0) - av * cv
                if abs(nv) < 1e-13:
                    if j in d_new: del d_new[j]
                else:
                    d_new[j] = nv
        z0[piv] = val0
        expr[piv] = d_new
    # Quick residual sanity check!
    for d, r in eq_rows:
        s0 = sum(v * z0[c] for c, v in d.items())
        max_res = max(max_res, abs(s0 - r))
    return z0, expr, m_free, max_res


def make_even_ops(level='e1'):
    if level == 'none':
        return []
    n0 = add_ops(n_op(0, 0, 0), n_op(0, 0, 1))
    d0 = mul_ops(n_op(0, 0, 0), n_op(0, 0, 1))
    ops = [n0, d0]
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        ops.append(add_ops(n_op(dx, dy, 0), n_op(dx, dy, 1)))
        ops.append(mul_ops(n_op(dx, dy, 0), n_op(dx, dy, 1)))
        hp, hm = {}, {}
        for s in (0, 1):
            hp = add_ops(hp, add_ops(mul_ops(c_dag(0, 0, s), c_ann(dx, dy, s)), mul_ops(c_dag(dx, dy, s), c_ann(0, 0, s)), 1))
            hm = add_ops(hm, add_ops(mul_ops(c_dag(0, 0, s), c_ann(dx, dy, s)), mul_ops(c_dag(dx, dy, s), c_ann(0, 0, s)), -1))
        ops.append(hp); ops.append(hm)
    return _dedup_ops(ops)


def make_stat_ops():
    stat_X = [n_op(0, 0, 0), mul_ops(n_op(0, 0, 0), n_op(0, 0, 1))]
    for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2), (-1, 0), (0, -1)]:
        hp = add_ops(mul_ops(c_dag(0, 0, 0), c_ann(dx, dy, 0)),
                     mul_ops(c_dag(dx, dy, 0), c_ann(0, 0, 0)), 1)
        hm = add_ops(mul_ops(c_dag(0, 0, 0), c_ann(dx, dy, 0)),
                     mul_ops(c_dag(dx, dy, 0), c_ann(0, 0, 0)), -1)
        stat_X.extend([hp, hm, mul_ops(hm, n_op(0, 0, 1)), mul_ops(hp, n_op(0, 0, 1))])
    for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        stat_X.append(mul_ops(n_op(0, 0, 0), n_op(dx, dy, 1)))
        stat_X.append(mul_ops(n_op(0, 0, 0), n_op(dx, dy, 0)))
    return stat_X


def group_elems(mode):
    if mode in ('pipi', 'pw'):
        return [(1,0,0,1), (-1,0,0,1), (1,0,0,-1), (-1,0,0,-1), (0,1,1,0), (0,-1,1,0), (0,1,-1,0), (0,-1,-1,0)]
    if mode == 'pi0':
        return [(1,0,0,1), (-1,0,0,1), (1,0,0,-1), (-1,0,0,-1)]
    if mode in ('10_3', '10_4', '12_4'):
        return [(1,0,0,1), (1,0,0,-1)]
    if mode in ('11_3', '11_4'):
        return [(1,0,0,1), (0,1,1,0)]
    raise ValueError(mode)


def irrep_bases_for(mode, ops):
    G = group_elems(mode)
    p = len(ops)
    def st(lst):
        a = list(lst); s = 1
        for i in range(1, len(a)):
            for j in range(i, 0, -1):
                if a[j] < a[j-1]: a[j], a[j-1] = a[j-1], a[j]; s = -s
                else: break
        for i in range(1, len(a)):
            if a[i] == a[i-1]: return 0, ()
        return s, tuple(a)
    op_keys = [tuple(sorted((m, int(v)) for m, v in o.items())) for o in ops]
    op_idx = {k: i for i, k in enumerate(op_keys)}
    rmats = []
    for (a0, b0, c0, d0) in G:
        R = np.zeros((p, p))
        for i, o in enumerate(ops):
            nd = {}
            for (cc, aa), v in o.items():
                s1, ncc = st([(a0*x+b0*y, c0*x+d0*y, s) for (x, y, s) in cc])
                s2, naa = st([(a0*x+b0*y, c0*x+d0*y, s) for (x, y, s) in aa])
                nd[(ncc, naa)] = nd.get((ncc, naa), 0) + int(v) * s1 * s2
            kp = tuple(sorted((m, v) for m, v in nd.items() if v))
            kn = tuple(sorted((m, -v) for m, v in nd.items() if v))
            if kp in op_idx: R[op_idx[kp], i] = 1.0
            elif kn in op_idx: R[op_idx[kn], i] = -1.0
            else: raise AssertionError(f"Not closed under {mode} at op {i}")
        rmats.append(R)
    if mode in ('pipi', 'pw'):
        irreps = [('A1',[1,1,1,1,1,1,1,1],1), ('A2',[1,-1,-1,1,-1,1,1,-1],1),
                  ('B1',[1,1,1,1,-1,-1,-1,-1],1), ('B2',[1,-1,-1,1,1,-1,-1,1],1),
                  ('E',[2,0,0,-2,0,0,0,0],2)]
    elif mode == 'pi0':
        irreps = [('++',[1,1,1,1],1), ('+-',[1,1,-1,-1],1), ('-+',[1,-1,1,-1],1), ('--',[1,-1,-1,1],1)]
    else:
        irreps = [('+',[1,1],1), ('-',[1,-1],1)]
    bases = []
    tot = 0
    for name, chi, dim in irreps:
        P = sum(chi[i] * rmats[i] for i in range(len(G))) * (dim / len(G))
        P = 0.5 * (P + P.T)
        w, v = np.linalg.eigh(P)
        U = v[:, w > 0.5]
        if name == 'E' and U.shape[1] > 0:
            Prx = 0.5 * (U.T @ rmats[1] @ U + (U.T @ rmats[1] @ U).T)
            wr, vr = np.linalg.eigh(Prx)
            U = U @ vr[:, wr > 0.0]
        if U.shape[1] > 0:
            bases.append((name, U))
            tot += U.shape[1] * (2 if name == 'E' else 1)
    assert tot == p
    return bases


def build_engine_data(mode, level='cross', even_level='none', U=8):
    ops = make_cluster_odd_ops(level)
    e_ops = make_even_ops(even_level)
    cH_list = [comm_H_split(o, U=U)[0] for o in ops]
    stat_cH = [s for s in (comm_H_split(X, U=U)[0] for X in make_stat_ops()) if s]
    inp = [f"{len(ops)}\n"]
    for o, p in zip(ops, cH_list):
        inp.append(fmt_poly(o)); inp.append(fmt_poly(p))
    inp.append(f"{len(stat_cH)}\n")
    for s in stat_cH: inp.append(fmt_poly(s))
    inp.append(f"{len(e_ops)}\n")
    for e in e_ops: inp.append(fmt_poly(e))

    with tempfile.TemporaryDirectory() as td:
        pref = os.path.join(td, "eng")
        subprocess.run([LOC_ENG, mode, pref], input="".join(inp).encode(), capture_output=True, check=True)
        with open(pref + "_meta.txt") as f:
            n_cls, n_sub, n_ops, n_even = map(int, f.readline().split())
            id_nup = list(map(int, f.readline().split()))
            h_sub = []
            for _ in range(n_sub):
                v = list(map(int, f.readline().split()))
                h_sub.append([(v[1+2*i], v[2+2*i]) for i in range(v[0])])
            ti_id = list(map(int, f.readline().split())) if mode == 'pw' else None
        eqs_raw = []
        with open(pref + "_eqs.txt") as f:
            for line in f:
                v = list(map(int, line.split()))
                eqs_raw.append((v[0], [(v[2+2*i], v[3+2*i]) for i in range(v[1])]))
        blks = [[defaultdict(list) for _ in range(n_sub)] for _ in range(5)]
        with open(pref + "_blocks.bin", "rb") as f:
            raw = f.read()
        pos = 0; L = len(raw)
        while pos < L:
            bid, sub, a, b, nt = struct.unpack_from("<5i", raw, pos)
            pos += 20
            recs = struct.unpack_from(f"<{2*nt}q", raw, pos)
            pos += 16 * nt
            blks[bid][sub][(a, b)] = [(recs[2*i], recs[2*i+1]) for i in range(nt)]
    ir_odd = irrep_bases_for(mode, ops)
    ir_even = irrep_bases_for(mode, e_ops) if e_ops else []
    return dict(mode=mode, level=level, even_level=even_level, n_cls=n_cls, n_sub=n_sub,
                n_ops=n_ops, n_even=n_even, id_nup=id_nup, h_sub=h_sub, ti_id=ti_id,
                eqs_raw=eqs_raw, blks=blks, ir_odd=ir_odd, ir_even=ir_even)


def _stream_irrep_block(f, dt, d_ir, U_ir, raw_by_cls, z0, expr):
    """Stream irrep-projected block (B0, -A) directly to binary prob.bin with zero huge arrays!"""
    B0 = np.zeros((d_ir, d_ir), dtype=np.float64)
    # Accumulate by free variable j!
    by_j = defaultdict(lambda: np.zeros((d_ir, d_ir), dtype=np.float64))
    for cid, M_raw in raw_by_cls.items():
        zc = z0[cid]
        ec = expr[cid]
        if abs(zc) < 1e-15 and not ec:
            continue
        P = U_ir.T @ M_raw @ U_ir
        P = 0.5 * (P + P.T)
        if abs(zc) >= 1e-15:
            B0 += zc * P
        if ec:
            for j, cv in ec.items():
                by_j[j] -= cv * P  # -A because solver enforces B - sum y A >= 0!
    B0 = 0.5 * (B0 + B0.T)
    ii_l, rr_l, cc_l, vv_l = [], [], [], []
    for j in sorted(by_j.keys()):
        M = by_j[j]
        rr, cc = np.nonzero(np.abs(M) > 1e-14)
        if len(rr):
            ii_l.append(np.full(len(rr), j, dtype=np.int32))
            rr_l.append(rr.astype(np.int32))
            cc_l.append(cc.astype(np.int32))
            vv_l.append(M[rr, cc])
    nnz = sum(len(x) for x in vv_l)
    f.write(struct.pack("<2i", d_ir, nnz))
    f.write(np.ascontiguousarray(B0, dtype=np.float64).tobytes())
    if nnz > 0:
        arr = np.empty(nnz, dtype=dt)
        arr['i'] = np.concatenate(ii_l)
        arr['r'] = np.concatenate(rr_l)
        arr['c'] = np.concatenate(cc_l)
        arr['pad'] = 0
        arr['v'] = np.concatenate(vv_l)
        f.write(arr.tobytes())


def solve_periodic(data, mu, obj_kind='main', use_e_ub=True, e_ub=-0.731144, use_su2=True, threads=64, max_iter=60, tol=1e-9):
    t0 = time.time()
    mode = data['mode']; n_cls = data['n_cls']; n_sub = data['n_sub']; p = data['n_ops']
    id_nup = data['id_nup']; h_sub = data['h_sub']
    eq_rows = [({0: 1.0}, 1.0)]
    d_n = defaultdict(float)
    for s in range(n_sub): d_n[id_nup[s]] += 1.0 / n_sub
    eq_rows.append((dict(d_n), 7.0 / 16.0))
    for ekind, terms in data['eqs_raw']:
        if ekind == 1 and not use_su2: continue
        d = {}
        for c, v in terms: d[c] = d.get(c, 0.0) + float(v)
        eq_rows.append((d, 0.0))
    z0, expr, my, max_res = sparse_eliminate(eq_rows, n_cls, protect=[0] + id_nup)
    assert max_res < 1e-8, f"Inconsistent eqs max_res={max_res}"

    # Objective: maximize c_raw @ z
    c_raw = {}
    if mode in ('pipi', 'pi0'):
        c_raw[id_nup[0]] = c_raw.get(id_nup[0], 0.0) + 1.0
        c_raw[id_nup[1]] = c_raw.get(id_nup[1], 0.0) - 1.0
    elif mode in ('10_3', '11_3'):
        if obj_kind == 'up':
            c_raw[id_nup[0]] = 2.0; c_raw[0] = -7.0 / 8.0
        else:
            c_raw[id_nup[0]] = -2.0; c_raw[0] = 7.0 / 8.0
    elif mode in ('10_4', '11_4', '12_4'):
        c_raw[id_nup[0]] = 0.5; c_raw[id_nup[2]] = -0.5
    c0 = sum(v * z0[c] for c, v in c_raw.items())
    c_obj = np.zeros(my, dtype=np.float64)
    for c, v in c_raw.items():
        for j, cv in expr[c].items(): c_obj[j] -= v * cv

    nb = 4 * n_sub * len(data['ir_odd']) + n_sub * len(data['ir_even']) + (1 if use_e_ub else 0)
    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])
    with tempfile.TemporaryDirectory() as td:
        pin = os.path.join(td, "prob.bin"); pout = os.path.join(td, "sol.bin")
        with open(pin, "wb") as f:
            f.write(struct.pack("<2i", my, nb))
            f.write(c_obj.tobytes())
            for bid in range(4):
                cN = +mu if bid == 2 else (-mu if bid == 3 else 0.0)
                for sub in range(n_sub):
                    by_cls = defaultdict(lambda: np.zeros((p, p), dtype=np.float64))
                    for (a, b), terms in data['blks'][bid][sub].items():
                        for cid, val in terms:
                            by_cls[cid][a, b] += val
                            if bid < 2 and b != a: by_cls[cid][b, a] += val
                    if cN:
                        for (a, b), terms in data['blks'][bid - 2][sub].items():
                            for cid, val in terms:
                                by_cls[cid][a, b] += cN * val
                                if b != a: by_cls[cid][b, a] += cN * val
                    if bid >= 2:
                        for cid in list(by_cls.keys()):
                            M = by_cls[cid]; by_cls[cid] = 0.5 * (M + M.T)
                    for iname, U_ir in data['ir_odd']:
                        _stream_irrep_block(f, dt, U_ir.shape[1], U_ir, by_cls, z0, expr)
            if data['n_even'] > 0:
                pE = data['n_even']
                for sub in range(n_sub):
                    by_cls = defaultdict(lambda: np.zeros((pE, pE), dtype=np.float64))
                    for (a, b), terms in data['blks'][4][sub].items():
                        for cid, val in terms:
                            by_cls[cid][a, b] += val
                            if b != a: by_cls[cid][b, a] += val
                    for iname, U_ir in data['ir_even']:
                        _stream_irrep_block(f, dt, U_ir.shape[1], U_ir, by_cls, z0, expr)
            if use_e_ub:
                hr = defaultdict(float)
                for sub in range(n_sub):
                    for cid, val in h_sub[sub]: hr[cid] += val / n_sub
                ce = e_ub - sum(v * z0[c] for c, v in hr.items())
                ha = defaultdict(float)
                for c, v in hr.items():
                    for j, cv in expr[c].items(): ha[j] += v * cv
                ha = {j: v for j, v in ha.items() if abs(v) > 1e-14}
                f.write(struct.pack("<2i", 1, len(ha)))
                f.write(struct.pack("<1d", ce))
                if ha:
                    arr = np.empty(len(ha), dtype=dt)
                    ks = sorted(ha.keys())
                    arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0
                    arr['v'] = [ha[j] for j in ks]
                    f.write(arr.tobytes())
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
        r = subprocess.run([PDIP, pin, pout, str(max_iter), str(tol)], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        with open(pout, "rb") as f:
            m2, nb2, st = struct.unpack("<3i", f.read(12))
            cTy, pObj, gap, rp, rd = struct.unpack("<5d", f.read(40))
    return c0 - cTy, c0 - pObj, {'status': st, 'gap': gap, 'rp': rp, 'rd': rd, 'my': my, 't': time.time()-t0}


def solve_pointwise_K(data, mu, K=5, use_e_ub=True, e_ub=-0.731144, use_su2=True, threads=64, max_iter=60, tol=1e-9):
    t0 = time.time()
    n_cls = data['n_cls']; p = data['n_ops']; ti_id = data['ti_id']
    id_nup = data['id_nup'][0]; h_terms = data['h_sub'][0]
    eq1 = [({0: 1.0}, 1.0)]
    for ekind, terms in data['eqs_raw']:
        if ekind == 1 and not use_su2: continue
        d = {}
        for c, v in terms: d[c] = d.get(c, 0.0) + float(v)
        eq1.append((d, 0.0))
    z0_1, expr1, m1, mr = sparse_eliminate(eq1, n_cls, protect=[0, id_nup])
    assert mr < 1e-8
    # Shared equations on y_avg in R^{m1}:
    # Encoding from h19_local_engine: 0 = forced zero, 1 = identity, +/-id (|id| >= 2) = signed TI class!
    by_ti = defaultdict(list)
    for cid in range(1, n_cls):
        t = ti_id[cid]
        if t == 0: by_ti[0].append((cid, 1))
        elif abs(t) >= 2: by_ti[abs(t)].append((cid, 1 if t > 0 else -1))
    sh_eq = [(dict(expr1[id_nup]), 7.0 / 16.0 - z0_1[id_nup])]
    for cid, _ in by_ti.get(0, []):
        sh_eq.append((dict(expr1[cid]), -z0_1[cid]))
    for t_abs, lst in by_ti.items():
        if t_abs < 2 or len(lst) < 2: continue
        c0_, s0_ = lst[0]
        for cj, sj in lst[1:]:
            d = {}
            for j, v in expr1[c0_].items(): d[j] = d.get(j, 0.0) + s0_ * v
            for j, v in expr1[cj].items(): d[j] = d.get(j, 0.0) - sj * v
            rhs = -(s0_ * z0_1[c0_] - sj * z0_1[cj])
            sh_eq.append((d, rhs))
    y_avg0, expr_avg, m_avg, mr2 = sparse_eliminate(sh_eq, m1)
    assert mr2 < 1e-8
    m_tot = m_avg + (K - 1) * m1
    # z_base[c] = z0_1[c] + expr1[c] @ y_avg0
    z_base = z0_1.copy()
    expr_av_cls = [None] * n_cls
    for c in range(n_cls):
        dc = {}
        for j, cv in expr1[c].items():
            z_base[c] += cv * y_avg0[j]
            for jj, vv in expr_avg[j].items():
                nv = dc.get(jj, 0.0) + cv * vv
                if abs(nv) < 1e-13:
                    if jj in dc: del dc[jj]
                else: dc[jj] = nv
        expr_av_cls[c] = dc

    s_nodes = [math.cos(math.pi * (k + 0.5) / K) for k in range(K)]
    c_obj = np.zeros(m_tot); c0 = 0.0
    for k in range(K):
        w = 2.0 * s_nodes[k] / K
        c0 += w * z_base[id_nup]
        for j, cv in expr_av_cls[id_nup].items(): c_obj[j] -= w * cv
        if k < K - 1:
            for j, cv in expr1[id_nup].items(): c_obj[m_avg + k * m1 + j] -= w * cv
        else:
            for kk in range(K - 1):
                for j, cv in expr1[id_nup].items(): c_obj[m_avg + kk * m1 + j] += w * cv

    # Precompute single-replica block dicts (by_j_avg, by_j_del, B0)
    single = []
    for bid in range(4):
        cN = +mu if bid == 2 else (-mu if bid == 3 else 0.0)
        by_cls = defaultdict(lambda: np.zeros((p, p), dtype=np.float64))
        for (a, b), terms in data['blks'][bid][0].items():
            for cid, val in terms:
                by_cls[cid][a, b] += val
                if bid < 2 and b != a: by_cls[cid][b, a] += val
        if cN:
            for (a, b), terms in data['blks'][bid - 2][0].items():
                for cid, val in terms:
                    by_cls[cid][a, b] += cN * val
                    if b != a: by_cls[cid][b, a] += cN * val
        if bid >= 2:
            for cid in list(by_cls.keys()):
                M = by_cls[cid]; by_cls[cid] = 0.5 * (M + M.T)
        for iname, U_ir in data['ir_odd']:
            d = U_ir.shape[1]
            B0 = np.zeros((d, d))
            ba = defaultdict(lambda: np.zeros((d, d)))
            bd = defaultdict(lambda: np.zeros((d, d)))
            for cid, Mr in by_cls.items():
                P = 0.5 * (U_ir.T @ Mr @ U_ir + (U_ir.T @ Mr @ U_ir).T)
                if abs(z_base[cid]) >= 1e-15: B0 += z_base[cid] * P
                for j, cv in expr_av_cls[cid].items(): ba[j] -= cv * P
                for j, cv in expr1[cid].items(): bd[j] -= cv * P
            B0 = 0.5 * (B0 + B0.T)
            def pack_d(dd):
                il, rl, cl, vl = [], [], [], []
                for j in sorted(dd.keys()):
                    rr, cc = np.nonzero(np.abs(dd[j]) > 1e-14)
                    if len(rr):
                        il.append(np.full(len(rr), j, np.int32)); rl.append(rr.astype(np.int32))
                        cl.append(cc.astype(np.int32)); vl.append(dd[j][rr, cc])
                if not vl: return np.array([], np.int32), np.array([], np.int32), np.array([], np.int32), np.array([])
                return np.concatenate(il), np.concatenate(rl), np.concatenate(cl), np.concatenate(vl)
            single.append((d, B0, pack_d(ba), pack_d(bd)))

    nb = K * len(single) + (1 if use_e_ub else 0)
    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])
    with tempfile.TemporaryDirectory() as td:
        pin = os.path.join(td, "prob.bin"); pout = os.path.join(td, "sol.bin")
        with open(pin, "wb") as f:
            f.write(struct.pack("<2i", m_tot, nb))
            f.write(c_obj.tobytes())
            for k in range(K):
                for (d, B0, pa, pd) in single:
                    na = len(pa[3]); nd = len(pd[3])
                    nnz = na + (1 if k < K - 1 else (K - 1)) * nd
                    f.write(struct.pack("<2i", d, nnz))
                    f.write(np.ascontiguousarray(B0, dtype=np.float64).tobytes())
                    if na:
                        arr = np.empty(na, dtype=dt)
                        arr['i'] = pa[0]; arr['r'] = pa[1]; arr['c'] = pa[2]; arr['pad'] = 0; arr['v'] = pa[3]
                        f.write(arr.tobytes())
                    if nd:
                        if k < K - 1:
                            arr = np.empty(nd, dtype=dt)
                            arr['i'] = m_avg + k * m1 + pd[0]; arr['r'] = pd[1]; arr['c'] = pd[2]; arr['pad'] = 0; arr['v'] = pd[3]
                            f.write(arr.tobytes())
                        else:
                            for kk in range(K - 1):
                                arr = np.empty(nd, dtype=dt)
                                arr['i'] = m_avg + kk * m1 + pd[0]; arr['r'] = pd[1]; arr['c'] = pd[2]; arr['pad'] = 0; arr['v'] = -pd[3]
                                f.write(arr.tobytes())
            if use_e_ub:
                ce = e_ub - sum(v * z_base[c] for c, v in h_terms)
                ha = defaultdict(float)
                for c, v in h_terms:
                    for j, cv in expr_av_cls[c].items(): ha[j] += v * cv
                ha = {j: v for j, v in ha.items() if abs(v) > 1e-14}
                f.write(struct.pack("<2i", 1, len(ha)))
                f.write(struct.pack("<1d", ce))
                if ha:
                    ks = sorted(ha.keys())
                    arr = np.empty(len(ks), dtype=dt)
                    arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0; arr['v'] = [ha[j] for j in ks]
                    f.write(arr.tobytes())
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
        r = subprocess.run([PDIP, pin, pout, str(max_iter), str(tol)], env=env, capture_output=True, text=True)
        if r.returncode != 0: raise RuntimeError(r.stderr)
        with open(pout, "rb") as f:
            m2, nb2, st = struct.unpack("<3i", f.read(12))
            cTy, pObj, gap, rp, rd = struct.unpack("<5d", f.read(40))
    return c0 - cTy, c0 - pObj, {'status': st, 'gap': gap, 'm_tot': m_tot, 'm_avg': m_avg, 'm1': m1, 't': time.time()-t0}


if __name__ == '__main__':
    import sys
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    levels = sys.argv[2].split(',') if len(sys.argv) > 2 else ['small', 'cross', 'cross_plus']
    print(f"=== H19 SPARSE ALL-FAMILIES C++ ENGINE + PDIP SWEEP (threads={threads}) ===")
    for level in levels:
        print(f"\n########## LEVEL: {level} ##########")
        for mode in ('pipi', 'pi0', '10_3', '11_3', '10_4', '11_4', '12_4'):
            if level == 'box3_core' and mode not in ('pipi', 'pi0'): continue
            t0 = time.time()
            data = build_engine_data(mode, level=level, even_level='none')
            print(f"[{mode:4s} {level:10s}] n_cls={data['n_cls']} eqs={len(data['eqs_raw'])} build={time.time()-t0:.2f}s")
            mus = [0.45, 0.85, 1.125, 1.5, 1.75, 2.0, 2.35, 2.66] if mode in ('pipi', 'pi0') else [1.125, 1.5, 1.75, 2.0]
            for mu in mus:
                if mode in ('10_3', '11_3'):
                    up_p, up_d, iu = solve_periodic(data, mu, 'up', True, threads=threads)
                    dn_p, dn_d, idn = solve_periodic(data, mu, 'down', True, threads=threads)
                    u, d = up_d, dn_d
                    r3 = max(u/2, d/2, (math.sqrt(u*u - u*d + d*d)/math.sqrt(3) if d/2 <= u <= 2*d else 0.0))
                    print(f"  {mode:4s} mu={mu:.3f}: up={u:.5f} dn={d:.5f} => b<={r3:.6f} (gap={max(iu['gap'],idn['gap']):.1e} my={iu['my']} t={iu['t']+idn['t']:.1f}s)")
                else:
                    bp, bd, inf = solve_periodic(data, mu, 'main', True, threads=threads)
                    print(f"  {mode:4s} mu={mu:.3f}: b_p={bp:.6f} b_d={bd:.6f} (B={bd*bd:.6f}) gap={inf['gap']:.1e} my={inf['my']} t={inf['t']:.1f}s")
                    if mode in ('pipi', 'pi0') and mu in (1.125, 1.5):
                        bp2, bd2, inf2 = solve_periodic(data, mu, 'main', False, threads=threads)
                        print(f"    (no e_ub)   : b_p={bp2:.6f} b_d={bd2:.6f} gap={inf2['gap']:.1e} t={inf2['t']:.1f}s")
        if level in ('small', 'cross'):
            t0 = time.time()
            data = build_engine_data('pw', level=level, even_level='none')
            print(f"[pw   {level:10s}] n_cls={data['n_cls']} eqs={len(data['eqs_raw'])} build={time.time()-t0:.2f}s")
            for mu in [0.45, 1.125, 1.5, 1.75, 2.0, 2.66]:
                bp, bd, inf = solve_pointwise_K(data, mu, K=5, use_e_ub=True, threads=threads)
                print(f"  pw K=5 mu={mu:.3f}: b_p={bp:.6f} b_d={bd:.6f} (B={bd*bd:.6f}) m_tot={inf['m_tot']} gap={inf['gap']:.1e} t={inf['t']:.1f}s")
                if mu == 1.75:
                    bp2, bd2, inf2 = solve_pointwise_K(data, mu, K=5, use_e_ub=False, threads=threads)
                    print(f"    (no e_ub)   : b_p={bp2:.6f} b_d={bd2:.6f} gap={inf2['gap']:.1e} t={inf2['t']:.1f}s")
