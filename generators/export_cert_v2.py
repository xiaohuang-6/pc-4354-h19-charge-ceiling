"""Full exact integer-factor certificate exporter v2 for PC-4354 Block H19.

Supports:
  - All periodic modes including exact site-centered D2/D2_diag modes (10_3s, 11_3s, 10_4s, 11_4s, 12_4s)
  - Optional exact SU(2) multipliers (from <prefix>_su2_gens.txt)
  - degree=0 (single mu)
  - degree=2 (fixed-endpoint OR joint Bernstein interval with affine e_ub_interval = [E0, E1])
  - degree=3 (joint cross-term [[P0, Q], [Q^T, P1]] >= 0 Bernstein interval with affine e_ub_interval)
  - mode='pw' (pointwise K-knot shared-Theta cert + exact Chebyshev-Bernstein majorants for all J>=5 & J=4!)
"""
import gzip
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from collections import defaultdict
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import linprog

from car import comm_H_split
from local_cluster_h19 import make_cluster_odd_ops, fmt_poly
import all_families_driver as af
import verify_h19_exact as vx
import pw_majorant as pwm

LOC_ENG_V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h19_local_engine_v2")


def op_to_spec(op):
    terms = []
    for (cc, aa), v in sorted(op.items()):
        assert v.denominator == 1
        gens = [[0, s, x, y] for (x, y, s) in cc] + [[1, s, x, y] for (x, y, s) in aa]
        terms.append([int(v), gens])
    return terms


def group_elems_v2(mode):
    if mode in ('pipi', 'pw'):
        return [(1,0,0,1), (-1,0,0,1), (1,0,0,-1), (-1,0,0,-1), (0,1,1,0), (0,-1,1,0), (0,1,-1,0), (0,-1,-1,0)]
    if mode in ('pi0', '10_3s', '10_4s', '12_4s'):
        return [(1,0,0,1), (-1,0,0,1), (1,0,0,-1), (-1,0,0,-1)]
    if mode in ('11_3s', '11_4s'):
        return [(1,0,0,1), (0,1,1,0), (-1,0,0,-1), (0,-1,-1,0)]
    if mode in ('10_3', '10_4', '12_4'):
        return [(1,0,0,1), (1,0,0,-1)]
    if mode in ('11_3', '11_4'):
        return [(1,0,0,1), (0,1,1,0)]
    raise ValueError(mode)


def irrep_bases_v2(mode, ops):
    G = group_elems_v2(mode)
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
    elif len(G) == 4:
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


def build_engine_v2(mode, level):
    ops = make_cluster_odd_ops(level)
    cH_list = [comm_H_split(o, U=8)[0] for o in ops]
    stat_X_raw = af.make_stat_ops()
    stat_pairs = [(X, comm_H_split(X, U=8)[0]) for X in stat_X_raw]
    stat_pairs = [(X, cH) for X, cH in stat_pairs if cH]
    stat_X = [X for X, _ in stat_pairs]
    stat_cH = [cH for _, cH in stat_pairs]

    inp = [f"{len(ops)}\n"]
    for o, co in zip(ops, cH_list):
        inp.append(fmt_poly(o)); inp.append(fmt_poly(co))
    inp.append(f"{len(stat_cH)}\n")
    for s in stat_cH: inp.append(fmt_poly(s))
    inp.append("0\n")

    with tempfile.TemporaryDirectory() as td:
        pref = os.path.join(td, "eng")
        subprocess.run([LOC_ENG_V2, mode, pref], input="".join(inp).encode(), capture_output=True, check=True)
        with open(pref + "_meta.txt") as f:
            n_cls, n_sub, n_ops, n_even, n_act_sub = map(int, f.readline().split())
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
        su2_gens = []
        with open(pref + "_su2_gens.txt") as f:
            for line in f:
                v = list(map(int, line.split()))
                s, n = v[0], v[1]
                As = [[v[2+4*i], v[3+4*i], v[4+4*i], v[5+4*i]] for i in range(n)]
                su2_gens.append({"sub": s, "As": As})
        blks = [[defaultdict(list) for _ in range(n_act_sub)] for _ in range(4)]
        with open(pref + "_blocks.bin", "rb") as f:
            raw = f.read()
        pos = 0
        while pos < len(raw):
            bid, sub, a, b, nt = struct.unpack_from("<5i", raw, pos)
            pos += 20
            recs = struct.unpack_from(f"<{2*nt}q", raw, pos)
            pos += 16 * nt
            if bid < 4:
                blks[bid][sub][(a, b)] = [(recs[2*i], recs[2*i+1]) for i in range(nt)]
        cls_list = []
        with open(pref + "_classes.txt") as f:
            for line in f:
                v = list(map(int, line.split()))
                sub, n = v[0], v[1]
                mon = tuple((v[2+4*i], v[3+4*i], v[4+4*i], v[5+4*i]) for i in range(n))
                cls_list.append((sub, mon))
    ir_odd = irrep_bases_v2(mode, ops)
    _sub1_mode = {'10_3s': '10_3', '11_3s': '11_3', '10_4s': '10_4', '11_4s': '11_4', '12_4s': '12_4'}.get(mode)
    ir_sub1 = irrep_bases_v2(_sub1_mode, ops) if _sub1_mode is not None else ir_odd
    ir_by_sub = [ir_sub1 if s == 1 else ir_odd for s in range(n_act_sub)]
    return dict(mode=mode, level=level, ops=ops, stat_X=stat_X, stat_cH=stat_cH,
                n_cls=n_cls, n_sub=n_sub, n_act_sub=n_act_sub, n_ops=n_ops,
                id_nup=id_nup, h_sub=h_sub, ti_id=ti_id, eqs_raw=eqs_raw,
                su2_gens=su2_gens, blks=blks, cls_list=cls_list, ir_odd=ir_odd, ir_by_sub=ir_by_sub)


def _round_psd_to_int(Pmat, S, drop_tol=1e-11):
    Pmat = 0.5 * (Pmat + Pmat.T)
    w, v = np.linalg.eigh(Pmat)
    keep = w > drop_tol * max(1.0, float(np.max(w)))
    if not np.any(keep):
        return None, None
    U_f = v[:, keep] * np.sqrt(w[keep])[None, :]
    U_int = np.rint(U_f * S).astype(object)
    nz_cols = [k for k in range(U_int.shape[1]) if any(int(U_int[a, k]) != 0 for a in range(Pmat.shape[0]))]
    if not nz_cols:
        return None, None
    U_list = [[int(U_int[a, k]) for k in nz_cols] for a in range(Pmat.shape[0])]
    U_r = np.array(U_list, dtype=np.float64) / float(S)
    return U_list, U_r @ U_r.T


def _f2str(x, S_m):
    num = int(round(float(x) * S_m))
    return "0" if num == 0 else str(Fraction(num, S_m))


def _build_neutral_cols_periodic(data, use_su2):
    """Build exact sparse column dicts (over class ids 0..n_cls-1) for:
       [nu (mean_n), stat (n_sub * len(stat_cH)), su2 (if use_su2 else 0)].
       NOTE: uses verify_h19_exact.canonicalize_mon to guarantee 100% index alignment!
    """
    mode = data['mode']; n_cls = data['n_cls']; n_sub = data['n_sub']
    cache_v = {}
    cls_key_to_cid = {}
    for cid, (sub_c, mon_c) in enumerate(data['cls_list']):
        cc = tuple((x, y, s) for (t, s, x, y) in mon_c if t == 0)
        aa = tuple((x, y, s) for (t, s, x, y) in mon_c if t == 1)
        ck, cs = vx.canonicalize_mon((cc, aa), sub_c, mode, cache_v)
        assert ck is not None and cs in (1, -1)
        cls_key_to_cid[ck] = (cid, cs)

    d_n = defaultdict(float)
    for s in range(n_sub):
        d_n[data['id_nup'][s]] += 2.0 / n_sub
    cols = [dict(d_n)]
    for s in range(n_sub):
        for st_op in data['stat_cH']:
            cd = defaultdict(float)
            for m, v in st_op.items():
                ck, cs = vx.canonicalize_mon(m, s, mode, cache_v)
                if ck is not None and ck in cls_key_to_cid:
                    cid, cs2 = cls_key_to_cid[ck]
                    cd[cid] += float(v) * cs * cs2
            cols.append(dict(cd))
    su2_ops_out = []
    if use_su2:
        su2_eqs = [t for ek, t in data['eqs_raw'] if ek == 1]
        assert len(su2_eqs) == len(data['su2_gens'])
        su2_ops_out = data['su2_gens']
        for terms in su2_eqs:
            cd = defaultdict(float)
            for cid, val in terms:
                cd[cid] += float(val)
            cols.append(dict(cd))
    # Build scipy CSC matrix over rows c = 1..n_cls-1
    rr, cc, vv = [], [], []
    for j, cd in enumerate(cols):
        for cid, val in cd.items():
            if cid >= 1 and abs(val) > 0:
                rr.append(cid - 1); cc.append(j); vv.append(val)
    A_sp = sp.csc_matrix((vv, (rr, cc)), shape=(n_cls - 1, len(cols)))
    return A_sp, su2_ops_out, n_sub * len(data['stat_cH']), len(su2_ops_out)


def _solve_mults_sparse(A_sp, R0, n_stat_tot, n_su2_tot, S_m, n_cls):
    b_ls = np.zeros(n_cls - 1)
    for c in range(1, n_cls):
        b_ls[c - 1] = -R0.get(c, 0.0)
    # Use lsqr with tight tolerance (works cleanly even for n_cls = 15,000+!)
    sol = spla.lsqr(A_sp, b_ls, atol=1e-13, btol=1e-13, iter_lim=5000)[0]
    nu_s = _f2str(sol[0], S_m)
    stat_s = [_f2str(sol[1 + j], S_m) for j in range(n_stat_tot)]
    su2_s = [_f2str(sol[1 + n_stat_tot + j], S_m) for j in range(n_su2_tot)]
    return nu_s, stat_s, su2_s


def _raw_by_cls(data, bid, sub, mu_val):
    p = data['n_ops']
    by_cls = defaultdict(lambda: np.zeros((p, p), dtype=np.float64))
    for (a, b), terms in data['blks'][bid][sub].items():
        for cid, val in terms:
            by_cls[cid][a, b] += val
            if bid < 2 and b != a:
                by_cls[cid][b, a] += val
    if bid >= 2 and mu_val != 0.0:
        cN = +mu_val if bid == 2 else -mu_val
        for (a, b), terms in data['blks'][bid - 2][sub].items():
            for cid, val in terms:
                by_cls[cid][a, b] += cN * val
                if b != a:
                    by_cls[cid][b, a] += cN * val
    if bid >= 2:
        for cid in list(by_cls.keys()):
            M = by_cls[cid]
            by_cls[cid] = 0.5 * (M + M.T)
    return by_cls


def _accum_Pr_into_cls(data, Pr, bid, sub, mu_val, cls_acc, scale=1.0):
    cN = (+mu_val if bid == 2 else (-mu_val if bid == 3 else 0.0))
    for (a, b), terms in data['blks'][bid][sub].items():
        pab = scale * (Pr[a, b] if bid >= 2 else (Pr[a, b] if a == b else 2.0 * Pr[a, b]))
        if pab == 0.0:
            continue
        for cid, val in terms:
            cls_acc[cid] += pab * val
    if bid >= 2 and cN != 0.0:
        for (a, b), terms in data['blks'][bid - 2][sub].items():
            pab = scale * cN * (Pr[a, b] if a == b else 2.0 * Pr[a, b])
            if pab == 0.0:
                continue
            for cid, val in terms:
                cls_acc[cid] += pab * val


def _obj_raw(data, obj_kind):
    mode = data['mode']; id_nup = data['id_nup']
    c_raw = {}
    if mode in ('pipi', 'pi0'):
        c_raw[id_nup[0]] = 1.0; c_raw[id_nup[1]] = -1.0
    elif mode in ('10_3', '10_3s', '11_3', '11_3s'):
        if obj_kind == 'up':
            c_raw[id_nup[0]] = 2.0; c_raw[0] = -7.0 / 8.0
        else:
            c_raw[id_nup[0]] = -2.0; c_raw[0] = 7.0 / 8.0
    elif mode in ('10_4', '10_4s', '11_4', '11_4s', '12_4', '12_4s'):
        if obj_kind == 'up':
            c_raw[id_nup[0]] = 2.0; c_raw[0] = -7.0 / 8.0
        elif obj_kind == 'down':
            c_raw[id_nup[0]] = -2.0; c_raw[0] = 7.0 / 8.0
        else:
            c_raw[id_nup[0]] = 0.5; c_raw[id_nup[2]] = -0.5
    else:
        raise ValueError(mode)
    return c_raw


def _eliminate_periodic(data, use_su2):
    eq_rows = [({0: 1.0}, 1.0)]
    d_n = defaultdict(float)
    for s in range(data['n_sub']):
        d_n[data['id_nup'][s]] += 1.0 / data['n_sub']
    eq_rows.append((dict(d_n), 7.0 / 16.0))
    for ek, terms in data['eqs_raw']:
        if ek == 1 and not use_su2:
            continue
        dd = {}
        for c, v in terms:
            dd[c] = dd.get(c, 0.0) + float(v)
        eq_rows.append((dd, 0.0))
    z0, expr, my, max_res = af.sparse_eliminate(eq_rows, data['n_cls'], protect=[0] + data['id_nup'])
    assert max_res < 1e-8
    return z0, expr, my


def _run_pdip_solve(pin, pout, threads, max_iter, tol):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
    r = subprocess.run([af.PDIP, pin, pout, str(max_iter), str(tol)], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    with open(pout, "rb") as f:
        m2, nb2, st = struct.unpack("<3i", f.read(12))
        cTy, pObj, gap, rp, rd = struct.unpack("<5d", f.read(40))
        y = np.frombuffer(f.read(8 * m2), dtype=np.float64).copy()
        X_list = []
        for _ in range(nb2):
            d = struct.unpack("<i", f.read(4))[0]
            X_list.append(np.frombuffer(f.read(8 * d * d), dtype=np.float64).reshape(d, d).copy())
    return cTy, pObj, gap, rp, rd, st, y, X_list


def _pack_triplets(dt, by_j, offset_j=0, scale=1.0):
    il, rl, cl, vl = [], [], [], []
    for j in sorted(by_j.keys()):
        M = by_j[j] * scale
        rr, cc = np.nonzero(np.abs(M) > 1e-14)
        if len(rr):
            il.append(np.full(len(rr), offset_j + j, dtype=np.int32))
            rl.append(rr.astype(np.int32)); cl.append(cc.astype(np.int32)); vl.append(M[rr, cc])
    if not vl:
        return None
    arr = np.empty(sum(len(x) for x in vl), dtype=dt)
    arr['i'] = np.concatenate(il); arr['r'] = np.concatenate(rl)
    arr['c'] = np.concatenate(cl); arr['pad'] = 0; arr['v'] = np.concatenate(vl)
    return arr


def export_periodic_deg0_or_deg2(data, mu0_f, mu1_f, obj_kind='main', e0_f=None, e1_f=None,
                                 use_su2=False, scale_bits=20, mult_bits=24, threads=1,
                                 max_iter=60, tol=1e-9, neutral_cache=None):
    """Export degree=0 (mu0==mu1) or degree=2 (fixed-endpoint, e0==e1 or None) periodic cert!"""
    assert mu0_f <= mu1_f
    if e0_f is not None and e1_f is not None and mu0_f < mu1_f:
        assert e0_f == e1_f, "Use degree=3 joint (or equal e0=e1=max(E_ub)) for affine E_ub!"
    e_ub_f = e0_f
    use_e_ub = (e_ub_f is not None)
    e_ub_val = float(e_ub_f) if use_e_ub else 0.0
    n_sub = data['n_sub']; n_act = data['n_act_sub']; p = data['n_ops']; n_cls = data['n_cls']
    z0, expr, my = _eliminate_periodic(data, use_su2)
    c_raw_base = _obj_raw(data, obj_kind)
    if neutral_cache is None:
        A_sp, su2_ops_out, n_stat_tot, n_su2_tot = _build_neutral_cols_periodic(data, use_su2)
    else:
        A_sp, su2_ops_out, n_stat_tot, n_su2_tot = neutral_cache
    S = 1 << scale_bits; S_m = 1 << mult_bits
    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])

    def solve_one(mu_val, fixed_K_cls=None):
        c_raw = dict(c_raw_base)
        if fixed_K_cls is not None:
            for c, v in fixed_K_cls.items():
                c_raw[c] = c_raw.get(c, 0.0) + float(v)
        c0 = sum(v * z0[c] for c, v in c_raw.items())
        c_obj = np.zeros(my)
        for c, v in c_raw.items():
            for j, cv in expr[c].items(): c_obj[j] -= v * cv
        bids = [0, 1] if fixed_K_cls is not None else [0, 1, 2, 3]
        nb = len(bids) * n_act * len(data['ir_odd']) + (1 if use_e_ub else 0)
        blk_meta = []
        with tempfile.TemporaryDirectory() as td:
            pin = os.path.join(td, "prob.bin"); pout = os.path.join(td, "sol.bin")
            with open(pin, "wb") as f:
                f.write(struct.pack("<2i", my, nb))
                f.write(c_obj.tobytes())
                for bid in bids:
                    for sub in range(n_act):
                        by_cls = _raw_by_cls(data, bid, sub, mu_val)
                        for iname, U_ir in data['ir_odd']:
                            af._stream_irrep_block(f, dt, U_ir.shape[1], U_ir, by_cls, z0, expr)
                            blk_meta.append((bid, sub, iname, U_ir))
                if use_e_ub:
                    hr = defaultdict(float)
                    for s in range(n_sub):
                        for cid, val in data['h_sub'][s]: hr[cid] += val / n_sub
                    ce = e_ub_val - sum(v * z0[c] for c, v in hr.items())
                    ha = defaultdict(float)
                    for c, v in hr.items():
                        for j, cv in expr[c].items(): ha[j] += v * cv
                    ha = {j: v for j, v in ha.items() if abs(v) > 1e-14}
                    f.write(struct.pack("<2i", 1, len(ha)))
                    f.write(struct.pack("<1d", ce))
                    if ha:
                        ks = sorted(ha.keys())
                        arr = np.empty(len(ks), dtype=dt)
                        arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0; arr['v'] = [ha[j] for j in ks]
                        f.write(arr.tobytes())
            cTy, pObj, gap, rp, rd, st, y, X_list = _run_pdip_solve(pin, pout, threads, max_iter, tol)
        P_by_bs = defaultdict(lambda: np.zeros((p, p)))
        for (bid, sub, iname, U_ir), Xk in zip(blk_meta, X_list[:len(blk_meta)]):
            Xk = 0.5 * (Xk + Xk.T)
            P_by_bs[(bid, sub)] += U_ir @ Xk @ U_ir.T
        cert_blocks = []
        Pr_map = {}
        cls_acc = defaultdict(float)
        for (bid, sub), Pmat in sorted(P_by_bs.items()):
            U_list, Pr = _round_psd_to_int(Pmat, S)
            if U_list is None:
                continue
            cert_blocks.append({"bid": bid, "sub": sub, "scale": S, "U": U_list})
            Pr_map[(bid, sub)] = Pr
            _accum_Pr_into_cls(data, Pr, bid, sub, mu_val, cls_acc)
        if fixed_K_cls is not None:
            for c, v in fixed_K_cls.items():
                cls_acc[c] += float(v)
        lam_e_f = max(0.0, float(X_list[-1][0, 0])) if use_e_ub else 0.0
        lam_s = _f2str(lam_e_f, S_m) if use_e_ub else "0"
        lam_r = float(Fraction(lam_s))
        R0 = defaultdict(float)
        for c, v in c_raw_base.items(): R0[c] += v
        for c, v in cls_acc.items(): R0[c] += v
        if lam_r > 0:
            for s in range(n_sub):
                for cid, val in data['h_sub'][s]: R0[cid] -= lam_r * val / n_sub
        nu_s, stat_s, su2_s = _solve_mults_sparse(A_sp, R0, n_stat_tot, n_su2_tot, S_m, n_cls)
        term = {"blocks": cert_blocks, "stat": stat_s, "su2": su2_s, "nu": nu_s, "lam_e": lam_s}
        return term, Pr_map, c0 - cTy, c0 - pObj, gap

    if mu0_f == mu1_f:
        t0, _, bp, bd, g0 = solve_one(float(mu0_f))
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": data['mode'], "objective": obj_kind,
            "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e_ub_f) if use_e_ub else None,
            "b_claimed": str(Fraction(math.ceil((max(bp, bd) + 5e-4) * 1000000), 1000000)),
            "degree": 0, "ops": [op_to_spec(o) for o in data['ops']],
            "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": su2_ops_out, "terms": [t0],
        }
        return cert, max(bp, bd), g0
    else:
        t0, Pr0, bp0, bd0, g0 = solve_one(float(mu0_f))
        t1, Pr1, bp1, bd1, g1 = solve_one(float(mu1_f))
        K_cross = defaultdict(float)
        for (bid, sub), Pr in Pr0.items():
            if bid in (2, 3):
                _accum_Pr_into_cls(data, Pr, bid, sub, float(mu1_f), K_cross, scale=0.5)
        for (bid, sub), Pr in Pr1.items():
            if bid in (2, 3):
                _accum_Pr_into_cls(data, Pr, bid, sub, float(mu0_f), K_cross, scale=0.5)
        tm, _, bpm, bdm, gm = solve_one(float(mu0_f), fixed_K_cls=K_cross)
        b_est = max(bp0, bd0, bpm, bdm, bp1, bd1)
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": data['mode'], "objective": obj_kind,
            "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e_ub_f) if use_e_ub else None,
            "b_claimed": str(Fraction(math.ceil((b_est + 5e-4) * 1000000), 1000000)),
            "degree": 2, "ops": [op_to_spec(o) for o in data['ops']],
            "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": su2_ops_out, "terms": [t0, tm, t1],
        }
        return cert, b_est, max(g0, gm, g1)


def export_periodic_deg3_cross(data, mu0_f, mu1_f, obj_kind='main', e0_f=None, e1_f=None,
                               use_su2=False, scale_bits=20, mult_bits=24, threads=1,
                               max_iter=60, tol=1e-9, neutral_cache=None):
    """Joint degree-3 cross-term exact Bernstein certificate [[P0, Q], [Q^T, P1]] = W W^T / S^2 >= 0!
    Supports affine E_ub(mu) = (1-t)*E0 + t*E1 with shared lam_e >= 0 across all 4 Bernstein terms!
    """
    assert mu0_f < mu1_f
    use_e_ub = (e0_f is not None and e1_f is not None)
    E_list = [float(e0_f), float((2*e0_f+e1_f)/3), float((e0_f+2*e1_f)/3), float(e1_f)] if use_e_ub else [0.0]*4
    n_sub = data['n_sub']; n_act = data['n_act_sub']; p = data['n_ops']; n_cls = data['n_cls']
    z0, expr, m1 = _eliminate_periodic(data, use_su2)
    # 4 scaled replicas: z^(k) = w_k * z0 + expr @ u^(k), with w_0 + w_1 + w_2 + w_3 = 1!
    # Variables: [w_0, w_1, w_2] (w_3 = 1 - w_0 - w_1 - w_2), followed by u^(0), u^(1), u^(2), u^(3) in R^{m1}!
    # Total variables: my = 3 + 4 * m1!
    my = 3 + 4 * m1
    c_raw = _obj_raw(data, obj_kind)
    c_w = sum(v * z0[c] for c, v in c_raw.items())
    c_u = np.zeros(m1)
    for c, v in c_raw.items():
        for j, cv in expr[c].items(): c_u[j] -= v * cv
    # Objective: maximize sum_{k=0}^3 (w_k * c_w - c_u @ u^(k)) = c_w + sum_k (-c_u @ u^(k))!
    # Wait: w_k * c_w summed = c_w (constant, since sum w_k = 1)!
    c_obj = np.zeros(my)
    for k in range(4):
        c_obj[3 + k * m1 : 3 + (k + 1) * m1] = c_u

    # Helper to accumulate linear dependence of a block M(z^(k)) into (B0_acc, by_j_acc) with weight `wt`!
    def add_rep(k, wt, d, B0_acc, by_j_acc, U_ir, by_cls):
        # z^(k) = w_k * z0 + expr @ u^(k); note w_3 = 1 - w_0 - w_1 - w_2!
        for cid, M_raw in by_cls.items():
            zc = z0[cid]; ec = expr[cid]
            if abs(zc) < 1e-15 and not ec:
                continue
            P = 0.5 * (U_ir.T @ M_raw @ U_ir + (U_ir.T @ M_raw @ U_ir).T) * wt
            if abs(zc) >= 1e-15:
                if k < 3:
                    by_j_acc[k] -= zc * P
                else:
                    B0_acc += zc * P
                    for iw in range(3):
                        by_j_acc[iw] += zc * P
            if ec:
                off = 3 + k * m1
                for j, cv in ec.items():
                    by_j_acc[off + j] -= cv * P

    # Blocks:
    #  - 4 scalar blocks w_k >= 0 (actually redundant if Gp[0,0] >= 0, keep explicitly for strict feasibility!)
    #  - 4 * 2 * n_act * len(ir_odd) Gram blocks (bid in (0, 1))
    #  - 2 * n_act * len(ir_odd) coupled 2x2-block commutator matrices (bid in (2, 3))
    #  - 1 optional energy block sum_k (E_k w_k - h(z^(k))) >= 0
    nb_G = 4 * 2 * n_act * len(data['ir_odd'])
    nb_K = 2 * n_act * len(data['ir_odd'])
    nb = 4 + nb_G + nb_K + (1 if use_e_ub else 0)
    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])
    meta_G = []; meta_K = []
    mu0_v, mu1_v = float(mu0_f), float(mu1_f)
    with tempfile.TemporaryDirectory() as td:
        pin = os.path.join(td, "prob.bin"); pout = os.path.join(td, "sol.bin")
        with open(pin, "wb") as f:
            f.write(struct.pack("<2i", my, nb))
            f.write(c_obj.tobytes())
            # 4 scalar blocks w_k >= 0
            for k in range(3):
                f.write(struct.pack("<2i", 1, 1)); f.write(struct.pack("<1d", 0.0))
                f.write(struct.pack("<4id", k, 0, 0, 0, -1.0))
            f.write(struct.pack("<2i", 1, 3)); f.write(struct.pack("<1d", 1.0))
            for k in range(3):
                f.write(struct.pack("<4id", k, 0, 0, 0, 1.0))
            # Gram blocks bid in (0, 1) for k = 0..3
            for k in range(4):
                for bid in (0, 1):
                    for sub in range(n_act):
                        by_cls = _raw_by_cls(data, bid, sub, 0.0)
                        for iname, U_ir in data['ir_odd']:
                            d = U_ir.shape[1]
                            B0 = np.zeros((d, d)); by_j = defaultdict(lambda: np.zeros((d, d)))
                            add_rep(k, 1.0, d, B0, by_j, U_ir, by_cls)
                            B0 = 0.5 * (B0 + B0.T)
                            arr = _pack_triplets(dt, by_j)
                            nnz = 0 if arr is None else len(arr)
                            f.write(struct.pack("<2i", d, nnz))
                            f.write(np.ascontiguousarray(B0).tobytes())
                            if arr is not None: f.write(arr.tobytes())
                            meta_G.append((k, bid, sub, iname, U_ir))
            # Coupled 2x2-block commutator matrices for bid in (2, 3)
            for bid in (2, 3):
                for sub in range(n_act):
                    bc0 = _raw_by_cls(data, bid, sub, mu0_v)
                    bc1 = _raw_by_cls(data, bid, sub, mu1_v)
                    for iname, U_ir in data['ir_odd']:
                        d = U_ir.shape[1]; d2 = 2 * d
                        B0 = np.zeros((d2, d2)); by_j = defaultdict(lambda: np.zeros((d2, d2)))
                        # Helper: embed d x d into quadrant (q0, q1) (and symmetrize (0,1)+(1,0) if off-diag!)
                        def add_quad(k_rep, wt, bc, q0, q1):
                            B_sub = np.zeros((d, d)); bj_sub = defaultdict(lambda: np.zeros((d, d)))
                            add_rep(k_rep, wt, d, B_sub, bj_sub, U_ir, bc)
                            r0, c0_ = q0 * d, q1 * d
                            B0[r0:r0+d, c0_:c0_+d] += B_sub
                            if q0 != q1: B0[c0_:c0_+d, r0:r0+d] += B_sub
                            for j, M in bj_sub.items():
                                by_j[j][r0:r0+d, c0_:c0_+d] += M
                                if q0 != q1: by_j[j][c0_:c0_+d, r0:r0+d] += M
                        # A = K0(z0) + (1/3) K1(z1)
                        add_quad(0, 1.0, bc0, 0, 0)
                        add_quad(1, 1.0/3.0, bc1, 0, 0)
                        # C = (1/3) K0(z1) + (1/3) K1(z2)  (symmetric off-diagonal!)
                        add_quad(1, 1.0/3.0, bc0, 0, 1)
                        add_quad(2, 1.0/3.0, bc1, 0, 1)
                        # B = (1/3) K0(z2) + K1(z3)
                        add_quad(2, 1.0/3.0, bc0, 1, 1)
                        add_quad(3, 1.0, bc1, 1, 1)
                        B0 = 0.5 * (B0 + B0.T)
                        arr = _pack_triplets(dt, by_j)
                        nnz = 0 if arr is None else len(arr)
                        f.write(struct.pack("<2i", d2, nnz))
                        f.write(np.ascontiguousarray(B0).tobytes())
                        if arr is not None: f.write(arr.tobytes())
                        meta_K.append((bid, sub, iname, U_ir))
            # Energy constraint: sum_k (E_k * w_k - h(z^(k))) >= 0
            if use_e_ub:
                hr = defaultdict(float)
                for s in range(n_sub):
                    for cid, val in data['h_sub'][s]: hr[cid] += val / n_sub
                hz0 = sum(v * z0[c] for c, v in hr.items())
                ha = defaultdict(float)
                for c, v in hr.items():
                    for j, cv in expr[c].items(): ha[j] += v * cv
                # B_e - sum y A_e >= 0  <=>  sum_k (E_k - hz0) w_k - sum_k ha @ u^(k) >= 0
                # Substitute w_3 = 1 - sum_{k<3} w_k:
                ce = E_list[3] - hz0
                ea = {}
                for k in range(3):
                    ea[k] = -((E_list[k] - hz0) - (E_list[3] - hz0))  # = -(E_k - E_3)
                for k in range(4):
                    off = 3 + k * m1
                    for j, cv in ha.items():
                        if abs(cv) > 1e-14: ea[off + j] = cv  # -cv * u is B - (+cv)*u!
                ea = {j: v for j, v in ea.items() if abs(v) > 1e-14}
                f.write(struct.pack("<2i", 1, len(ea)))
                f.write(struct.pack("<1d", ce))
                if ea:
                    ks = sorted(ea.keys())
                    arr = np.empty(len(ks), dtype=dt)
                    arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0; arr['v'] = [ea[j] for j in ks]
                    f.write(arr.tobytes())
        cTy, pObj, gap, rp, rd, st, y, X_list = _run_pdip_solve(pin, pout, threads, max_iter, tol)

    S = 1 << scale_bits; S_m = 1 << mult_bits
    if neutral_cache is None:
        A_sp, su2_ops_out, n_stat_tot, n_su2_tot = _build_neutral_cols_periodic(data, use_su2)
    else:
        A_sp, su2_ops_out, n_stat_tot, n_su2_tot = neutral_cache

    # Extract Gram blocks per k = 0..3
    P_G = [defaultdict(lambda: np.zeros((p, p))) for _ in range(4)]
    for (k, bid, sub, iname, U_ir), Xk in zip(meta_G, X_list[4 : 4 + nb_G]):
        Xk = 0.5 * (Xk + Xk.T)
        P_G[k][(bid, sub)] += U_ir @ Xk @ U_ir.T
    # Extract 2p x 2p coupled cross blocks per (bid, sub)
    M_K = defaultdict(lambda: np.zeros((2 * p, 2 * p)))
    for (bid, sub, iname, U_ir), Xk in zip(meta_K, X_list[4 + nb_G : 4 + nb_G + nb_K]):
        Xk = 0.5 * (Xk + Xk.T)
        d = U_ir.shape[1]
        U2 = np.zeros((2 * p, 2 * d))
        U2[:p, :d] = U_ir; U2[p:, d:] = U_ir
        M_K[(bid, sub)] += U2 @ Xk @ U2.T

    accs = [defaultdict(float) for _ in range(4)]
    k_cross_out = []
    for (bid, sub), Mmat in sorted(M_K.items()):
        W_list, Mr = _round_psd_to_int(Mmat, S)
        if W_list is None:
            continue
        U0 = W_list[:p]; U1 = W_list[p:]
        k_cross_out.append({"bid": bid, "sub": sub, "scale": S, "U0": U0, "U1": U1})
        P0 = Mr[:p, :p]; P1 = Mr[p:, p:]; Qsym = Mr[:p, p:] + Mr[p:, :p]
        _accum_Pr_into_cls(data, P0, bid, sub, mu0_v, accs[0], scale=1.0)
        _accum_Pr_into_cls(data, P0, bid, sub, mu1_v, accs[1], scale=1.0/3.0)
        _accum_Pr_into_cls(data, Qsym, bid, sub, mu0_v, accs[1], scale=1.0/3.0)
        _accum_Pr_into_cls(data, Qsym, bid, sub, mu1_v, accs[2], scale=1.0/3.0)
        _accum_Pr_into_cls(data, P1, bid, sub, mu0_v, accs[2], scale=1.0/3.0)
        _accum_Pr_into_cls(data, P1, bid, sub, mu1_v, accs[3], scale=1.0)

    lam_e_f = max(0.0, float(X_list[-1][0, 0])) if use_e_ub else 0.0
    lam_s = _f2str(lam_e_f, S_m) if use_e_ub else "0"
    lam_r = float(Fraction(lam_s))

    terms_out = []
    for k in range(4):
        cblocks = []
        for (bid, sub), Pmat in sorted(P_G[k].items()):
            U_list, Pr = _round_psd_to_int(Pmat, S)
            if U_list is None:
                continue
            cblocks.append({"bid": bid, "sub": sub, "scale": S, "U": U_list})
            _accum_Pr_into_cls(data, Pr, bid, sub, 0.0, accs[k], scale=1.0)
        R0 = defaultdict(float)
        for c, v in c_raw.items(): R0[c] += v
        for c, v in accs[k].items(): R0[c] += v
        if lam_r > 0:
            for s in range(n_sub):
                for cid, val in data['h_sub'][s]: R0[cid] -= lam_r * val / n_sub
        nu_s, stat_s, su2_s = _solve_mults_sparse(A_sp, R0, n_stat_tot, n_su2_tot, S_m, n_cls)
        terms_out.append({"blocks": cblocks, "stat": stat_s, "su2": su2_s, "nu": nu_s, "lam_e": lam_s})

    bp = c_w - cTy; bd = c_w - pObj
    cert = {
        "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
        "mode": data['mode'], "objective": obj_kind,
        "mu_interval": [str(mu0_f), str(mu1_f)],
        "e_ub": None,
        "e_ub_interval": [str(e0_f), str(e1_f)] if use_e_ub else None,
        "b_claimed": str(Fraction(math.ceil((max(bp, bd) + 5e-4) * 1000000), 1000000)),
        "degree": 3, "ops": [op_to_spec(o) for o in data['ops']],
        "stat_ops": [op_to_spec(X) for X in data['stat_X']],
        "su2_ops": su2_ops_out, "k_cross": k_cross_out, "terms": terms_out,
    }
    return cert, max(bp, bd), gap


def fit_cheb_majorant_exact(knots_s, C_knots, deg=4, cos4_max=None, scale=1000000):
    """Find optimal exact Fraction Chebyshev majorant P(s) >= C_pwl(s) via LP + exact de Casteljau check!"""
    K = len(knots_s)
    sf = np.array([float(s) for s in knots_s])
    cf = np.array([float(c) for c in C_knots])
    # Dense grid including all knots!
    grid = list(sf)
    for k in range(K - 1):
        for t in np.linspace(0.0, 1.0, 41)[1:-1]:
            grid.append(sf[k] + t * (sf[k+1] - sf[k]))
    sg = np.array(sorted(grid))
    Cg = np.interp(sg, sf, cf)
    def T_val(m, s):
        if m == 0: return np.ones_like(s)
        if m == 1: return s
        tp, tc = np.ones_like(s), s.copy()
        for _ in range(2, m + 1):
            tp, tc = tc, 2 * s * tc - tp
        return tc
    # Minimize c_0 s.t. sum_{m=0}^deg c_m T_m(sg) >= Cg (and if cos4_max is not None: c_4 >= 0 and subtract c_4 * cos4_max!)
    ncols = deg + 1
    c_lp = np.zeros(ncols); c_lp[0] = 1.0
    A_ub = np.zeros((len(sg), ncols))
    for m in range(ncols):
        col = T_val(m, sg)
        if cos4_max is not None and m == 4:
            col = col - float(cos4_max)
        A_ub[:, m] = -col
    b_ub = -(Cg + 2e-5)
    bounds = [(None, None)] * ncols
    if cos4_max is not None:
        bounds[4] = (0.0, None)
    res = linprog(c_lp, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    assert res.success, f"Majorant LP failed: {res.message}"
    c_frac = [Fraction(int(round(res.x[m] * scale)), scale) for m in range(ncols)]
    if cos4_max is not None and c_frac[4] < 0:
        c_frac[4] = Fraction(0)
    # Bump c_0 until exact rational Bernstein subdivision certifies P(s) >= C_pwl(s) everywhere!
    for bump in (0, 2, 5, 10, 25, 50, 100, 250, 500, 1000):
        cand = list(c_frac); cand[0] += Fraction(bump, scale)
        cand_chk = list(cand)
        if cos4_max is not None:
            cand_chk[0] -= cand_chk[4] * cos4_max
        ok, _ = pwm.verify_cheb_majorant_pwl(knots_s, C_knots, cand_chk, cand_chk[0], max_depth=8)
        if ok:
            return cand
    raise RuntimeError("Could not certify Chebyshev majorant via exact de Casteljau!")


def export_pw_deg0(data, mu_f, K=5, e_ub_f=None, use_su2=False, scale_bits=20, mult_bits=24, threads=1, max_iter=60, tol=1e-9):
    """Export exact degree=0 pointwise certificate (shared Theta across K knots + all_ge_5 & J4 majorants)!"""
    assert data['mode'] == 'pw'
    n_cls = data['n_cls']; p = data['n_ops']; ti_id = data['ti_id']
    id_nup = data['id_nup'][0]; h_terms = data['h_sub'][0]
    use_e_ub = (e_ub_f is not None)
    e_ub_val = float(e_ub_f) if use_e_ub else 0.0

    # Build exact class-to-canonical-key map via verify_h19_exact
    cache_v = {}
    cls_key_to_cid = {}
    for cid, (sub_c, mon_c) in enumerate(data['cls_list']):
        cc = tuple((x, y, s) for (t, s, x, y) in mon_c if t == 0)
        aa = tuple((x, y, s) for (t, s, x, y) in mon_c if t == 1)
        ck, cs = vx.canonicalize_mon((cc, aa), 0, "pw", cache_v)
        assert ck is not None and cs in (1, -1)
        cls_key_to_cid[ck] = (cid, cs)

    eq1 = [({0: 1.0}, 1.0)]
    for ek, terms in data['eqs_raw']:
        if ek == 1 and not use_su2: continue
        d = {}
        for c, v in terms: d[c] = d.get(c, 0.0) + float(v)
        eq1.append((d, 0.0))
    z0_1, expr1, m1, mr = af.sparse_eliminate(eq1, n_cls, protect=[0, id_nup])
    assert mr < 1e-8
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
            sh_eq.append((d, -(s0_ * z0_1[c0_] - sj * z0_1[cj])))
    y_avg0, expr_avg, m_avg, mr2 = af.sparse_eliminate(sh_eq, m1)
    assert mr2 < 1e-8
    m_tot = m_avg + (K - 1) * m1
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

    # Exact rational nodes spanning [-1, 1] with strictly positive quadrature weights p_k > 0 (sum p_k = 1, sum p_k s_k^2 ~ 1/2)!
    knots_s = [Fraction(-1)]
    for k in range(1, K - 1):
        val = -math.cos(math.pi * k / (K - 1))
        knots_s.append(Fraction(int(round(val * 1000)), 1000))
    knots_s.append(Fraction(1))
    wt_raw = [0.5 if k in (0, K - 1) else 1.0 for k in range(K)]
    p_wt = [w / sum(wt_raw) for w in wt_raw]  # sum p_wt = 1, all p_wt > 0!
    c_obj = np.zeros(m_tot); c0 = 0.0
    for k in range(K):
        # Primal maximizes sum_k p_k * s_k * (2 n_{0,up}^{(k)} - 7/8)  (equals b directly since <s^2> = 1/2!)
        sk = float(knots_s[k])
        w = 2.0 * p_wt[k] * sk
        c0 += w * z_base[id_nup] - p_wt[k] * sk * 7.0 / 8.0
        for j, cv in expr_av_cls[id_nup].items(): c_obj[j] -= w * cv
        if k < K - 1:
            for j, cv in expr1[id_nup].items(): c_obj[m_avg + k * m1 + j] -= w * cv
        else:
            for kk in range(K - 1):
                for j, cv in expr1[id_nup].items(): c_obj[m_avg + kk * m1 + j] += w * (p_wt[kk] / p_wt[K - 1]) * cv

    mu_v = float(mu_f)
    single = []; blk_meta = []
    for bid in range(4):
        by_cls = _raw_by_cls(data, bid, 0, mu_v)
        for iname, U_ir in data['ir_odd']:
            d = U_ir.shape[1]
            B0 = np.zeros((d, d))
            ba = defaultdict(lambda: np.zeros((d, d))); bd = defaultdict(lambda: np.zeros((d, d)))
            for cid, Mr in by_cls.items():
                P = 0.5 * (U_ir.T @ Mr @ U_ir + (U_ir.T @ Mr @ U_ir).T)
                if abs(z_base[cid]) >= 1e-15: B0 += z_base[cid] * P
                for j, cv in expr_av_cls[cid].items(): ba[j] -= cv * P
                for j, cv in expr1[cid].items(): bd[j] -= cv * P
            B0 = 0.5 * (B0 + B0.T)
            single.append((d, B0, _pack_triplets(np.dtype([('i','<i4'),('r','<i4'),('c','<i4'),('pad','<i4'),('v','<f8')]), ba),
                           _pack_triplets(np.dtype([('i','<i4'),('r','<i4'),('c','<i4'),('pad','<i4'),('v','<f8')]), bd)))
            blk_meta.append((bid, iname, U_ir))

    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])
    nb = K * len(single) + (1 if use_e_ub else 0)
    with tempfile.TemporaryDirectory() as td:
        pin = os.path.join(td, "prob.bin"); pout = os.path.join(td, "sol.bin")
        with open(pin, "wb") as f:
            f.write(struct.pack("<2i", m_tot, nb)); f.write(c_obj.tobytes())
            for k in range(K):
                for (d, B0, arr_a, arr_d) in single:
                    na = 0 if arr_a is None else len(arr_a)
                    nd = 0 if arr_d is None else len(arr_d)
                    nnz = na + (1 if k < K - 1 else (K - 1)) * nd
                    f.write(struct.pack("<2i", d, nnz))
                    f.write(np.ascontiguousarray(B0).tobytes())
                    if arr_a is not None: f.write(arr_a.tobytes())
                    if arr_d is not None:
                        if k < K - 1:
                            a2 = arr_d.copy(); a2['i'] += m_avg + k * m1; f.write(a2.tobytes())
                        else:
                            for kk in range(K - 1):
                                a2 = arr_d.copy(); a2['i'] += m_avg + kk * m1
                                a2['v'] = -(p_wt[kk] / p_wt[K - 1]) * a2['v']
                                f.write(a2.tobytes())
            if use_e_ub:
                ce = e_ub_val - sum(v * z_base[c] for c, v in h_terms)
                ha = defaultdict(float)
                for c, v in h_terms:
                    for j, cv in expr_av_cls[c].items(): ha[j] += v * cv
                ha = {j: v for j, v in ha.items() if abs(v) > 1e-14}
                f.write(struct.pack("<2i", 1, len(ha))); f.write(struct.pack("<1d", ce))
                if ha:
                    ks = sorted(ha.keys())
                    arr = np.empty(len(ks), dtype=dt)
                    arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0; arr['v'] = [ha[j] for j in ks]
                    f.write(arr.tobytes())
        cTy, pObj, gap, rp, rd, st, y, X_list = _run_pdip_solve(pin, pout, threads, max_iter, tol)

    S = 1 << scale_bits; S_m = 1 << mult_bits
    n_blk_k = len(single)
    assert all(pw > 0 for pw in p_wt)

    knot_blocks = []; R_k_list = []
    for k in range(K):
        P_by_b = defaultdict(lambda: np.zeros((p, p)))
        for idx_b, (bid, iname, U_ir) in enumerate(blk_meta):
            Xk = X_list[k * n_blk_k + idx_b]
            Xk = 0.5 * (Xk + Xk.T)
            P_by_b[bid] += (U_ir @ Xk @ U_ir.T) / p_wt[k]
        cblks = []; acc = defaultdict(float)
        for bid, Pmat in sorted(P_by_b.items()):
            U_list, Pr = _round_psd_to_int(Pmat, S)
            if U_list is None: continue
            cblks.append({"bid": bid, "sub": 0, "scale": S, "U": U_list})
            _accum_Pr_into_cls(data, Pr, bid, 0, mu_v, acc, scale=1.0)
        sk = float(knots_s[k])
        acc[id_nup] += 2.0 * sk
        acc[0] -= sk * 7.0 / 8.0
        knot_blocks.append(cblks)
        R_k_list.append(acc)

    # Extract exact stat/su2 columns for single site
    stat_cols = []
    for st_op in data['stat_cH']:
        cd = defaultdict(float)
        for m, v in st_op.items():
            ck, cs = vx.canonicalize_mon(m, 0, "pw", cache_v)
            if ck is not None and ck in cls_key_to_cid:
                cid, cs2 = cls_key_to_cid[ck]
                cd[cid] += float(v) * cs * cs2
        stat_cols.append(dict(cd))
    su2_ops_out = []
    if use_su2:
        su2_eqs = [t for ek, t in data['eqs_raw'] if ek == 1]
        su2_ops_out = data['su2_gens']
        for terms in su2_eqs:
            cd = defaultdict(float)
            for cid, val in terms: cd[cid] += float(val)
            stat_cols.append(dict(cd))
    n_ns = len(stat_cols)

    # Solve combined LS for:
    #   For each knot k, class c >= 1:  R_k[c] + sum_j l_{k,j} stat_cols[j][c] + Theta[c] = 0!
    #   Where Theta[c] = theta_nu * (2*1_{nup}) - theta_lam * h[c] + (zero on TI-1, opposite on TI-pairs)!
    # Parameterize Theta directly via TI-nullspace basis:
    #   - 1 var theta_nu (on n_up), 0 vars on TI=0 classes (free!),
    #   - For each TI class t with |t| >= 2 and size s_t: s_t - 1 free vars (m_0 - sig*m_j)!
    #   Wait: even simpler — let Theta[c] for c=1..n_cls-1 be free EXCEPT constrained to satisfy exact TI equations:
    #   Just add exact TI free columns directly!
    ti_cols = []
    for cid, _ in by_ti.get(0, []):
        ti_cols.append({cid: 1.0})
    for t_abs, lst in by_ti.items():
        if t_abs < 2 or len(lst) < 2: continue
        c0_, s0_ = lst[0]
        for cj, sj in lst[1:]:
            ti_cols.append({c0_: float(s0_), cj: -float(sj)})
    # Add theta_nu * (2 n_up) as first col!
    nu_col_idx = 0
    th_cols = [{id_nup: 2.0}] + ti_cols
    n_th = len(th_cols)
    lam_e_f = max(0.0, float(X_list[-1][0, 0])) if use_e_ub else 0.0
    lam_s = _f2str(lam_e_f, S_m) if use_e_ub else "0"
    lam_r = float(Fraction(lam_s))

    # Build sparse LS: rows = K * (n_cls - 1), cols = n_th + K * n_ns!
    rr, cc, vv = [], [], []
    b_ls = np.zeros(K * (n_cls - 1))
    for k in range(K):
        row_off = k * (n_cls - 1)
        for c in range(1, n_cls):
            val = R_k_list[k].get(c, 0.0)
            b_ls[row_off + c - 1] = -val
        if lam_r > 0:
            for c, hv in h_terms:
                if c >= 1: b_ls[row_off + c - 1] += lam_r * hv
        for jt, d in enumerate(th_cols):
            for c, dv in d.items():
                if c >= 1: rr.append(row_off + c - 1); cc.append(jt); vv.append(dv)
        col_off = n_th + k * n_ns
        for js, d in enumerate(stat_cols):
            for c, dv in d.items():
                if c >= 1: rr.append(row_off + c - 1); cc.append(col_off + js); vv.append(dv)
    A_sp = sp.csc_matrix((vv, (rr, cc)), shape=(K * (n_cls - 1), n_th + K * n_ns))
    sol = spla.lsqr(A_sp, b_ls, atol=1e-12, btol=1e-12, iter_lim=6000)[0]

    # Reconstruct rounded exact Theta dictionary over classes c >= 1!
    # Wait: round theta_nu, lam_e, and ti_cols coeffs to S_m so Q_ti is EXACTLY 0 (no rounding slack at all!)!
    nu_s = _f2str(sol[0], S_m)
    nu_q = Fraction(nu_s)
    lam_q = Fraction(lam_s)
    theta_q = defaultdict(Fraction)
    theta_q[id_nup] += 2 * nu_q
    if lam_q > 0:
        for c, hv in h_terms:
            if c >= 1: theta_q[c] -= lam_q * int(hv)
    for jt in range(1, n_th):
        fq = Fraction(int(round(float(sol[jt]) * S_m)), S_m)
        if fq != 0:
            for c, dv in th_cols[jt].items():
                theta_q[c] += fq * int(round(dv))
    theta_spec = []
    for cid, qv in sorted(theta_q.items()):
        if qv == 0: continue
        _, mon_c = data['cls_list'][cid]
        gens = [[t, s, x, y] for (t, s, x, y) in mon_c]
        theta_spec.append([str(qv), gens])

    n_st_base = len(data['stat_cH'])
    knots_out = []
    for k in range(K):
        col_off = n_th + k * n_ns
        st_s = [_f2str(sol[col_off + j], S_m) for j in range(n_st_base)]
        su_s = [_f2str(sol[col_off + n_st_base + j], S_m) for j in range(len(su2_ops_out))]
        knots_out.append({"blocks": knot_blocks[k], "stat": st_s, "su2": su_s})

    # Verify once to obtain EXACT C_knots, then fit exact Chebyshev-Bernstein majorants!
    dummy_cert = {
        "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
        "mode": "pw", "objective": "main",
        "mu_interval": [str(mu_f), str(mu_f)],
        "e_ub": str(e_ub_f) if use_e_ub else None,
        "b_claimed": "1",
        "degree": 0, "knots_s": [str(s) for s in knots_s],
        "ops": [op_to_spec(o) for o in data['ops']],
        "stat_ops": [op_to_spec(X) for X in data['stat_X']],
        "su2_ops": su2_ops_out,
        "terms": [{"knots": knots_out, "theta": theta_spec, "theta_nu": nu_s, "theta_lam_e": lam_s}],
        "majorants": {"all_ge_5": ["1"]},
    }
    _, l1_res, C_knots = vx.verify_pw_cert(dummy_cert)
    c_ge5 = fit_cheb_majorant_exact(knots_s, C_knots, deg=4, cos4_max=None)
    b_ceil = Fraction(math.ceil(float(c_ge5[0]) * 1000000), 1000000)
    dummy_cert["b_claimed"] = str(b_ceil)
    dummy_cert["majorants"] = {"all_ge_5": [str(x) for x in c_ge5]}
    return dummy_cert, float(c_ge5[0]), gap, float(l1_res)


if __name__ == '__main__':
    # Fast smoke tests on small level (single core):
    # 1. pipi small deg=3 cross-term on [1.1, 2.0]
    t0 = time.time()
    d = build_engine_v2('pipi', 'small')
    cert3, b3, g3 = export_periodic_deg3_cross(d, Fraction(11, 10), Fraction(2, 1),
                                               e0_f=Fraction(-731144, 1000000), e1_f=Fraction(-731144, 1000000),
                                               scale_bits=18, mult_bits=22, threads=1)
    ub3, l13 = vx.verify_single_cert(cert3)
    print(f"TEST pipi small deg=3 [1.1,2.0]: b_est={b3:.6f} EXACT ub={float(ub3):.6f} <= {cert3['b_claimed']} gap={g3:.1e} l1={float(l13):.2e} t={time.time()-t0:.1f}s")
    # 2. pw small K=5 deg=0 mu=1.5
    t0 = time.time()
    dpw = build_engine_v2('pw', 'small')
    cpw, bpw, gpw, l1pw = export_pw_deg0(dpw, Fraction(3, 2), K=5, e_ub_f=Fraction(-731144, 1000000),
                                         scale_bits=18, mult_bits=22, threads=1)
    ubpw, l1p2, _ = vx.verify_pw_cert(cpw)
    print(f"TEST pw small K=5 mu=1.5: b_est={bpw:.6f} EXACT ub={float(ubpw):.6f} <= {cpw['b_claimed']} gap={gpw:.1e} l1={float(l1p2):.2e} t={time.time()-t0:.1f}s")
