"""Exact integer-factor certificate exporter v3 for PC-4354 Block H19 (WITH antisymmetric stationarity Z!).

Includes ALL exact mu-independent antisymmetric stationarity constraints:
  K_p(a, b) - K_p(b, a) = [H, O_a^dag O_b] = 0,
  K_h(a, b) - K_h(b, a) = [H, O_a O_b^dag] = 0,
shrinking SDP variable count `my` by 3x-5x AND slashing bounds dramatically!

Supports:
  - degree=0 (single mu)
  - degree=2 (fixed-endpoint, affine e_ub_interval = [E0, E1] via shared lam_e)
  - degree=3 (joint cross-term [[P0, Q], [Q^T, P1]] = W W^T / S^2 >= 0, affine e_ub_interval)
  - mode='pw' (degree=0 and degree=2, shared Theta + all_ge_5 & J4 Chebyshev-Bernstein majorants)
"""
import gzip
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (_HERE, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import all_families_driver as af
import verify_h19_exact as vx
import verify_all_h19 as va
from export_cert_v2 import (
    build_engine_v2, op_to_spec, _round_psd_to_int, _f2str,
    _raw_by_cls, _accum_Pr_into_cls, _obj_raw, _run_pdip_solve,
    _pack_triplets, fit_cheb_majorant_exact,
)


def extract_anti_reps(data):
    """Return deduplicated exact (bid, sub, a, b, class_dict) for K_p - K_p^T = 0 and K_h - K_h^T = 0."""
    reps = []
    seen = set()
    for bid in (2, 3):
        for sub in range(data['n_act_sub']):
            bm = data['blks'][bid][sub]
            pairs = {(a, b) if a < b else (b, a) for (a, b) in bm if a != b}
            for (a, b) in sorted(pairs):
                d = {}
                for cid, val in bm.get((a, b), ()):
                    d[cid] = d.get(cid, 0) + val
                for cid, val in bm.get((b, a), ()):
                    d[cid] = d.get(cid, 0) - val
                d = {c: int(v) for c, v in d.items() if v != 0}
                if not d:
                    continue
                key = tuple(sorted(d.items()))
                if key not in seen:
                    seen.add(key)
                    reps.append((bid, sub, a, b, d))
    return reps


def _eliminate_periodic_anti(data, anti_reps, use_su2=False):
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
    for (_, _, _, _, d) in anti_reps:
        eq_rows.append(({c: float(v) for c, v in d.items()}, 0.0))
    z0, expr, my, max_res = af.sparse_eliminate(eq_rows, data['n_cls'], protect=[0] + data['id_nup'])
    assert max_res < 1e-7, f"Inconsistent eqs max_res={max_res}"
    return z0, expr, my


def _build_neutral_cache_anti(data, anti_reps, use_su2=False):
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
        su2_ops_out = data['su2_gens']
        for terms in su2_eqs:
            cd = defaultdict(float)
            for cid, val in terms: cd[cid] += float(val)
            cols.append(dict(cd))
    # Append exact deduplicated anti columns!
    for (_, _, _, _, d) in anti_reps:
        cols.append({c: float(v) for c, v in d.items()})

    rr, cc, vv = [], [], []
    for j, cd in enumerate(cols):
        for cid, val in cd.items():
            if cid >= 1 and abs(val) > 0:
                rr.append(cid - 1); cc.append(j); vv.append(val)
    A_sp = sp.csc_matrix((vv, (rr, cc)), shape=(n_cls - 1, len(cols)))
    return A_sp, su2_ops_out, n_sub * len(data['stat_cH']), len(su2_ops_out), anti_reps


def _pack_anti(anti_vals, anti_reps, S_m):
    groups = defaultdict(list)
    for val, (bid, sub, a, b, _) in zip(anti_vals, anti_reps):
        num = int(round(float(val) * S_m))
        if num != 0:
            groups[(bid, sub)].append([a, b, str(Fraction(num, S_m))])
    return [{"bid": bid, "sub": sub, "entries": ents} for (bid, sub), ents in sorted(groups.items())]


def _solve_mults_anti(ncache, R0, S_m, n_cls):
    A_sp, _, n_stat_tot, n_su2_tot, anti_reps = ncache
    b_ls = np.zeros(n_cls - 1)
    for c in range(1, n_cls):
        b_ls[c - 1] = -R0.get(c, 0.0)
    sol = spla.lsqr(A_sp, b_ls, atol=1e-15, btol=1e-15, iter_lim=30000)[0]
    nu_s = _f2str(sol[0], S_m)
    stat_s = [_f2str(sol[1 + j], S_m) for j in range(n_stat_tot)]
    su2_s = [_f2str(sol[1 + n_stat_tot + j], S_m) for j in range(n_su2_tot)]
    anti_out = _pack_anti(sol[1 + n_stat_tot + n_su2_tot:], anti_reps, S_m)
    return nu_s, stat_s, su2_s, anti_out


def export_periodic_anti(data, mu0_f, mu1_f, obj_kind='main', e0_f=None, e1_f=None,
                         deg=2, use_su2=False, scale_bits=20, mult_bits=24, threads=16,
                         max_iter=60, tol=1e-9, anti_reps=None, ncache=None):
    assert mu0_f <= mu1_f
    if anti_reps is None:
        anti_reps = extract_anti_reps(data)
    if ncache is None:
        ncache = _build_neutral_cache_anti(data, anti_reps, use_su2)
    su2_ops_out = ncache[1]
    use_e_ub = (e0_f is not None)
    if mu0_f < mu1_f and use_e_ub:
        assert e1_f is not None
    n_sub = data['n_sub']; n_act = data['n_act_sub']; p = data['n_ops']; n_cls = data['n_cls']
    z0, expr, m1 = _eliminate_periodic_anti(data, anti_reps, use_su2)
    c_raw_base = _obj_raw(data, obj_kind)
    S = 1 << scale_bits; S_m = 1 << mult_bits
    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])
    hr = defaultdict(float)
    for s in range(n_sub):
        for cid, val in data['h_sub'][s]: hr[cid] += val / n_sub

    if mu0_f == mu1_f or deg in (1, 2):
        def solve_one(mu_val, e_val, fixed_K_cls=None, fixed_lam_e=None, mono_pair=None):
            c_raw = dict(c_raw_base)
            if fixed_K_cls is not None:
                for c, v in fixed_K_cls.items(): c_raw[c] = c_raw.get(c, 0.0) + float(v)
            if fixed_lam_e is not None and fixed_lam_e != 0.0:
                for c, v in hr.items(): c_raw[c] = c_raw.get(c, 0.0) - fixed_lam_e * float(v)
                c_raw[0] = c_raw.get(0, 0.0) + fixed_lam_e * e_val
            c0 = sum(v * z0[c] for c, v in c_raw.items())
            c_obj = np.zeros(m1)
            for c, v in c_raw.items():
                for j, cv in expr[c].items(): c_obj[j] -= v * cv
            bids = [0, 1] if fixed_K_cls is not None else [0, 1, 2, 3]
            ir_by_sub = data.get('ir_by_sub', [data['ir_odd']] * n_act)
            use_e_blk = use_e_ub and (fixed_lam_e is None)
            nb = len(bids) * sum(len(ir_by_sub[s]) for s in range(n_act)) + (1 if use_e_blk else 0)
            blk_meta = []
            with tempfile.TemporaryDirectory() as td:
                pin = os.path.join(td, "prob.bin"); pout = os.path.join(td, "sol.bin")
                with open(pin, "wb") as f:
                    f.write(struct.pack("<2i", m1, nb)); f.write(c_obj.tobytes())
                    for bid in bids:
                        mu_eff = (mono_pair[1] if bid == 2 else (mono_pair[0] if bid == 3 else 0.0)) if mono_pair is not None else mu_val
                        for sub in range(n_act):
                            by_cls = _raw_by_cls(data, bid, sub, mu_eff)
                            for iname, U_ir in ir_by_sub[sub]:
                                af._stream_irrep_block(f, dt, U_ir.shape[1], U_ir, by_cls, z0, expr)
                                blk_meta.append((bid, sub, iname, U_ir, mu_eff))
                    if use_e_blk:
                        ce = e_val - sum(v * z0[c] for c, v in hr.items())
                        ha = defaultdict(float)
                        for c, v in hr.items():
                            for j, cv in expr[c].items(): ha[j] += v * cv
                        ha = {j: v for j, v in ha.items() if abs(v) > 1e-14}
                        f.write(struct.pack("<2i", 1, len(ha))); f.write(struct.pack("<1d", ce))
                        if ha:
                            ks = sorted(ha.keys())
                            arr = np.empty(len(ks), dtype=dt)
                            arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0; arr['v'] = [ha[j] for j in ks]
                            f.write(arr.tobytes())
                cTy, pObj, gap, rp, rd, st, y, X_list = _run_pdip_solve(pin, pout, threads, max_iter, tol)
            P_by_bs = defaultdict(lambda: np.zeros((p, p)))
            mu_by_bs = {}
            for (bid, sub, iname, U_ir, mu_eff), Xk in zip(blk_meta, X_list[:len(blk_meta)]):
                Xk = 0.5 * (Xk + Xk.T)
                P_by_bs[(bid, sub)] += U_ir @ Xk @ U_ir.T
                mu_by_bs[(bid, sub)] = mu_eff
            cblks = []; Pr_map = {}; cls_acc = defaultdict(float)
            for (bid, sub), Pmat in sorted(P_by_bs.items()):
                U_list, Pr = _round_psd_to_int(Pmat, S)
                if U_list is None: continue
                cblks.append({"bid": bid, "sub": sub, "scale": S, "U": U_list})
                Pr_map[(bid, sub)] = Pr
                _accum_Pr_into_cls(data, Pr, bid, sub, mu_by_bs[(bid, sub)], cls_acc)
            if fixed_K_cls is not None:
                for c, v in fixed_K_cls.items(): cls_acc[c] += float(v)
            lam_f = float(fixed_lam_e) if fixed_lam_e is not None else (max(0.0, float(X_list[-1][0, 0])) if use_e_blk else 0.0)
            lam_s = _f2str(lam_f, S_m) if use_e_ub else "0"
            lam_r = float(Fraction(lam_s))
            R0 = defaultdict(float)
            for c, v in c_raw_base.items(): R0[c] += v
            for c, v in cls_acc.items(): R0[c] += v
            if lam_r > 0:
                for c, val in hr.items(): R0[c] -= lam_r * val
            nu_s, stat_s, su2_s, anti_out = _solve_mults_anti(ncache, R0, S_m, n_cls)
            term = {"blocks": cblks, "stat": stat_s, "su2": su2_s, "nu": nu_s, "lam_e": lam_s, "anti": anti_out}
            return term, Pr_map, lam_r, c0 - cTy, c0 - pObj, gap

        if mu0_f == mu1_f:
            t0, _, _, bp, bd, g0 = solve_one(float(mu0_f), float(e0_f) if use_e_ub else 0.0)
            return {
                "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
                "mode": data['mode'], "objective": obj_kind, "mu_interval": [str(mu0_f), str(mu1_f)],
                "e_ub": str(e0_f) if use_e_ub else None, "b_claimed": "1", "degree": 0,
                "ops": [op_to_spec(o) for o in data['ops']], "stat_ops": [op_to_spec(X) for X in data['stat_X']],
                "su2_ops": su2_ops_out, "terms": [t0],
            }, max(bp, bd), g0
        if deg == 1:
            e_max = max(e0_f, e1_f) if use_e_ub else None
            t0, _, _, bp, bd, g0 = solve_one(0.0, float(e_max) if use_e_ub else 0.0, mono_pair=(float(mu0_f), float(mu1_f)))
            return {
                "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
                "mode": data['mode'], "objective": obj_kind, "mu_interval": [str(mu0_f), str(mu1_f)],
                "e_ub": str(e_max) if use_e_ub else None, "b_claimed": "1", "degree": 1,
                "ops": [op_to_spec(o) for o in data['ops']], "stat_ops": [op_to_spec(X) for X in data['stat_X']],
                "su2_ops": su2_ops_out, "terms": [t0],
            }, max(bp, bd), g0
        E0_v, E1_v = (float(e0_f), float(e1_f)) if use_e_ub else (0.0, 0.0)
        affine = use_e_ub and (e0_f != e1_f)
        t0, Pr0, lam0, bp0, bd0, g0 = solve_one(float(mu0_f), E0_v)
        t1, Pr1, lam1, bp1, bd1, g1 = solve_one(float(mu1_f), E1_v)
        lam_sh = None
        if affine:
            lam_sh = float(Fraction(int(round(0.5 * (lam0 + lam1) * S_m)), S_m))
            t0, Pr0, _, bp0, bd0, g0 = solve_one(float(mu0_f), E0_v, None, lam_sh)
            t1, Pr1, _, bp1, bd1, g1 = solve_one(float(mu1_f), E1_v, None, lam_sh)
        K_cross = defaultdict(float)
        for (bid, sub), Pr in Pr0.items():
            if bid in (2, 3): _accum_Pr_into_cls(data, Pr, bid, sub, float(mu1_f), K_cross, scale=0.5)
        for (bid, sub), Pr in Pr1.items():
            if bid in (2, 3): _accum_Pr_into_cls(data, Pr, bid, sub, float(mu0_f), K_cross, scale=0.5)
        tm, _, _, bpm, bdm, gm = solve_one(float(mu0_f), 0.5 * (E0_v + E1_v), K_cross, lam_sh)
        return {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": data['mode'], "objective": obj_kind, "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e0_f) if (use_e_ub and not affine) else None,
            "e_ub_interval": [str(e0_f), str(e1_f)] if affine else None,
            "b_claimed": "1", "degree": 2,
            "ops": [op_to_spec(o) for o in data['ops']], "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": su2_ops_out, "terms": [t0, tm, t1],
        }, max(bp0, bd0, bpm, bdm, bp1, bd1), max(g0, gm, g1)

    # degree == 3 joint cross-term WITH full anti_reps!
    E_list = [float(e0_f), float((2*e0_f+e1_f)/3), float((e0_f+2*e1_f)/3), float(e1_f)] if use_e_ub else [0.0]*4
    my = 3 + 4 * m1
    c_w = sum(v * z0[c] for c, v in c_raw_base.items())
    c_u = np.zeros(m1)
    for c, v in c_raw_base.items():
        for j, cv in expr[c].items(): c_u[j] -= v * cv
    c_obj = np.zeros(my)
    for k in range(4):
        c_obj[3 + k * m1 : 3 + (k + 1) * m1] = c_u

    def add_rep(k, wt, B0_acc, by_j_acc, U_ir, by_cls):
        for cid, M_raw in by_cls.items():
            zc = z0[cid]; ec = expr[cid]
            if abs(zc) < 1e-15 and not ec: continue
            P = 0.5 * (U_ir.T @ M_raw @ U_ir + (U_ir.T @ M_raw @ U_ir).T) * wt
            if abs(zc) >= 1e-15:
                if k < 3: by_j_acc[k] -= zc * P
                else:
                    B0_acc += zc * P
                    for iw in range(3): by_j_acc[iw] += zc * P
            if ec:
                off = 3 + k * m1
                for j, cv in ec.items(): by_j_acc[off + j] -= cv * P

    ir_by_sub = data.get('ir_by_sub', [data['ir_odd']] * n_act)
    nb_G = 4 * 2 * sum(len(ir_by_sub[s]) for s in range(n_act))
    nb_K = 2 * sum(len(ir_by_sub[s]) for s in range(n_act))
    nb = 4 + nb_G + nb_K + (1 if use_e_ub else 0)
    meta_G = []; meta_K = []
    mu0_v, mu1_v = float(mu0_f), float(mu1_f)
    with tempfile.TemporaryDirectory() as td:
        pin = os.path.join(td, "prob.bin"); pout = os.path.join(td, "sol.bin")
        with open(pin, "wb") as f:
            f.write(struct.pack("<2i", my, nb)); f.write(c_obj.tobytes())
            for k in range(3):
                f.write(struct.pack("<2i", 1, 1)); f.write(struct.pack("<1d", 0.0))
                f.write(struct.pack("<4id", k, 0, 0, 0, -1.0))
            f.write(struct.pack("<2i", 1, 3)); f.write(struct.pack("<1d", 1.0))
            for k in range(3):
                f.write(struct.pack("<4id", k, 0, 0, 0, 1.0))
            for k in range(4):
                for bid in (0, 1):
                    for sub in range(n_act):
                        by_cls = _raw_by_cls(data, bid, sub, 0.0)
                        for iname, U_ir in ir_by_sub[sub]:
                            d = U_ir.shape[1]
                            B0 = np.zeros((d, d)); by_j = defaultdict(lambda: np.zeros((d, d)))
                            add_rep(k, 1.0, B0, by_j, U_ir, by_cls)
                            B0 = 0.5 * (B0 + B0.T)
                            arr = _pack_triplets(dt, by_j)
                            f.write(struct.pack("<2i", d, 0 if arr is None else len(arr)))
                            f.write(np.ascontiguousarray(B0).tobytes())
                            if arr is not None: f.write(arr.tobytes())
                            meta_G.append((k, bid, sub, iname, U_ir))
            for bid in (2, 3):
                for sub in range(n_act):
                    bc0 = _raw_by_cls(data, bid, sub, mu0_v)
                    bc1 = _raw_by_cls(data, bid, sub, mu1_v)
                    for iname, U_ir in ir_by_sub[sub]:
                        d = U_ir.shape[1]; d2 = 2 * d
                        B0 = np.zeros((d2, d2)); by_j = defaultdict(lambda: np.zeros((d2, d2)))
                        def add_q(kr, wt, bc, q0, q1):
                            Bs = np.zeros((d, d)); bjs = defaultdict(lambda: np.zeros((d, d)))
                            add_rep(kr, wt, Bs, bjs, U_ir, bc)
                            r0, c0_ = q0 * d, q1 * d
                            B0[r0:r0+d, c0_:c0_+d] += Bs
                            if q0 != q1: B0[c0_:c0_+d, r0:r0+d] += Bs
                            for j, M in bjs.items():
                                by_j[j][r0:r0+d, c0_:c0_+d] += M
                                if q0 != q1: by_j[j][c0_:c0_+d, r0:r0+d] += M
                        add_q(0, 1.0, bc0, 0, 0); add_q(1, 1.0/3.0, bc1, 0, 0)
                        add_q(1, 1.0/3.0, bc0, 0, 1); add_q(2, 1.0/3.0, bc1, 0, 1)
                        add_q(2, 1.0/3.0, bc0, 1, 1); add_q(3, 1.0, bc1, 1, 1)
                        B0 = 0.5 * (B0 + B0.T)
                        arr = _pack_triplets(dt, by_j)
                        f.write(struct.pack("<2i", d2, 0 if arr is None else len(arr)))
                        f.write(np.ascontiguousarray(B0).tobytes())
                        if arr is not None: f.write(arr.tobytes())
                        meta_K.append((bid, sub, iname, U_ir))
            if use_e_ub:
                hz0 = sum(v * z0[c] for c, v in hr.items())
                ha = defaultdict(float)
                for c, v in hr.items():
                    for j, cv in expr[c].items(): ha[j] += v * cv
                ce = E_list[3] - hz0
                ea = {k: -(E_list[k] - E_list[3]) for k in range(3)}
                for k in range(4):
                    off = 3 + k * m1
                    for j, cv in ha.items():
                        if abs(cv) > 1e-14: ea[off + j] = cv
                ea = {j: v for j, v in ea.items() if abs(v) > 1e-14}
                f.write(struct.pack("<2i", 1, len(ea))); f.write(struct.pack("<1d", ce))
                if ea:
                    ks = sorted(ea.keys())
                    arr = np.empty(len(ks), dtype=dt)
                    arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0; arr['v'] = [ea[j] for j in ks]
                    f.write(arr.tobytes())
        cTy, pObj, gap, rp, rd, st, y, X_list = _run_pdip_solve(pin, pout, threads, max_iter, tol)

    P_G = [defaultdict(lambda: np.zeros((p, p))) for _ in range(4)]
    for (k, bid, sub, iname, U_ir), Xk in zip(meta_G, X_list[4 : 4 + nb_G]):
        P_G[k][(bid, sub)] += U_ir @ (0.5 * (Xk + Xk.T)) @ U_ir.T
    M_K = defaultdict(lambda: np.zeros((2 * p, 2 * p)))
    for (bid, sub, iname, U_ir), Xk in zip(meta_K, X_list[4 + nb_G : 4 + nb_G + nb_K]):
        d = U_ir.shape[1]
        U2 = np.zeros((2 * p, 2 * d))
        U2[:p, :d] = U_ir; U2[p:, d:] = U_ir
        M_K[(bid, sub)] += U2 @ (0.5 * (Xk + Xk.T)) @ U2.T

    accs = [defaultdict(float) for _ in range(4)]
    k_cross_out = []
    for (bid, sub), Mmat in sorted(M_K.items()):
        W_list, Mr = _round_psd_to_int(Mmat, S)
        if W_list is None: continue
        k_cross_out.append({"bid": bid, "sub": sub, "scale": S, "U0": W_list[:p], "U1": W_list[p:]})
        P0 = Mr[:p, :p]; P1 = Mr[p:, p:]; Qsym = Mr[:p, p:] + Mr[p:, :p]
        _accum_Pr_into_cls(data, P0, bid, sub, mu0_v, accs[0], 1.0)
        _accum_Pr_into_cls(data, P0, bid, sub, mu1_v, accs[1], 1.0/3.0)
        _accum_Pr_into_cls(data, Qsym, bid, sub, mu0_v, accs[1], 1.0/3.0)
        _accum_Pr_into_cls(data, Qsym, bid, sub, mu1_v, accs[2], 1.0/3.0)
        _accum_Pr_into_cls(data, P1, bid, sub, mu0_v, accs[2], 1.0/3.0)
        _accum_Pr_into_cls(data, P1, bid, sub, mu1_v, accs[3], 1.0)

    lam_f = max(0.0, float(X_list[-1][0, 0])) if use_e_ub else 0.0
    lam_s = _f2str(lam_f, S_m) if use_e_ub else "0"
    lam_r = float(Fraction(lam_s))
    terms_out = []
    for k in range(4):
        cblocks = []
        for (bid, sub), Pmat in sorted(P_G[k].items()):
            U_list, Pr = _round_psd_to_int(Pmat, S)
            if U_list is None: continue
            cblocks.append({"bid": bid, "sub": sub, "scale": S, "U": U_list})
            _accum_Pr_into_cls(data, Pr, bid, sub, 0.0, accs[k], 1.0)
        R0 = defaultdict(float)
        for c, v in c_raw_base.items(): R0[c] += v
        for c, v in accs[k].items(): R0[c] += v
        if lam_r > 0:
            for c, val in hr.items(): R0[c] -= lam_r * val
        nu_s, stat_s, su2_s, anti_out = _solve_mults_anti(ncache, R0, S_m, n_cls)
        terms_out.append({"blocks": cblocks, "stat": stat_s, "su2": su2_s, "nu": nu_s, "lam_e": lam_s, "anti": anti_out})
    return {
        "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
        "mode": data['mode'], "objective": obj_kind, "mu_interval": [str(mu0_f), str(mu1_f)],
        "e_ub": None, "e_ub_interval": [str(e0_f), str(e1_f)] if use_e_ub else None,
        "b_claimed": "1", "degree": 3,
        "ops": [op_to_spec(o) for o in data['ops']], "stat_ops": [op_to_spec(X) for X in data['stat_X']],
        "su2_ops": su2_ops_out, "k_cross": k_cross_out, "terms": terms_out,
    }, max(c_w - cTy, c_w - pObj), gap


def export_pw_anti(data, mu0_f, mu1_f, K=5, e0_f=None, e1_f=None, cos4_max_f=None,
                   use_su2=False, scale_bits=20, mult_bits=24, threads=16, max_iter=60, tol=1e-9):
    """Degree-0 or degree-2 pointwise exporter WITH full exact antisymmetric stationarity Z_k!"""
    assert data['mode'] == 'pw' and mu0_f <= mu1_f
    use_e_ub = (e0_f is not None)
    if mu0_f < mu1_f and use_e_ub: assert e1_f is not None
    anti_reps = extract_anti_reps(data)
    n_cls = data['n_cls']; ti_id = data['ti_id']; id_nup = data['id_nup'][0]; h_terms = data['h_sub'][0]; p = data['n_ops']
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
    for (_, _, _, _, d) in anti_reps:
        eq1.append(({c: float(v) for c, v in d.items()}, 0.0))
    z0_1, expr1, m1, mr = af.sparse_eliminate(eq1, n_cls, protect=[0, id_nup])
    assert mr < 1e-7
    by_ti = defaultdict(list)
    for cid in range(1, n_cls):
        t = ti_id[cid]
        if t == 0: by_ti[0].append((cid, 1))
        elif abs(t) >= 2: by_ti[abs(t)].append((cid, 1 if t > 0 else -1))
    sh_eq = [(dict(expr1[id_nup]), 7.0 / 16.0 - z0_1[id_nup])]
    for cid, _ in by_ti.get(0, []): sh_eq.append((dict(expr1[cid]), -z0_1[cid]))
    for t_abs, lst in by_ti.items():
        if t_abs < 2 or len(lst) < 2: continue
        c0_, s0_ = lst[0]
        for cj, sj in lst[1:]:
            d = {}
            for j, v in expr1[c0_].items(): d[j] = d.get(j, 0.0) + s0_ * v
            for j, v in expr1[cj].items(): d[j] = d.get(j, 0.0) - sj * v
            sh_eq.append((d, -(s0_ * z0_1[c0_] - sj * z0_1[cj])))
    y_avg0, expr_avg, m_avg, mr2 = af.sparse_eliminate(sh_eq, m1)
    assert mr2 < 1e-7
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

    knots_s = [Fraction(-1)]
    for k in range(1, K - 1):
        knots_s.append(Fraction(int(round(-math.cos(math.pi * k / (K - 1)) * 1000)), 1000))
    knots_s.append(Fraction(1))
    wt_raw = [0.5 if k in (0, K - 1) else 1.0 for k in range(K)]
    p_wt = [w / sum(wt_raw) for w in wt_raw]

    # Columns for LS: [ti_cols (theta_nu + TI nullspace), K copies of (stat + su2 + anti)]
    stat_cols = []
    for st_op in data['stat_cH']:
        cd = defaultdict(float)
        for m, v in st_op.items():
            ck, cs = vx.canonicalize_mon(m, 0, "pw", cache_v)
            if ck is not None and ck in cls_key_to_cid:
                cid, cs2 = cls_key_to_cid[ck]; cd[cid] += float(v) * cs * cs2
        stat_cols.append(dict(cd))
    su2_ops_out = []
    if use_su2:
        su2_ops_out = data['su2_gens']
        for terms in [t for ek, t in data['eqs_raw'] if ek == 1]:
            cd = defaultdict(float)
            for cid, val in terms: cd[cid] += float(val)
            stat_cols.append(dict(cd))
    n_st_base = len(data['stat_cH']); n_su2 = len(su2_ops_out); n_anti = len(anti_reps)
    for (_, _, _, _, d) in anti_reps:
        stat_cols.append({c: float(v) for c, v in d.items()})
    ti_cols = [{id_nup: 2.0}]
    for cid, _ in by_ti.get(0, []): ti_cols.append({cid: 1.0})
    for t_abs, lst in by_ti.items():
        if t_abs < 2 or len(lst) < 2: continue
        c0_, s0_ = lst[0]
        for cj, sj in lst[1:]: ti_cols.append({c0_: float(s0_), cj: -float(sj)})
    n_th = len(ti_cols); n_ns = len(stat_cols)
    rr, cc, vv = [], [], []
    for k in range(K):
        ro = k * (n_cls - 1)
        for jt, d in enumerate(ti_cols):
            for c, dv in d.items():
                if c >= 1: rr.append(ro + c - 1); cc.append(jt); vv.append(dv)
        co = n_th + k * n_ns
        for js, d in enumerate(stat_cols):
            for c, dv in d.items():
                if c >= 1: rr.append(ro + c - 1); cc.append(co + js); vv.append(dv)
    A_sp = sp.csc_matrix((vv, (rr, cc)), shape=(K * (n_cls - 1), n_th + K * n_ns))
    S = 1 << scale_bits; S_m = 1 << mult_bits
    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])

    def solve_one(mu_val, e_val, fixed_K_by_k=None, fixed_lam_e=None, mono_pair=None):
        m_tot = m_avg + (K - 1) * m1
        c_obj = np.zeros(m_tot); c0 = 0.0
        for k in range(K):
            sk = float(knots_s[k])
            cr_k = {id_nup: 2.0 * sk, 0: -sk * 7.0 / 8.0}
            if fixed_K_by_k is not None:
                for cid, val in fixed_K_by_k[k].items(): cr_k[cid] = cr_k.get(cid, 0.0) + float(val)
            if fixed_lam_e is not None and fixed_lam_e != 0.0:
                for cid, val in h_terms: cr_k[cid] = cr_k.get(cid, 0.0) - fixed_lam_e * float(val)
                cr_k[0] = cr_k.get(0, 0.0) + fixed_lam_e * e_val
            pk = p_wt[k]
            for cid, val in cr_k.items():
                w = pk * val; c0 += w * z_base[cid]
                for j, cv in expr_av_cls[cid].items(): c_obj[j] -= w * cv
                if k < K - 1:
                    for j, cv in expr1[cid].items(): c_obj[m_avg + k * m1 + j] -= w * cv
                else:
                    for kk in range(K - 1):
                        for j, cv in expr1[cid].items(): c_obj[m_avg + kk * m1 + j] += w * (p_wt[kk] / p_wt[K - 1]) * cv
        bids = [0, 1] if fixed_K_by_k is not None else [0, 1, 2, 3]
        single = []; blk_meta = []
        for bid in bids:
            by_cls = _raw_by_cls(data, bid, 0, mu_val)
            for iname, U_ir in data['ir_odd']:
                d = U_ir.shape[1]
                B0 = np.zeros((d, d)); ba = defaultdict(lambda: np.zeros((d, d))); bd = defaultdict(lambda: np.zeros((d, d)))
                for cid, Mr in by_cls.items():
                    P = 0.5 * (U_ir.T @ Mr @ U_ir + (U_ir.T @ Mr @ U_ir).T)
                    if abs(z_base[cid]) >= 1e-15: B0 += z_base[cid] * P
                    for j, cv in expr_av_cls[cid].items(): ba[j] -= cv * P
                    for j, cv in expr1[cid].items(): bd[j] -= cv * P
                B0 = 0.5 * (B0 + B0.T)
                single.append((d, B0, _pack_triplets(dt, ba), _pack_triplets(dt, bd)))
                blk_meta.append((bid, iname, U_ir))
        use_e_blk = use_e_ub and (fixed_lam_e is None)
        nb = K * len(single) + (1 if use_e_blk else 0)
        with tempfile.TemporaryDirectory() as td:
            pin = os.path.join(td, "prob.bin"); pout = os.path.join(td, "sol.bin")
            with open(pin, "wb") as f:
                f.write(struct.pack("<2i", m_tot, nb)); f.write(c_obj.tobytes())
                for k in range(K):
                    for (d, B0, aa, ad) in single:
                        nnz = (0 if aa is None else len(aa)) + (1 if k < K - 1 else (K - 1)) * (0 if ad is None else len(ad))
                        f.write(struct.pack("<2i", d, nnz)); f.write(np.ascontiguousarray(B0).tobytes())
                        if aa is not None: f.write(aa.tobytes())
                        if ad is not None:
                            if k < K - 1:
                                a2 = ad.copy(); a2['i'] += m_avg + k * m1; f.write(a2.tobytes())
                            else:
                                for kk in range(K - 1):
                                    a2 = ad.copy(); a2['i'] += m_avg + kk * m1
                                    a2['v'] = -(p_wt[kk] / p_wt[K - 1]) * a2['v']; f.write(a2.tobytes())
                if use_e_blk:
                    ce = e_val - sum(v * z_base[c] for c, v in h_terms)
                    ha = defaultdict(float)
                    for c, v in h_terms:
                        for j, cv in expr_av_cls[c].items(): ha[j] += v * cv
                    ha = {j: v for j, v in ha.items() if abs(v) > 1e-14}
                    f.write(struct.pack("<2i", 1, len(ha))); f.write(struct.pack("<1d", ce))
                    if ha:
                        ks = sorted(ha.keys()); arr = np.empty(len(ks), dtype=dt)
                        arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0; arr['v'] = [ha[j] for j in ks]
                        f.write(arr.tobytes())
            cTy, pObj, gap, rp, rd, st, y, X_list = _run_pdip_solve(pin, pout, threads, max_iter, tol)
        nbk = len(single)
        lam_f = float(fixed_lam_e) if fixed_lam_e is not None else (max(0.0, float(X_list[-1][0, 0])) if use_e_blk else 0.0)
        lam_s = _f2str(lam_f, S_m) if use_e_ub else "0"; lam_r = float(Fraction(lam_s))
        knot_blocks = []; Pr_by_k = []; R_k_list = []
        for k in range(K):
            P_by_b = defaultdict(lambda: np.zeros((p, p)))
            for ib, (bid, iname, U_ir) in enumerate(blk_meta):
                Xk = X_list[k * nbk + ib]
                P_by_b[bid] += (U_ir @ (0.5 * (Xk + Xk.T)) @ U_ir.T) / p_wt[k]
            cblks = []; acc = defaultdict(float); Prm = {}
            for bid, Pmat in sorted(P_by_b.items()):
                U_list, Pr = _round_psd_to_int(Pmat, S)
                if U_list is None: continue
                cblks.append({"bid": bid, "sub": 0, "scale": S, "U": U_list})
                Prm[bid] = Pr
                _accum_Pr_into_cls(data, Pr, bid, 0, mu_val, acc, 1.0)
            if fixed_K_by_k is not None:
                for c, v in fixed_K_by_k[k].items(): acc[c] += float(v)
            sk = float(knots_s[k]); acc[id_nup] += 2.0 * sk; acc[0] -= sk * 7.0 / 8.0
            knot_blocks.append(cblks); Pr_by_k.append(Prm); R_k_list.append(acc)
        b_ls = np.zeros(K * (n_cls - 1))
        for k in range(K):
            ro = k * (n_cls - 1)
            for c in range(1, n_cls): b_ls[ro + c - 1] = -R_k_list[k].get(c, 0.0)
            if lam_r > 0:
                for c, hv in h_terms:
                    if c >= 1: b_ls[ro + c - 1] += lam_r * hv
        sol = spla.lsqr(A_sp, b_ls, atol=1e-15, btol=1e-15, iter_lim=30000)[0]
        nu_s = _f2str(sol[0], S_m); nu_q = Fraction(nu_s); lam_q = Fraction(lam_s)
        theta_q = defaultdict(Fraction)
        theta_q[id_nup] += 2 * nu_q
        if lam_q > 0:
            for c, hv in h_terms:
                if c >= 1: theta_q[c] -= lam_q * int(hv)
        for jt in range(1, n_th):
            fq = Fraction(int(round(float(sol[jt]) * S_m)), S_m)
            if fq != 0:
                for c, dv in ti_cols[jt].items(): theta_q[c] += fq * int(round(dv))
        theta_spec = [[str(qv), [[t, s, x, y] for (t, s, x, y) in data['cls_list'][cid][1]]]
                      for cid, qv in sorted(theta_q.items()) if qv != 0]
        knots_out = []
        for k in range(K):
            co = n_th + k * n_ns
            st_s = [_f2str(sol[co + j], S_m) for j in range(n_st_base)]
            su_s = [_f2str(sol[co + n_st_base + j], S_m) for j in range(n_su2)]
            an_out = _pack_anti(sol[co + n_st_base + n_su2 : co + n_ns], anti_reps, S_m)
            knots_out.append({"blocks": knot_blocks[k], "stat": st_s, "su2": su_s, "anti": an_out})
        return {"knots": knots_out, "theta": theta_spec, "theta_nu": nu_s, "theta_lam_e": lam_s}, Pr_by_k, lam_r, gap

    if mu0_f == mu1_f:
        t0, _, _, gap = solve_one(float(mu0_f), float(e0_f) if use_e_ub else 0.0)
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": "pw", "objective": "main", "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e0_f) if use_e_ub else None, "b_claimed": "1", "degree": 0,
            "knots_s": [str(s) for s in knots_s],
            "ops": [op_to_spec(o) for o in data['ops']], "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": su2_ops_out, "terms": [t0], "majorants": {"all_ge_5": ["1"]},
        }
    else:
        E0_v, E1_v = (float(e0_f), float(e1_f)) if use_e_ub else (0.0, 0.0)
        affine = use_e_ub and (e0_f != e1_f)
        t0, Pr0, lam0, g0 = solve_one(float(mu0_f), E0_v)
        t1, Pr1, lam1, g1 = solve_one(float(mu1_f), E1_v)
        lam_sh = None
        if affine:
            lam_sh = float(Fraction(int(round(0.5 * (lam0 + lam1) * S_m)), S_m))
            t0, Pr0, _, g0 = solve_one(float(mu0_f), E0_v, None, lam_sh)
            t1, Pr1, _, g1 = solve_one(float(mu1_f), E1_v, None, lam_sh)
        Kc = []
        for k in range(K):
            kc = defaultdict(float)
            for bid, Pr in Pr0[k].items():
                if bid in (2, 3): _accum_Pr_into_cls(data, Pr, bid, 0, float(mu1_f), kc, 0.5)
            for bid, Pr in Pr1[k].items():
                if bid in (2, 3): _accum_Pr_into_cls(data, Pr, bid, 0, float(mu0_f), kc, 0.5)
            Kc.append(kc)
        tm, _, _, gm = solve_one(float(mu0_f), 0.5 * (E0_v + E1_v), Kc, lam_sh)
        gap = max(g0, gm, g1)
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": "pw", "objective": "main", "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e0_f) if (use_e_ub and not affine) else None,
            "e_ub_interval": [str(e0_f), str(e1_f)] if affine else None,
            "b_claimed": "1", "degree": 2, "knots_s": [str(s) for s in knots_s],
            "ops": [op_to_spec(o) for o in data['ops']], "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": su2_ops_out, "terms": [t0, tm, t1], "majorants": {"all_ge_5": ["1"]},
        }
    _, l1_res, C_knots = vx.verify_pw_cert(cert)
    c_ge5 = fit_cheb_majorant_exact(knots_s, C_knots, deg=4, cos4_max=None)
    majs = {"all_ge_5": [str(x) for x in c_ge5]}
    ub_max = c_ge5[0]
    if cos4_max_f is not None:
        c_j4 = fit_cheb_majorant_exact(knots_s, C_knots, deg=4, cos4_max=cos4_max_f)
        majs["J4"] = {"cos4_max": str(cos4_max_f), "coeffs": [str(x) for x in c_j4]}
        ub_max = max(ub_max, c_j4[0])
    cert["majorants"] = majs
    cert["b_claimed"] = str(Fraction((ub_max.numerator * 1000000 + ub_max.denominator - 1) // ub_max.denominator, 1000000))
    return cert, float(ub_max), gap, float(l1_res)


def export_pw_f3_k2_anti(data, mu0_f, mu1_f, e0_f=None, e1_f=None, use_su2=False,
                         scale_bits=20, mult_bits=24, threads=16, max_iter=60, tol=1e-9, sgn=1, deg=1):
    """Degree-0, degree-1 (EXACT monotone K_p(mu1), K_h(mu0)!), or degree-2 pointwise exact exporter
    for nonnegative degree-3 weight f3(+-s) (K=2, alphas=[0, 1])!
    """
    assert data['mode'] == 'pw' and mu0_f <= mu1_f and sgn in (1, -1)
    pw_kind = "f3_k2" if sgn == 1 else "f3_k2_minus"
    use_e_ub = (e0_f is not None)
    if mu0_f < mu1_f and use_e_ub:
        assert e1_f is not None
    anti_reps = extract_anti_reps(data)
    n_cls = data['n_cls']; ti_id = data['ti_id']; id_nup = data['id_nup'][0]; h_terms = data['h_sub'][0]; p = data['n_ops']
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
        if ek == 1 and not use_su2:
            continue
        d = {}
        for c, v in terms:
            d[c] = d.get(c, 0.0) + float(v)
        eq1.append((d, 0.0))
    for (_, _, _, _, d) in anti_reps:
        eq1.append(({c: float(v) for c, v in d.items()}, 0.0))
    z0_1, expr1, m1, mr = af.sparse_eliminate(eq1, n_cls, protect=[0, id_nup])
    assert mr < 1e-7
    by_ti = defaultdict(list)
    for cid in range(1, n_cls):
        t = ti_id[cid]
        if t == 0:
            by_ti[0].append((cid, 1))
        elif abs(t) >= 2:
            by_ti[abs(t)].append((cid, 1 if t > 0 else -1))
    sh_eq = [(dict(expr1[id_nup]), 7.0 / 16.0 - z0_1[id_nup])]
    for cid, _ in by_ti.get(0, []):
        sh_eq.append((dict(expr1[cid]), -z0_1[cid]))
    for t_abs, lst in by_ti.items():
        if t_abs < 2 or len(lst) < 2:
            continue
        c0_, s0_ = lst[0]
        for cj, sj in lst[1:]:
            d = {}
            for j, v in expr1[c0_].items():
                d[j] = d.get(j, 0.0) + s0_ * v
            for j, v in expr1[cj].items():
                d[j] = d.get(j, 0.0) - sj * v
            sh_eq.append((d, -(s0_ * z0_1[c0_] - sj * z0_1[cj])))
    y_avg0, expr_avg, m_avg, mr2 = af.sparse_eliminate(sh_eq, m1)
    assert mr2 < 1e-7
    z_base = z0_1.copy()
    expr_av_cls = [None] * n_cls
    for c in range(n_cls):
        dc = {}
        for j, cv in expr1[c].items():
            z_base[c] += cv * y_avg0[j]
            for jj, vv in expr_avg[j].items():
                nv = dc.get(jj, 0.0) + cv * vv
                if abs(nv) < 1e-13:
                    if jj in dc:
                        del dc[jj]
                else:
                    dc[jj] = nv
        expr_av_cls[c] = dc

    alphas = [Fraction(0), Fraction(1)]
    K = 2
    p_wt = [249.0 / 338.0, 89.0 / 338.0]  # normalized weights summing to 1 (total scale = 169/72)

    stat_cols = []
    for st_op in data['stat_cH']:
        cd = defaultdict(float)
        for m, v in st_op.items():
            ck, cs = vx.canonicalize_mon(m, 0, "pw", cache_v)
            if ck is not None and ck in cls_key_to_cid:
                cid, cs2 = cls_key_to_cid[ck]; cd[cid] += float(v) * cs * cs2
        stat_cols.append(dict(cd))
    su2_ops_out = []
    if use_su2:
        su2_ops_out = data['su2_gens']
        for terms in [t for ek, t in data['eqs_raw'] if ek == 1]:
            cd = defaultdict(float)
            for cid, val in terms:
                cd[cid] += float(val)
            stat_cols.append(dict(cd))
    n_st_base = len(data['stat_cH']); n_su2 = len(su2_ops_out)
    for (_, _, _, _, d) in anti_reps:
        stat_cols.append({c: float(v) for c, v in d.items()})
    ti_cols = [{id_nup: 2.0}]
    for cid, _ in by_ti.get(0, []):
        ti_cols.append({cid: 1.0})
    for t_abs, lst in by_ti.items():
        if t_abs < 2 or len(lst) < 2:
            continue
        c0_, s0_ = lst[0]
        for cj, sj in lst[1:]:
            ti_cols.append({c0_: float(s0_), cj: -float(sj)})
    n_th = len(ti_cols); n_ns = len(stat_cols)
    rr, cc, vv = [], [], []
    for k in range(K):
        ro = k * (n_cls - 1)
        for jt, d in enumerate(ti_cols):
            for c, dv in d.items():
                if c >= 1:
                    rr.append(ro + c - 1); cc.append(jt); vv.append(dv)
        co = n_th + k * n_ns
        for js, d in enumerate(stat_cols):
            for c, dv in d.items():
                if c >= 1:
                    rr.append(ro + c - 1); cc.append(co + js); vv.append(dv)
    A_sp = sp.csc_matrix((vv, (rr, cc)), shape=(K * (n_cls - 1), n_th + K * n_ns))
    S = 1 << scale_bits; S_m = 1 << mult_bits
    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])

    def solve_one(mu_val, e_val, fixed_K_by_k=None, fixed_lam_e=None, mono_pair=None):
        m_tot = m_avg + m1
        c_obj = np.zeros(m_tot); c0 = 0.0
        for k in range(K):
            ak = float(alphas[k]) * float(sgn)
            cr_k = {id_nup: 2.0 * ak, 0: -ak * 7.0 / 8.0}
            if fixed_K_by_k is not None:
                for cid, val in fixed_K_by_k[k].items():
                    cr_k[cid] = cr_k.get(cid, 0.0) + float(val)
            if fixed_lam_e is not None and fixed_lam_e != 0.0:
                for cid, val in h_terms:
                    cr_k[cid] = cr_k.get(cid, 0.0) - fixed_lam_e * float(val)
                cr_k[0] = cr_k.get(0, 0.0) + fixed_lam_e * e_val
            pk = p_wt[k]
            for cid, val in cr_k.items():
                w = pk * val; c0 += w * z_base[cid]
                for j, cv in expr_av_cls[cid].items():
                    c_obj[j] -= w * cv
                if k == 0:
                    for j, cv in expr1[cid].items():
                        c_obj[m_avg + j] -= w * cv
                else:
                    for j, cv in expr1[cid].items():
                        c_obj[m_avg + j] += w * (p_wt[0] / p_wt[1]) * cv
        bids = [0, 1] if fixed_K_by_k is not None else [0, 1, 2, 3]
        single = []; blk_meta = []
        for bid in bids:
            mu_eff = (mono_pair[1] if bid == 2 else (mono_pair[0] if bid == 3 else 0.0)) if mono_pair is not None else mu_val
            by_cls = _raw_by_cls(data, bid, 0, mu_eff)
            for iname, U_ir in data['ir_odd']:
                d = U_ir.shape[1]
                B0 = np.zeros((d, d)); ba = defaultdict(lambda: np.zeros((d, d))); bd = defaultdict(lambda: np.zeros((d, d)))
                for cid, Mr in by_cls.items():
                    P = 0.5 * (U_ir.T @ Mr @ U_ir + (U_ir.T @ Mr @ U_ir).T)
                    if abs(z_base[cid]) >= 1e-15:
                        B0 += z_base[cid] * P
                    for j, cv in expr_av_cls[cid].items():
                        ba[j] -= cv * P
                    for j, cv in expr1[cid].items():
                        bd[j] -= cv * P
                B0 = 0.5 * (B0 + B0.T)
                single.append((d, B0, _pack_triplets(dt, ba), _pack_triplets(dt, bd)))
                blk_meta.append((bid, iname, U_ir, mu_eff))
        use_e_blk = use_e_ub and (fixed_lam_e is None)
        nb = K * len(single) + (1 if use_e_blk else 0)
        with tempfile.TemporaryDirectory() as td:
            pin = os.path.join(td, "prob.bin"); pout = os.path.join(td, "sol.bin")
            with open(pin, "wb") as f:
                f.write(struct.pack("<2i", m_tot, nb)); f.write(c_obj.tobytes())
                for k in range(K):
                    for (d, B0, aa, ad) in single:
                        nnz = (0 if aa is None else len(aa)) + (0 if ad is None else len(ad))
                        f.write(struct.pack("<2i", d, nnz)); f.write(np.ascontiguousarray(B0).tobytes())
                        if aa is not None:
                            f.write(aa.tobytes())
                        if ad is not None:
                            a2 = ad.copy(); a2['i'] += m_avg
                            if k == 1:
                                a2['v'] = -(p_wt[0] / p_wt[1]) * a2['v']
                            f.write(a2.tobytes())
                if use_e_blk:
                    ce = e_val - sum(v * z_base[c] for c, v in h_terms)
                    ha = defaultdict(float)
                    for c, v in h_terms:
                        for j, cv in expr_av_cls[c].items():
                            ha[j] += v * cv
                    ha = {j: v for j, v in ha.items() if abs(v) > 1e-14}
                    f.write(struct.pack("<2i", 1, len(ha))); f.write(struct.pack("<1d", ce))
                    if ha:
                        ks = sorted(ha.keys()); arr = np.empty(len(ks), dtype=dt)
                        arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0; arr['v'] = [ha[j] for j in ks]
                        f.write(arr.tobytes())
            cTy, pObj, gap, rp, rd, st, y, X_list = _run_pdip_solve(pin, pout, threads, max_iter, tol)
        nbk = len(single)
        lam_f = float(fixed_lam_e) if fixed_lam_e is not None else (max(0.0, float(X_list[-1][0, 0])) if use_e_blk else 0.0)
        lam_s = _f2str(lam_f, S_m) if use_e_ub else "0"; lam_r = float(Fraction(lam_s))
        knot_blocks = []; Pr_by_k = []; R_k_list = []
        for k in range(K):
            P_by_b = defaultdict(lambda: np.zeros((p, p)))
            mu_by_b = {}
            for ib, (bid, iname, U_ir, mu_eff) in enumerate(blk_meta):
                Xk = X_list[k * nbk + ib]
                P_by_b[bid] += (U_ir @ (0.5 * (Xk + Xk.T)) @ U_ir.T) / p_wt[k]
                mu_by_b[bid] = mu_eff
            cblks = []; acc = defaultdict(float); Prm = {}
            for bid, Pmat in sorted(P_by_b.items()):
                U_list, Pr = _round_psd_to_int(Pmat, S)
                if U_list is None:
                    continue
                cblks.append({"bid": bid, "sub": 0, "scale": S, "U": U_list})
                Prm[bid] = Pr
                _accum_Pr_into_cls(data, Pr, bid, 0, mu_by_b[bid], acc, 1.0)
            if fixed_K_by_k is not None:
                for c, v in fixed_K_by_k[k].items():
                    acc[c] += float(v)
            ak = float(alphas[k]) * float(sgn); acc[id_nup] += 2.0 * ak; acc[0] -= ak * 7.0 / 8.0
            knot_blocks.append(cblks); Pr_by_k.append(Prm); R_k_list.append(acc)
        b_ls = np.zeros(K * (n_cls - 1))
        for k in range(K):
            ro = k * (n_cls - 1)
            for c in range(1, n_cls):
                b_ls[ro + c - 1] = -R_k_list[k].get(c, 0.0)
            if lam_r > 0:
                for c, hv in h_terms:
                    if c >= 1:
                        b_ls[ro + c - 1] += lam_r * hv
        sol = spla.lsqr(A_sp, b_ls, atol=1e-15, btol=1e-15, iter_lim=30000)[0]
        nu_s = _f2str(sol[0], S_m); nu_q = Fraction(nu_s); lam_q = Fraction(lam_s)
        theta_q = defaultdict(Fraction)
        theta_q[id_nup] += 2 * nu_q
        if lam_q > 0:
            for c, hv in h_terms:
                if c >= 1:
                    theta_q[c] -= lam_q * int(hv)
        for jt in range(1, n_th):
            fq = Fraction(int(round(float(sol[jt]) * S_m)), S_m)
            if fq != 0:
                for c, dv in ti_cols[jt].items():
                    theta_q[c] += fq * int(round(dv))
        theta_spec = [[str(qv), [[t, s, x, y] for (t, s, x, y) in data['cls_list'][cid][1]]]
                      for cid, qv in sorted(theta_q.items()) if qv != 0]
        knots_out = []
        for k in range(K):
            co = n_th + k * n_ns
            st_s = [_f2str(sol[co + j], S_m) for j in range(n_st_base)]
            su_s = [_f2str(sol[co + n_st_base + j], S_m) for j in range(n_su2)]
            an_out = _pack_anti(sol[co + n_st_base + n_su2 : co + n_ns], anti_reps, S_m)
            knots_out.append({"blocks": knot_blocks[k], "stat": st_s, "su2": su_s, "anti": an_out})
        return {"knots": knots_out, "theta": theta_spec, "theta_nu": nu_s, "theta_lam_e": lam_s}, Pr_by_k, lam_r, gap

    if mu0_f == mu1_f:
        t0, _, _, gap = solve_one(float(mu0_f), float(e0_f) if use_e_ub else 0.0)
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": "pw", "pw_kind": pw_kind, "objective": "main", "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e0_f) if use_e_ub else None, "b_claimed": "1", "degree": 0,
            "alphas": ["0", "1"],
            "ops": [op_to_spec(o) for o in data['ops']], "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": su2_ops_out, "terms": [t0],
        }
    elif deg == 1:
        e_max = max(e0_f, e1_f) if use_e_ub else None
        t0, _, _, gap = solve_one(0.0, float(e_max) if use_e_ub else 0.0, mono_pair=(float(mu0_f), float(mu1_f)))
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": "pw", "pw_kind": pw_kind, "objective": "main", "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e_max) if use_e_ub else None, "b_claimed": "1", "degree": 1,
            "alphas": ["0", "1"],
            "ops": [op_to_spec(o) for o in data['ops']], "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": su2_ops_out, "terms": [t0],
        }
    else:
        E0_v, E1_v = (float(e0_f), float(e1_f)) if use_e_ub else (0.0, 0.0)
        affine = use_e_ub and (e0_f != e1_f)
        t0, Pr0, lam0, g0 = solve_one(float(mu0_f), E0_v)
        t1, Pr1, lam1, g1 = solve_one(float(mu1_f), E1_v)
        lam_sh = None
        if affine:
            lam_sh = float(Fraction(int(round(0.5 * (lam0 + lam1) * S_m)), S_m))
            t0, Pr0, _, g0 = solve_one(float(mu0_f), E0_v, None, lam_sh)
            t1, Pr1, _, g1 = solve_one(float(mu1_f), E1_v, None, lam_sh)
        Kc = []
        for k in range(K):
            kc = defaultdict(float)
            for bid, Pr in Pr0[k].items():
                if bid in (2, 3):
                    _accum_Pr_into_cls(data, Pr, bid, 0, float(mu1_f), kc, 0.5)
            for bid, Pr in Pr1[k].items():
                if bid in (2, 3):
                    _accum_Pr_into_cls(data, Pr, bid, 0, float(mu0_f), kc, 0.5)
            Kc.append(kc)
        tm, _, _, gm = solve_one(float(mu0_f), 0.5 * (E0_v + E1_v), Kc, lam_sh)
        gap = max(g0, gm, g1)
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": "pw", "pw_kind": pw_kind, "objective": "main", "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e0_f) if (use_e_ub and not affine) else None,
            "e_ub_interval": [str(e0_f), str(e1_f)] if affine else None,
            "b_claimed": "1", "degree": 2, "alphas": ["0", "1"],
            "ops": [op_to_spec(o) for o in data['ops']], "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": su2_ops_out, "terms": [t0, tm, t1],
        }
    ub_ex, l1_res, _ = vx.verify_pw_cert(cert)
    cert["b_claimed"] = str(Fraction((ub_ex.numerator * 1000000 + ub_ex.denominator - 1) // ub_ex.denominator, 1000000))
    return cert, float(ub_ex), gap, float(l1_res)
