"""Exact degree-0 and degree-2 pointwise (pw) certificate exporter with J4 & all_ge_5 Chebyshev majorants."""
import math
import os
import struct
import subprocess
import tempfile
from collections import defaultdict
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import all_families_driver as af
import verify_h19_exact as vx
from export_cert_v2 import (
    op_to_spec, _round_psd_to_int, _f2str, _raw_by_cls,
    _accum_Pr_into_cls, _run_pdip_solve, _pack_triplets, fit_cheb_majorant_exact
)


def _setup_pw_elim(data, K, use_su2):
    n_cls = data['n_cls']; ti_id = data['ti_id']; id_nup = data['id_nup'][0]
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

    # Knots spanning [-1, 1] with strictly positive trapezoid weights
    knots_s = [Fraction(-1)]
    for k in range(1, K - 1):
        val = -math.cos(math.pi * k / (K - 1))
        knots_s.append(Fraction(int(round(val * 1000)), 1000))
    knots_s.append(Fraction(1))
    wt_raw = [0.5 if k in (0, K - 1) else 1.0 for k in range(K)]
    p_wt = [w / sum(wt_raw) for w in wt_raw]

    # Stat + SU(2) + TI columns for exact multiplier recovery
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
    ti_cols = [{id_nup: 2.0}]
    for cid, _ in by_ti.get(0, []):
        ti_cols.append({cid: 1.0})
    for t_abs, lst in by_ti.items():
        if t_abs < 2 or len(lst) < 2: continue
        c0_, s0_ = lst[0]
        for cj, sj in lst[1:]:
            ti_cols.append({c0_: float(s0_), cj: -float(sj)})
    n_th = len(ti_cols); n_ns = len(stat_cols)
    rr, cc, vv = [], [], []
    for k in range(K):
        row_off = k * (n_cls - 1)
        for jt, d in enumerate(ti_cols):
            for c, dv in d.items():
                if c >= 1: rr.append(row_off + c - 1); cc.append(jt); vv.append(dv)
        col_off = n_th + k * n_ns
        for js, d in enumerate(stat_cols):
            for c, dv in d.items():
                if c >= 1: rr.append(row_off + c - 1); cc.append(col_off + js); vv.append(dv)
    A_sp = sp.csc_matrix((vv, (rr, cc)), shape=(K * (n_cls - 1), n_th + K * n_ns))

    return dict(z0_1=z0_1, expr1=expr1, m1=m1, z_base=z_base, expr_av_cls=expr_av_cls,
                m_avg=m_avg, knots_s=knots_s, p_wt=p_wt, A_sp=A_sp, ti_cols=ti_cols,
                n_th=n_th, n_ns=n_ns, su2_ops_out=su2_ops_out)


def _solve_pw_one(data, ctx, mu_val, e_ub_val, use_e_ub, fixed_K_by_k=None, fixed_lam_e=None,
                  scale_bits=20, mult_bits=24, threads=32, max_iter=60, tol=1e-9):
    K = len(ctx['knots_s']); p_wt = ctx['p_wt']; knots_s = ctx['knots_s']
    m1 = ctx['m1']; m_avg = ctx['m_avg']; m_tot = m_avg + (K - 1) * m1
    z_base = ctx['z_base']; expr_av_cls = ctx['expr_av_cls']; expr1 = ctx['expr1']
    id_nup = data['id_nup'][0]; h_terms = data['h_sub'][0]; p = data['n_ops']; n_cls = data['n_cls']

    # Build linear objective: sum_k p_k * (s_k * (2 n_up - 7/8) + fixed_K_k - fixed_lam_e * h)
    c_obj = np.zeros(m_tot); c0 = 0.0
    for k in range(K):
        sk = float(knots_s[k])
        cr_k = {id_nup: 2.0 * sk, 0: -sk * 7.0 / 8.0}
        if fixed_K_by_k is not None:
            for cid, val in fixed_K_by_k[k].items():
                cr_k[cid] = cr_k.get(cid, 0.0) + float(val)
        if fixed_lam_e is not None and fixed_lam_e != 0.0:
            for cid, val in h_terms:
                cr_k[cid] = cr_k.get(cid, 0.0) - fixed_lam_e * float(val)
            cr_k[0] = cr_k.get(0, 0.0) + fixed_lam_e * e_ub_val
        pk = p_wt[k]
        for cid, val in cr_k.items():
            w = pk * val
            c0 += w * z_base[cid]
            for j, cv in expr_av_cls[cid].items(): c_obj[j] -= w * cv
            if k < K - 1:
                for j, cv in expr1[cid].items(): c_obj[m_avg + k * m1 + j] -= w * cv
            else:
                for kk in range(K - 1):
                    for j, cv in expr1[cid].items(): c_obj[m_avg + kk * m1 + j] += w * (p_wt[kk] / p_wt[K - 1]) * cv

    bids = [0, 1] if fixed_K_by_k is not None else [0, 1, 2, 3]
    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])
    single = []; blk_meta = []
    for bid in bids:
        by_cls = _raw_by_cls(data, bid, 0, mu_val)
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
            single.append((d, B0, _pack_triplets(dt, ba), _pack_triplets(dt, bd)))
            blk_meta.append((bid, iname, U_ir))

    use_e_block = use_e_ub and (fixed_lam_e is None)
    nb = K * len(single) + (1 if use_e_block else 0)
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
            if use_e_block:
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
    lam_e_f = float(fixed_lam_e) if fixed_lam_e is not None else (max(0.0, float(X_list[-1][0, 0])) if use_e_block else 0.0)
    lam_s = _f2str(lam_e_f, S_m) if use_e_ub else "0"
    lam_r = float(Fraction(lam_s))

    knot_blocks = []; Pr_by_k = []; R_k_list = []
    for k in range(K):
        P_by_b = defaultdict(lambda: np.zeros((p, p)))
        for idx_b, (bid, iname, U_ir) in enumerate(blk_meta):
            Xk = X_list[k * n_blk_k + idx_b]
            Xk = 0.5 * (Xk + Xk.T)
            P_by_b[bid] += (U_ir @ Xk @ U_ir.T) / p_wt[k]
        cblks = []; acc = defaultdict(float); Prm = {}
        for bid, Pmat in sorted(P_by_b.items()):
            U_list, Pr = _round_psd_to_int(Pmat, S)
            if U_list is None: continue
            cblks.append({"bid": bid, "sub": 0, "scale": S, "U": U_list})
            Prm[bid] = Pr
            _accum_Pr_into_cls(data, Pr, bid, 0, mu_val, acc, scale=1.0)
        if fixed_K_by_k is not None:
            for c, v in fixed_K_by_k[k].items(): acc[c] += float(v)
        sk = float(knots_s[k])
        acc[id_nup] += 2.0 * sk
        acc[0] -= sk * 7.0 / 8.0
        knot_blocks.append(cblks); Pr_by_k.append(Prm); R_k_list.append(acc)

    b_ls = np.zeros(K * (n_cls - 1))
    for k in range(K):
        row_off = k * (n_cls - 1)
        for c in range(1, n_cls): b_ls[row_off + c - 1] = -R_k_list[k].get(c, 0.0)
        if lam_r > 0:
            for c, hv in h_terms:
                if c >= 1: b_ls[row_off + c - 1] += lam_r * hv
    sol = spla.lsqr(ctx['A_sp'], b_ls, atol=1e-12, btol=1e-12, iter_lim=6000)[0]

    nu_s = _f2str(sol[0], S_m); nu_q = Fraction(nu_s); lam_q = Fraction(lam_s)
    theta_q = defaultdict(Fraction)
    theta_q[id_nup] += 2 * nu_q
    if lam_q > 0:
        for c, hv in h_terms:
            if c >= 1: theta_q[c] -= lam_q * int(hv)
    for jt in range(1, ctx['n_th']):
        fq = Fraction(int(round(float(sol[jt]) * S_m)), S_m)
        if fq != 0:
            for c, dv in ctx['ti_cols'][jt].items():
                theta_q[c] += fq * int(round(dv))
    theta_spec = []
    for cid, qv in sorted(theta_q.items()):
        if qv == 0: continue
        _, mon_c = data['cls_list'][cid]
        theta_spec.append([str(qv), [[t, s, x, y] for (t, s, x, y) in mon_c]])

    n_st_base = len(data['stat_cH']); n_su2 = len(ctx['su2_ops_out'])
    knots_out = []
    for k in range(K):
        col_off = ctx['n_th'] + k * ctx['n_ns']
        st_s = [_f2str(sol[col_off + j], S_m) for j in range(n_st_base)]
        su_s = [_f2str(sol[col_off + n_st_base + j], S_m) for j in range(n_su2)]
        knots_out.append({"blocks": knot_blocks[k], "stat": st_s, "su2": su_s})
    term = {"knots": knots_out, "theta": theta_spec, "theta_nu": nu_s, "theta_lam_e": lam_s}
    return term, Pr_by_k, lam_r, gap, c0 - pObj


def export_pw_cert(data, mu0_f, mu1_f, K=5, e0_f=None, e1_f=None, cos4_max_f=None,
                   use_su2=False, scale_bits=20, mult_bits=24, threads=32, max_iter=60, tol=1e-9):
    """Export degree=0 (mu0==mu1) or degree=2 (fixed-endpoint, supports affine e_ub_interval!) pw cert + all_ge_5 & J4 majorants!"""
    assert data['mode'] == 'pw' and mu0_f <= mu1_f
    use_e_ub = (e0_f is not None)
    if mu0_f < mu1_f and use_e_ub:
        assert e1_f is not None
    ctx = _setup_pw_elim(data, K, use_su2)
    knots_s = ctx['knots_s']

    if mu0_f == mu1_f:
        t0, _, _, gap, b_est = _solve_pw_one(data, ctx, float(mu0_f), float(e0_f) if use_e_ub else 0.0,
                                             use_e_ub, None, None, scale_bits, mult_bits, threads, max_iter, tol)
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": "pw", "objective": "main", "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e0_f) if use_e_ub else None, "b_claimed": "1",
            "degree": 0, "knots_s": [str(s) for s in knots_s],
            "ops": [op_to_spec(o) for o in data['ops']],
            "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": ctx['su2_ops_out'], "terms": [t0], "majorants": {"all_ge_5": ["1"]},
        }
    else:
        E0_v = float(e0_f) if use_e_ub else 0.0
        E1_v = float(e1_f) if use_e_ub else 0.0
        # Solve endpoints first to get optimal lam_e (if affine e0 != e1, share lam_shared!)
        t0, Pr0, lam0, g0, b0 = _solve_pw_one(data, ctx, float(mu0_f), E0_v, use_e_ub, None, None,
                                              scale_bits, mult_bits, threads, max_iter, tol)
        t1, Pr1, lam1, g1, b1 = _solve_pw_one(data, ctx, float(mu1_f), E1_v, use_e_ub, None, None,
                                              scale_bits, mult_bits, threads, max_iter, tol)
        affine = use_e_ub and (e0_f != e1_f)
        lam_sh = None
        if affine:
            lam_sh = float(Fraction(int(round(0.5 * (lam0 + lam1) * (1 << mult_bits))), 1 << mult_bits))
            t0, Pr0, _, g0, b0 = _solve_pw_one(data, ctx, float(mu0_f), E0_v, True, None, lam_sh,
                                               scale_bits, mult_bits, threads, max_iter, tol)
            t1, Pr1, _, g1, b1 = _solve_pw_one(data, ctx, float(mu1_f), E1_v, True, None, lam_sh,
                                               scale_bits, mult_bits, threads, max_iter, tol)
        K_cross = []
        for k in range(K):
            kc = defaultdict(float)
            for bid, Pr in Pr0[k].items():
                if bid in (2, 3): _accum_Pr_into_cls(data, Pr, bid, 0, float(mu1_f), kc, scale=0.5)
            for bid, Pr in Pr1[k].items():
                if bid in (2, 3): _accum_Pr_into_cls(data, Pr, bid, 0, float(mu0_f), kc, scale=0.5)
            K_cross.append(kc)
        tm, _, _, gm, bm = _solve_pw_one(data, ctx, float(mu0_f), 0.5 * (E0_v + E1_v), use_e_ub, K_cross, lam_sh,
                                         scale_bits, mult_bits, threads, max_iter, tol)
        gap = max(g0, gm, g1); b_est = max(b0, bm, b1)
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": "pw", "objective": "main", "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e0_f) if (use_e_ub and not affine) else None,
            "e_ub_interval": [str(e0_f), str(e1_f)] if affine else None,
            "b_claimed": "1", "degree": 2, "knots_s": [str(s) for s in knots_s],
            "ops": [op_to_spec(o) for o in data['ops']],
            "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": ctx['su2_ops_out'], "terms": [t0, tm, t1], "majorants": {"all_ge_5": ["1"]},
        }

    # Verify once to obtain EXACT C_knots, then fit exact rational Chebyshev-Bernstein majorants!
    _, l1_res, C_knots = vx.verify_pw_cert(cert)
    c_ge5 = fit_cheb_majorant_exact(knots_s, C_knots, deg=4, cos4_max=None)
    majs = {"all_ge_5": [str(x) for x in c_ge5]}
    ub_max = c_ge5[0]
    if cos4_max_f is not None:
        c_j4 = fit_cheb_majorant_exact(knots_s, C_knots, deg=4, cos4_max=cos4_max_f)
        majs["J4"] = {"cos4_max": str(cos4_max_f), "coeffs": [str(x) for x in c_j4]}
        ub_max = max(ub_max, c_j4[0])
    cert["majorants"] = majs
    cert["b_claimed"] = str(Fraction(math.ceil(float(ub_max) * 1000000), 1000000))
    return cert, float(ub_max), gap, float(l1_res)
