"""Reproducible exact-certificate bundle generator for PC-4354 Block H19.

Reads a JSON plan file (or uses the default winning plan), runs h19_local_engine_v2 + h19_pdip,
exports deterministic gzip (-n) exact-integer U U^T / S^2 certificates for all 8 wave families
covering the entire convexity mu-window [mu_min, mu_max], writes certs/bundle.json with SHA-256
digests, and verifies the complete bundle with standalone zero-trust verify_all_h19.py!

Usage:
  python3 generate_h19_bundle.py <plan.json> <out_certs_dir> [threads]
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

# Allow importing sibling modules in generators/ and parent repo/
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
    _build_neutral_cols_periodic, _solve_mults_sparse, _raw_by_cls,
    _accum_Pr_into_cls, _obj_raw, _eliminate_periodic, _run_pdip_solve,
    export_periodic_deg3_cross,
)
from export_pw_v2 import export_pw_cert


def _e_ub_f(mu_f, e78_f, e1_f, e34_f):
    return min(e78_f, e1_f - mu_f / 8, e34_f + mu_f / 8)


def _t4_f(c):
    c2 = c * c
    return 8 * c2 * c2 - 8 * c2 + 1


def _write_gz_deterministic(path, obj):
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with open(path, "wb") as f_raw:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=f_raw, mtime=0) as gz:
            gz.write(raw)
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def export_periodic_deg2_affine(data, mu0_f, mu1_f, obj_kind='main', e0_f=None, e1_f=None,
                                use_su2=False, scale_bits=20, mult_bits=24, threads=32,
                                max_iter=60, tol=1e-9, neutral_cache=None):
    """Fixed-endpoint degree-2 periodic exporter supporting affine e_ub_interval = [e0_f, e1_f] via shared lam_e!"""
    assert mu0_f <= mu1_f
    use_e_ub = (e0_f is not None)
    if mu0_f < mu1_f and use_e_ub:
        assert e1_f is not None
    n_sub = data['n_sub']; n_act = data['n_act_sub']; p = data['n_ops']; n_cls = data['n_cls']
    z0, expr, my = _eliminate_periodic(data, use_su2)
    c_raw_base = _obj_raw(data, obj_kind)
    if neutral_cache is None:
        A_sp, su2_ops_out, n_stat_tot, n_su2_tot = _build_neutral_cols_periodic(data, use_su2)
    else:
        A_sp, su2_ops_out, n_stat_tot, n_su2_tot = neutral_cache
    S = 1 << scale_bits; S_m = 1 << mult_bits
    dt = np.dtype([('i', '<i4'), ('r', '<i4'), ('c', '<i4'), ('pad', '<i4'), ('v', '<f8')])
    hr = defaultdict(float)
    for s in range(n_sub):
        for cid, val in data['h_sub'][s]:
            hr[cid] += val / n_sub

    def solve_one(mu_val, e_val, fixed_K_cls=None, fixed_lam_e=None):
        c_raw = dict(c_raw_base)
        if fixed_K_cls is not None:
            for c, v in fixed_K_cls.items():
                c_raw[c] = c_raw.get(c, 0.0) + float(v)
        if fixed_lam_e is not None and fixed_lam_e != 0.0:
            for c, v in hr.items():
                c_raw[c] = c_raw.get(c, 0.0) - fixed_lam_e * float(v)
            c_raw[0] = c_raw.get(0, 0.0) + fixed_lam_e * e_val
        c0 = sum(v * z0[c] for c, v in c_raw.items())
        c_obj = np.zeros(my)
        for c, v in c_raw.items():
            for j, cv in expr[c].items():
                c_obj[j] -= v * cv
        bids = [0, 1] if fixed_K_cls is not None else [0, 1, 2, 3]
        use_e_blk = use_e_ub and (fixed_lam_e is None)
        nb = len(bids) * n_act * len(data['ir_odd']) + (1 if use_e_blk else 0)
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
                if use_e_blk:
                    ce = e_val - sum(v * z0[c] for c, v in hr.items())
                    ha = defaultdict(float)
                    for c, v in hr.items():
                        for j, cv in expr[c].items():
                            ha[j] += v * cv
                    ha = {j: v for j, v in ha.items() if abs(v) > 1e-14}
                    f.write(struct.pack("<2i", 1, len(ha)))
                    f.write(struct.pack("<1d", ce))
                    if ha:
                        ks = sorted(ha.keys())
                        arr = np.empty(len(ks), dtype=dt)
                        arr['i'] = ks; arr['r'] = 0; arr['c'] = 0; arr['pad'] = 0
                        arr['v'] = [ha[j] for j in ks]
                        f.write(arr.tobytes())
            cTy, pObj, gap, rp, rd, st, y, X_list = _run_pdip_solve(pin, pout, threads, max_iter, tol)
        P_by_bs = defaultdict(lambda: np.zeros((p, p)))
        for (bid, sub, iname, U_ir), Xk in zip(blk_meta, X_list[:len(blk_meta)]):
            Xk = 0.5 * (Xk + Xk.T)
            P_by_bs[(bid, sub)] += U_ir @ Xk @ U_ir.T
        cert_blocks = []; Pr_map = {}; cls_acc = defaultdict(float)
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
        lam_f = float(fixed_lam_e) if fixed_lam_e is not None else (max(0.0, float(X_list[-1][0, 0])) if use_e_blk else 0.0)
        lam_s = _f2str(lam_f, S_m) if use_e_ub else "0"
        lam_r = float(Fraction(lam_s))
        R0 = defaultdict(float)
        for c, v in c_raw_base.items(): R0[c] += v
        for c, v in cls_acc.items(): R0[c] += v
        if lam_r > 0:
            for c, val in hr.items(): R0[c] -= lam_r * val
        nu_s, stat_s, su2_s = _solve_mults_sparse(A_sp, R0, n_stat_tot, n_su2_tot, S_m, n_cls)
        term = {"blocks": cert_blocks, "stat": stat_s, "su2": su2_s, "nu": nu_s, "lam_e": lam_s}
        return term, Pr_map, lam_r, c0 - cTy, c0 - pObj, gap

    if mu0_f == mu1_f:
        t0, _, _, bp, bd, g0 = solve_one(float(mu0_f), float(e0_f) if use_e_ub else 0.0)
        cert = {
            "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
            "mode": data['mode'], "objective": obj_kind,
            "mu_interval": [str(mu0_f), str(mu1_f)],
            "e_ub": str(e0_f) if use_e_ub else None,
            "b_claimed": str(Fraction(math.ceil((max(bp, bd) + 5e-4) * 1000000), 1000000)),
            "degree": 0, "ops": [op_to_spec(o) for o in data['ops']],
            "stat_ops": [op_to_spec(X) for X in data['stat_X']],
            "su2_ops": su2_ops_out, "terms": [t0],
        }
        return cert, max(bp, bd), g0

    E0_v = float(e0_f) if use_e_ub else 0.0
    E1_v = float(e1_f) if use_e_ub else 0.0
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
    b_est = max(bp0, bd0, bpm, bdm, bp1, bd1)
    cert = {
        "schema": "pc4354-h19-exact-v1", "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
        "mode": data['mode'], "objective": obj_kind,
        "mu_interval": [str(mu0_f), str(mu1_f)],
        "e_ub": str(e0_f) if (use_e_ub and not affine) else None,
        "e_ub_interval": [str(e0_f), str(e1_f)] if affine else None,
        "b_claimed": str(Fraction(math.ceil((b_est + 5e-4) * 1000000), 1000000)),
        "degree": 2, "ops": [op_to_spec(o) for o in data['ops']],
        "stat_ops": [op_to_spec(X) for X in data['stat_X']],
        "su2_ops": su2_ops_out, "terms": [t0, tm, t1],
    }
    return cert, b_est, max(g0, gm, g1)


def generate_from_plan(plan_path, out_dir, threads=32):
    os.makedirs(out_dir, exist_ok=True)
    with open(plan_path) as f:
        plan = json.load(f)
    ein = plan["energy_inputs"]
    e_lo = Fraction(ein["e_lo_78"])
    e78 = Fraction(ein["e_up_78"])
    e1 = Fraction(ein["e_up_1"])
    e34 = Fraction(ein["e_up_34"])
    mu_min = 8 * (e_lo - e34)
    mu_max = 8 * (e1 - e_lo)
    cross_34 = 8 * (e78 - e34)
    cross_1 = 8 * (e1 - e78)
    b_target = Fraction(plan["b_target"])
    cos_th4 = Fraction(plan["order4_cos_theta"])
    t4_req = _t4_f(cos_th4)
    use_su2 = bool(plan.get("use_su2", False))
    scale_bits = int(plan.get("scale_bits", 20))
    mult_bits = int(plan.get("mult_bits", 24))

    bundle = {
        "schema": "pc4354-h19-bundle-v1",
        "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
        "energy_inputs": ein,
        "mu_window": [str(mu_min), str(mu_max)],
        "b_target": str(b_target),
        "order4_cos_theta": str(cos_th4),
        "families": {},
    }

    data_cache = {}
    neutral_cache = {}
    for fam, spec in plan["families"].items():
        mode = spec["mode"]
        level = spec["level"]
        deg = int(spec["degree"])
        knots = [Fraction(x) for x in spec["mu_knots"]]
        # Always enforce exact breakpoints included in knots!
        assert knots[0] == mu_min and knots[-1] == mu_max
        assert all(knots[i] < knots[i + 1] for i in range(len(knots) - 1))
        if (mode, level) not in data_cache:
            print(f"Building engine ({mode}, {level})...", flush=True)
            d = build_engine_v2(mode, level)
            data_cache[(mode, level)] = d
            if mode != "pw":
                neutral_cache[(mode, level)] = _build_neutral_cols_periodic(d, use_su2)
        d = data_cache[(mode, level)]
        entries = []
        objs = ["up", "down"] if fam in ("10_3", "11_3") else ["main"]
        for obj_kind in objs:
            for idx in range(len(knots) - 1):
                a, b = knots[idx], knots[idx + 1]
                e0 = _e_ub_f(a, e78, e1, e34)
                e1_v = _e_ub_f(b, e78, e1, e34)
                t0_wall = time.time()
                if fam == "pw":
                    K = int(spec.get("K", 5))
                    cert, ub_f, gap, l1 = export_pw_cert(
                        d, a, b, K=K, e0_f=e0, e1_f=e1_v, cos4_max_f=t4_req,
                        use_su2=use_su2, scale_bits=scale_bits, mult_bits=mult_bits, threads=threads
                    )
                    # Tighten b_claimed already set to exact ceil(ub_f)
                else:
                    nc = neutral_cache[(mode, level)]
                    if deg == 3:
                        cert, b_est, gap = export_periodic_deg3_cross(
                            d, a, b, obj_kind=obj_kind, e0_f=e0, e1_f=e1_v,
                            use_su2=use_su2, scale_bits=scale_bits, mult_bits=mult_bits,
                            threads=threads, neutral_cache=nc
                        )
                    else:
                        cert, b_est, gap = export_periodic_deg2_affine(
                            d, a, b, obj_kind=obj_kind, e0_f=e0, e1_f=e1_v,
                            use_su2=use_su2, scale_bits=scale_bits, mult_bits=mult_bits,
                            threads=threads, neutral_cache=nc
                        )
                    # Immediately verify & tighten b_claimed to exact integer ceil(ub)
                    ub_ex, l1_ex = vx.verify_single_cert(cert)
                    cert["b_claimed"] = str(Fraction((ub_ex.numerator * 1000000 + ub_ex.denominator - 1) // ub_ex.denominator, 1000000))
                    ub_f, l1 = float(ub_ex), float(l1_ex)
                fname = f"{fam}_{obj_kind}_{idx:02d}.json.gz"
                sha = _write_gz_deterministic(os.path.join(out_dir, fname), cert)
                sz = os.path.getsize(os.path.join(out_dir, fname))
                print(f"  [{fname}] [{float(a):.4f},{float(b):.4f}] deg={deg} exact_ub={ub_f:.6f} gap={gap:.1e} l1={l1:.1e} {sz/1024:.1f}KB ({time.time()-t0_wall:.1f}s)", flush=True)
                entries.append({"file": fname, "sha256": sha, "mu_interval": [str(a), str(b)], "objective": obj_kind, "b_claimed": cert["b_claimed"]})
        bundle["families"][fam] = entries

    bpath = os.path.join(out_dir, "bundle.json")
    with open(bpath, "w") as f:
        json.dump(bundle, f, indent=2, sort_keys=True)
    print(f"\nWrote {bpath} -> running full standalone zero-trust verification...", flush=True)
    va.verify_bundle(bpath)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 generate_h19_bundle.py <plan.json> <out_certs_dir> [threads]")
        sys.exit(1)
    th = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    generate_from_plan(sys.argv[1], sys.argv[2], th)
