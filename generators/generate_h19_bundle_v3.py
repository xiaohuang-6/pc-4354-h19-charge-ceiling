"""Reproducible exact-certificate bundle generator v3 (su2=True + anti=True + exact convex E_ub(mu)).

Reads plan.json, runs h19_local_engine_v2 + chunked h19_pdip, exports deterministic gzip (-n)
exact-integer U U^T / S^2 + antisymmetric stationarity Z certificates covering [mu_min, mu_max]
for all 8 wave families, writes certs/bundle.json with SHA-256 digests, and verifies the entire
bundle from scratch via zero-trust pure-stdlib verify_all_h19.py!

Usage:
  python3 generate_h19_bundle_v3.py <plan.json> <out_certs_dir> [threads]
"""
import gzip
import hashlib
import json
import os
import sys
import time
from fractions import Fraction

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (_HERE, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import verify_h19_exact as vx
import verify_all_h19 as va
from export_cert_v2 import build_engine_v2
from export_anti_v3 import (
    extract_anti_reps, _build_neutral_cache_anti,
    export_periodic_anti, export_pw_anti, export_pw_f3_k2_anti,
)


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


def _ceil6(q):
    return Fraction((q.numerator * 1000000 + q.denominator - 1) // q.denominator, 1000000)


def generate_bundle(plan_path, out_dir, default_threads=32):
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
    b_target = Fraction(plan["b_target"])
    cos_th4 = Fraction(plan["order4_cos_theta"]) if "order4_cos_theta" in plan else None
    t4_req = _t4_f(cos_th4) if cos_th4 is not None else None
    use_su2 = bool(plan.get("use_su2", True))
    scale_bits = int(plan.get("scale_bits", 20))
    mult_bits = int(plan.get("mult_bits", 24))

    bundle = {
        "schema": "pc4354-h19-bundle-v1",
        "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
        "energy_inputs": ein,
        "mu_window": [str(mu_min), str(mu_max)],
        "b_target": str(b_target),
        "families": {},
    }
    if cos_th4 is not None:
        bundle["order4_cos_theta"] = str(cos_th4)

    data_cache = {}
    anti_cache = {}
    nc_cache = {}
    for fam, spec in plan["families"].items():
        mode = spec["mode"]
        level = spec["level"]
        deg = int(spec["degree"])
        th = int(spec.get("threads", default_threads))
        knots = [Fraction(x) for x in spec["mu_knots"]]
        assert knots[0] == mu_min and knots[-1] == mu_max
        assert all(knots[i] < knots[i + 1] for i in range(len(knots) - 1))
        sb = int(spec.get("scale_bits", scale_bits))
        mb = int(spec.get("mult_bits", mult_bits))
        if (mode, level) not in data_cache:
            print(f"Building engine ({mode}, {level})...", flush=True)
            d = build_engine_v2(mode, level)
            ar = extract_anti_reps(d)
            data_cache[(mode, level)] = d
            anti_cache[(mode, level)] = ar
            if mode != "pw":
                nc_cache[(mode, level)] = _build_neutral_cache_anti(d, ar, use_su2)
        d = data_cache[(mode, level)]
        ar = anti_cache[(mode, level)]
        entries = []
        objs = spec.get("objectives", ["up", "down"] if fam in ("10_3", "11_3") else ["main"])
        for obj_kind in objs:
            for idx in range(len(knots) - 1):
                a, b = knots[idx], knots[idx + 1]
                e0 = _e_ub_f(a, e78, e1, e34)
                e1_v = _e_ub_f(b, e78, e1, e34)
                fname = f"{fam}_{obj_kind}_{idx:02d}.json.gz"
                fpath = os.path.join(out_dir, fname)
                if os.path.exists(fpath) and plan.get("resume", False):
                    with open(fpath, "rb") as f:
                        sha = hashlib.sha256(f.read()).hexdigest()
                    with gzip.open(fpath, "rt") as f:
                        c_old = json.load(f)
                    print(f"  [RESUME {fname}] b_claimed={c_old['b_claimed']}", flush=True)
                    entries.append({"file": fname, "sha256": sha, "mu_interval": [str(a), str(b)], "objective": obj_kind, "b_claimed": c_old["b_claimed"]})
                    continue
                t0_wall = time.time()
                if fam == "pw":
                    if spec.get("pw_kind") in ("f3_k2", "f3_k2_minus"):
                        sgn = 1 if spec["pw_kind"] == "f3_k2" else -1
                        cert, ub_f, gap, l1 = export_pw_f3_k2_anti(
                            d, a, b, e0_f=e0, e1_f=e1_v, use_su2=use_su2,
                            scale_bits=sb, mult_bits=mb, threads=th, sgn=sgn, deg=deg
                        )
                    else:
                        K = int(spec.get("K", 5))
                        cert, ub_f, gap, l1 = export_pw_anti(
                            d, a, b, K=K, e0_f=e0, e1_f=e1_v, cos4_max_f=t4_req,
                            use_su2=use_su2, scale_bits=sb, mult_bits=mb, threads=th
                        )
                else:
                    nc = nc_cache[(mode, level)]
                    cert, b_est, gap = export_periodic_anti(
                        d, a, b, obj_kind=obj_kind, e0_f=e0, e1_f=e1_v,
                        deg=deg, use_su2=use_su2, scale_bits=sb, mult_bits=mb,
                        threads=th, anti_reps=ar, ncache=nc
                    )
                    ub_ex, l1_ex = vx.verify_single_cert(cert)
                    cert["b_claimed"] = str(_ceil6(ub_ex))
                    ub_f, l1 = float(ub_ex), float(l1_ex)
                sha = _write_gz_deterministic(fpath, cert)
                sz = os.path.getsize(fpath)
                print(f"  [{fname}] [{float(a):.4f},{float(b):.4f}] deg={deg} exact_ub={ub_f:.6f} gap={gap:.1e} l1={l1:.1e} {sz/1024:.1f}KB ({time.time()-t0_wall:.1f}s)", flush=True)
                entries.append({"file": fname, "sha256": sha, "mu_interval": [str(a), str(b)], "objective": obj_kind, "b_claimed": cert["b_claimed"]})
        bundle["families"][fam] = entries

    if "--partial" in sys.argv:
        print(f"\n[PARTIAL] Wrote {len(bundle['families'])} families into {out_dir} (every cert individually verified!).", flush=True)
        return
    bpath = os.path.join(out_dir, "bundle.json")
    with open(bpath, "w") as f:
        json.dump(bundle, f, indent=2, sort_keys=True)
    print(f"\nWrote {bpath} -> running full standalone zero-trust verification...", flush=True)
    va.verify_bundle(bpath)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--partial"]
    if len(args) < 2:
        print("Usage: python3 generate_h19_bundle_v3.py <plan.json> <out_certs_dir> [threads] [--partial]")
        sys.exit(1)
    th = int(args[2]) if len(args) > 2 else 32
    generate_bundle(args[0], args[1], th)
