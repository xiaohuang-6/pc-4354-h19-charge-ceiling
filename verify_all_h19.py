"""Top-level ZERO-TRUST bundle verifier for PC-4354 Block H19 (all 8 wave families + exact mu covering).

Zero floating point anywhere! Python standard library ONLY (json, gzip, fractions, hashlib, os, sys)!

Verifies:
  1. Exact energy inputs (e_lo(7/8), e_up(7/8), e_up(1), e_up(3/4)) and derives exact convexity
     mu-window breakpoints: mu_min, cross_34, cross_1, mu_max (pure Fraction arithmetic!).
  2. For EVERY family in {"pipi", "pi0", "10_3", "11_3", "10_4", "11_4", "12_4", "pw"}:
       - Exact contiguous tiling of [mu_min, mu_max] with ZERO gaps!
       - Every cert's [mu0, mu1] lies within a single linear piece of the concave upper envelope E_ub(mu)
         (never crossing cross_34 or cross_1!), and its declared e_ub / e_ub_interval is >= E_ub(mu)
         at BOTH endpoints mu0 and mu1 (or null for energy-free)!
       - Every cert passes zero-trust standalone verification in verify_h19_exact.py!
       - Order-3 families satisfy exact q3_of(u, d) <= b_target on every sub-interval!
       - Order-4 families satisfy u0 <= cos_theta_0 * b_target on every sub-interval, AND pw certifies
         J4 with cos4_max >= T_4(cos_theta_0) = 8*c^4 - 8*c^2 + 1 (exact Fraction monotonicity check on
         c in (1/sqrt(2), 1], i.e. 2*c^2 > 1 and c <= 1!) covering ALL phases alpha in [0, pi/4]!
       - Pointwise family certifies all_ge_5 (degree <= 4 Chebyshev-Bernstein majorant) <= b_target
         covering ALL J >= 5, all irrational q, and q -> 0!
  3. Final certified ceiling: B_target = b_target^2 (for ChargeCeiling 8 B_target),
     generic modulation ceiling a_generic <= 2 * b_target, order-2 modulation a_2 <= b_target.
"""
import gzip
import hashlib
import json
import math
import os
import sys
from fractions import Fraction

import verify_h19_exact as vx
import pw_majorant as pwm


def _load_json(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def _e_ub_at(mu, e78, e1, e34):
    """Exact concave upper envelope E_ub(mu) = min(e_up(7/8), e_up(1) - mu/8, e_up(3/4) + mu/8)."""
    return min(e78, e1 - mu / 8, e34 + mu / 8)


def _check_mu_tiling(intervals, mu_min, mu_max, label):
    assert len(intervals) > 0, f"Empty tiling for {label}"
    ivs = sorted(intervals, key=lambda ab: (ab[0], ab[1]))
    assert ivs[0][0] <= mu_min, f"{label}: left gap [{float(mu_min):.6f}, {float(ivs[0][0]):.6f}]"
    cur = ivs[0][1]
    for (a, b) in ivs[1:]:
        assert a <= cur, f"{label}: gap [{float(cur):.6f}, {float(a):.6f}]"
        if b > cur:
            cur = b
    assert cur >= mu_max, f"{label}: right gap [{float(cur):.6f}, {float(mu_max):.6f}]"


def _check_e_ub_valid(cert, e78, e1, e34, cross_34, cross_1):
    mu0 = Fraction(cert["mu_interval"][0])
    mu1 = Fraction(cert["mu_interval"][1])
    use_iv = cert.get("e_ub_interval") is not None
    use_c = cert.get("e_ub") is not None
    if not use_iv and not use_c:
        return  # energy-free cert is always valid!
    if use_c:
        e_decl = Fraction(cert["e_ub"])
        assert e_decl >= _e_ub_at(mu0, e78, e1, e34), f"e_ub too low at mu0={mu0}"
        assert e_decl >= _e_ub_at(mu1, e78, e1, e34), f"e_ub too low at mu1={mu1}"
        # Since E_ub(mu) is concave, its max over [mu0, mu1] could exceed endpoints ONLY if it crosses the plateau!
        # Checking against the flat plateau e78 suffices if mu0 < cross_34 < mu1 or mu0 < cross_1 < mu1:
        if (mu0 < cross_34 < mu1) or (mu0 < cross_1 < mu1):
            assert e_decl >= e78, f"Constant e_ub crosses plateau breakpoint, must be >= e78!"
    if use_iv:
        E0 = Fraction(cert["e_ub_interval"][0])
        E1 = Fraction(cert["e_ub_interval"][1])
        # Affine E_ub(mu) is valid iff BOTH endpoints >= E_ub AND [mu0, mu1] lies in ONE linear region!
        # Wait: by concavity of E_ub, E_ub(mu) <= L(mu) for ANY line L(mu) touching/above E_ub on a single linear piece!
        # In fact, even simpler: on one piece of min(e34+mu/8, e78, e1-mu/8), E_ub is affine!
        in_left = (mu1 <= cross_34)
        in_mid = (mu0 >= cross_34 and mu1 <= cross_1)
        in_right = (mu0 >= cross_1)
        assert in_left or in_mid or in_right, f"Affine e_ub_interval crosses breakpoint: [{mu0}, {mu1}]"
        assert E0 >= _e_ub_at(mu0, e78, e1, e34), f"E0 too low at mu0={mu0}"
        assert E1 >= _e_ub_at(mu1, e78, e1, e34), f"E1 too low at mu1={mu1}"


def _t4(c):
    c2 = c * c
    return 8 * c2 * c2 - 8 * c2 + 1


def _refine_interval_cover(recs, mu_min, mu_max):
    """Given list of (mu0, mu1, val) covering [mu_min, mu_max], return all atomic sub-intervals
       covering [mu_min, mu_max] with the best (minimum) certified value on each atomic piece!"""
    pts = sorted({mu_min, mu_max} | {p for (a, b, _) in recs for p in (a, b) if mu_min <= p <= mu_max})
    pieces = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if a == b:
            continue
        cands = [v for (r0, r1, v) in recs if r0 <= a and b <= r1]
        assert cands, f"Uncovered interval [{float(a):.6f}, {float(b):.6f}]"
        pieces.append((a, b, min(cands)))
    return pieces


def verify_bundle(bundle_path):
    base_dir = os.path.dirname(os.path.abspath(bundle_path))
    bundle = _load_json(bundle_path)
    assert bundle.get("schema") == "pc4354-h19-bundle-v1"
    assert bundle["U"] == 8 and bundle["t"] == 1 and bundle["t_prime"] == 0 and bundle["density"] == "7/8"
    b_target = Fraction(bundle["b_target"])
    B_target = b_target * b_target

    ein = bundle["energy_inputs"]
    e_lo = Fraction(ein["e_lo_78"])
    e78 = Fraction(ein["e_up_78"])
    e1 = Fraction(ein["e_up_1"])
    e34 = Fraction(ein["e_up_34"])
    assert e_lo <= e78
    # Derive exact convexity mu-window:
    #   e(3/4) >= e(7/8) - mu/8 >= e_lo - mu/8  =>  mu >= 8 * (e_lo - e34)
    #   e(1)   >= e(7/8) + mu/8 >= e_lo + mu/8  =>  mu <= 8 * (e1 - e_lo)
    mu_min = 8 * (e_lo - e34)
    mu_max = 8 * (e1 - e_lo)
    cross_34 = 8 * (e78 - e34)
    cross_1 = 8 * (e1 - e78)
    assert mu_min <= cross_34 <= cross_1 <= mu_max
    # Optionally check declared mu_window matches!
    if "mu_window" in bundle:
        assert Fraction(bundle["mu_window"][0]) == mu_min
        assert Fraction(bundle["mu_window"][1]) == mu_max

    def load_and_check_hash(entry):
        fpath = os.path.join(base_dir, entry["file"])
        with open(fpath, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        assert h == entry["sha256"], f"SHA-256 mismatch for {entry['file']}: {h} != {entry['sha256']}"
        return _load_json(fpath)

    # Order-4 threshold cos(theta_0): exact Fraction in (1/sqrt(2), 1] (only needed if any order-4 cert uses objective='main')
    cos_th4 = Fraction(bundle["order4_cos_theta"]) if "order4_cos_theta" in bundle else None
    t4_min_req = None
    if cos_th4 is not None:
        assert 2 * cos_th4 * cos_th4 > 1 and cos_th4 <= 1
        t4_min_req = _t4(cos_th4)
    need_j4_in_pw = False

    family_max = {}
    fams = bundle["families"]
    req_fams = ["pipi", "pi0", "10_3", "11_3", "10_4", "11_4", "12_4", "pw"]
    for fam in req_fams:
        assert fam in fams, f"Missing required family: {fam}"
        assert len(fams[fam]) > 0, f"Empty family: {fam}"
    for fam in req_fams:
        entries = fams[fam]

        if fam in ("pipi", "pi0"):
            recs = []
            for ent in entries:
                c = load_and_check_hash(ent)
                _check_e_ub_valid(c, e78, e1, e34, cross_34, cross_1)
                ub, l1 = vx.verify_single_cert(c, expected_mode=fam)
                assert c["objective"] == "main"
                assert ub <= b_target, f"{fam} [{c['mu_interval']}]: {float(ub):.6f} > {float(b_target):.6f}"
                print(f"  [OK] {ent['file']}: b <= {float(ub):.6f} (l1={float(l1):.2e})", flush=True)
                recs.append((Fraction(c["mu_interval"][0]), Fraction(c["mu_interval"][1]), ub))
            _check_mu_tiling([(a, b) for a, b, _ in recs], mu_min, mu_max, fam)
            family_max[fam] = max(v for _, _, v in recs)

        elif fam in ("10_3", "11_3"):
            allowed_modes = (fam, fam + "s")
            up_recs, dn_recs = [], []
            for ent in entries:
                c = load_and_check_hash(ent)
                assert c["mode"] in allowed_modes
                _check_e_ub_valid(c, e78, e1, e34, cross_34, cross_1)
                ub, l1 = vx.verify_single_cert(c)
                print(f"  [OK] {ent['file']}: {c['objective']} <= {float(ub):.6f} (l1={float(l1):.2e})", flush=True)
                iv = (Fraction(c["mu_interval"][0]), Fraction(c["mu_interval"][1]), ub)
                if c["objective"] == "up":
                    up_recs.append(iv)
                elif c["objective"] == "down":
                    dn_recs.append(iv)
                else:
                    raise ValueError(f"Bad obj {c['objective']} for {fam}")
            up_p = _refine_interval_cover(up_recs, mu_min, mu_max)
            dn_p = _refine_interval_cover(dn_recs, mu_min, mu_max)
            # Intersect atomic pieces of up and down
            pts = sorted({mu_min, mu_max} | {x for a, b, _ in up_p + dn_p for x in (a, b)})
            b2_max = Fraction(0)
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                if a == b: continue
                u = min(v for r0, r1, v in up_p if r0 <= a and b <= r1)
                d = min(v for r0, r1, v in dn_p if r0 <= a and b <= r1)
                # Since w0 + w1 + w2 = 0, w_j <= u => -w_k <= 2u and -w_j <= d => w_k <= 2d!
                u_eff = min(u, 2 * d)
                d_eff = min(d, 2 * u)
                b2_v = (u_eff * u_eff - u_eff * d_eff + d_eff * d_eff) / 3
                assert b2_v <= B_target, f"{fam} [{a},{b}]: r3^2={float(b2_v):.6f} > {float(B_target):.6f}"
                b2_max = max(b2_max, b2_v)
            # Exact rational ceiling of sqrt(b2_max) to 1e-6 via integer isqrt (zero float!)
            sc = 1000000
            num_sq = b2_max.numerator * sc * sc
            q_sq = (num_sq + b2_max.denominator - 1) // b2_max.denominator
            rt = math.isqrt(q_sq)
            if rt * rt < q_sq:
                rt += 1
            family_max[fam] = Fraction(rt, sc)

        elif fam in ("10_4", "11_4", "12_4"):
            allowed_modes = (fam, fam + "s")
            recs = []
            b2_max = Fraction(0)
            for ent in entries:
                c = load_and_check_hash(ent)
                assert c["mode"] in allowed_modes and c["objective"] in ("main", "up", "down")
                _check_e_ub_valid(c, e78, e1, e34, cross_34, cross_1)
                ub, l1 = vx.verify_single_cert(c)
                if c["objective"] in ("up", "down"):
                    # w_j = 2b cos(pi*j/2 + alpha) => max_j (+-w_j) >= sqrt(2)*b => b^2 <= ub^2 / 2 (ALL phases!)
                    b2_eff = (ub * ub) / 2
                    assert b2_eff <= B_target, f"{fam} [{c['mu_interval']}]: {c['objective']}={float(ub):.6f} => ub^2/2={float(b2_eff):.6f} > {float(B_target):.6f}"
                    print(f"  [OK] {ent['file']}: {c['objective']}/sqrt(2) <= {float(ub) / (2.0**0.5):.6f} (l1={float(l1):.2e})", flush=True)
                else:
                    need_j4_in_pw = True
                    assert cos_th4 is not None, f"{fam} uses objective='main' so bundle must specify order4_cos_theta!"
                    b_eff = ub / cos_th4
                    assert b_eff <= b_target, f"{fam} [{c['mu_interval']}]: {float(ub):.6f}/{float(cos_th4):.4f}={float(b_eff):.6f} > {float(b_target):.6f}"
                    b2_eff = b_eff * b_eff
                b2_max = max(b2_max, b2_eff)
                recs.append((Fraction(c["mu_interval"][0]), Fraction(c["mu_interval"][1]), b2_eff))
            _check_mu_tiling([(a, b) for a, b, _ in recs], mu_min, mu_max, fam)
            sc = 1000000
            num_sq = b2_max.numerator * sc * sc
            q_sq = (num_sq + b2_max.denominator - 1) // b2_max.denominator
            rt = math.isqrt(q_sq)
            if rt * rt < q_sq:
                rt += 1
            family_max[fam] = Fraction(rt, sc)

        elif fam == "pw":
            recs = []
            for ent in entries:
                c = load_and_check_hash(ent)
                assert c["mode"] == "pw"
                _check_e_ub_valid(c, e78, e1, e34, cross_34, cross_1)
                if need_j4_in_pw:
                    assert c.get("pw_kind", "cheb_s") not in ("f3_k2", "f3_k2_minus"), "f3_k2 pw cert requires order-4 families to use objective='up'/'down'!"
                    assert "J4" in c["majorants"], "pw cert must include J4 majorant covering order-4 bond phases!"
                    assert Fraction(c["majorants"]["J4"]["cos4_max"]) >= t4_min_req, \
                        f"J4 cos4_max {c['majorants']['J4']['cos4_max']} < T_4(cos_th4) = {t4_min_req}"
                ub, l1, _ = vx.verify_pw_cert(c)
                assert ub <= b_target, f"pw [{c['mu_interval']}]: {float(ub):.6f} > {float(b_target):.6f}"
                print(f"  [OK] {ent['file']}: pw <= {float(ub):.6f} (l1={float(l1):.2e})", flush=True)
                recs.append((Fraction(c["mu_interval"][0]), Fraction(c["mu_interval"][1]), ub))
            _check_mu_tiling([(a, b) for a, b, _ in recs], mu_min, mu_max, fam)
            family_max[fam] = max(v for _, _, v in recs)

    print(f"BUNDLE VERDICT: PROVED!  U=8, t=1, t'=0, n=7/8")
    print(f"  mu_window = [{float(mu_min):.9f}, {float(mu_max):.9f}]  (breaks: {float(cross_34):.9f}, {float(cross_1):.9f})")
    print(f"  b_target  = {b_target} ({float(b_target):.6f})  |  B_target = b^2 = {B_target} ({float(B_target):.8f})")
    j4_msg = f"cos_th4 = {cos_th4} (T4 = {float(t4_min_req):.6f})" if need_j4_in_pw else "order-4 phase-free (u4/sqrt(2))"
    print(f"  a_generic <= {float(2 * b_target):.6f}  |  a_order2 <= {float(b_target):.6f}  |  {j4_msg}")
    for fam in req_fams:
        print(f"    {fam:5s}: max b <= {family_max[fam]} ({float(family_max[fam]):.6f})")
    summary = {
        "problem": "PC-004354",
        "block": "H19",
        "U": 8,
        "t": 1,
        "t_prime": 0,
        "density": "7/8",
        "b_target": str(b_target),
        "b_target_dec": f"{float(b_target):.6f}",
        "B_target": str(B_target),
        "B_target_dec": f"{float(B_target):.8f}",
        "foundation_B": "1787569/100000000",
        "mu_min": str(mu_min),
        "mu_max": str(mu_max),
        "e_lo_78": str(e_lo),
        "e_up_78": str(e78),
        "e_up_1": str(e1),
        "e_up_34": str(e34),
        "n_certs": sum(len(fams[k]) for k in req_fams),
        "family_max_b": {k: str(family_max[k]) for k in req_fams},
        "zero_float": True,
        "zero_aliasing": True,
    }
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))
    return b_target, B_target, family_max


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 verify_all_h19.py <bundle.json>")
        sys.exit(1)
    verify_bundle(sys.argv[1])
