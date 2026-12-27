"""Comprehensive adversarial tamper test suite for PC-4354 Block H19 exact verifiers.

Tests >= 25 independent adversarial attacks across:
  - Periodic certificates (degree 0, degree 2, degree 3 cross-term)
  - Pointwise certificates (Theta TI inequality, knot ordering, Chebyshev-Bernstein & J4 majorants)
  - Bundle-level covering & convexity checks (mu gap, breakpoint crossing, e_ub tampering, cos_th4, SHA-256)

Every single tampered input MUST be rejected by the standalone zero-trust verifiers!
Usage:
  python3 tamper_test.py <periodic_cert.json[.gz]> [pw_cert.json[.gz]] [bundle.json]
"""
import copy
import gzip
import json
import os
import sys
import tempfile
from fractions import Fraction

import verify_h19_exact as vx
import verify_all_h19 as va


def _load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def _expect_reject(name, fn, results):
    try:
        fn()
        print(f"  [FAIL - ACCEPTED!] {name}")
        results.append(False)
    except Exception as e:
        print(f"  [PASS - REJECTED ] {name} ({type(e).__name__})")
        results.append(True)


def run_periodic_tampers(cert_path, results):
    base = _load(cert_path)
    ub, l1 = vx.verify_single_cert(copy.deepcopy(base))
    print(f"BASE PERIODIC PASSED ({base['mode']}, deg={base['degree']}): ub={float(ub):.8f} <= {base['b_claimed']}")
    t0 = base["terms"][0]
    nz_stat_idx = next(i for i, s in enumerate(t0["stat"]) if s != "0")

    attacks = [
        ("wrong schema version", lambda c: c.__setitem__("schema", "fake-v1")),
        ("U = 7 instead of 8", lambda c: c.__setitem__("U", 7)),
        ("t_prime = -1/5 instead of 0", lambda c: c.__setitem__("t_prime", Fraction(-1, 5))),
        ("density = 3/4 instead of 7/8", lambda c: c.__setitem__("density", "3/4")),
        ("unknown mode", lambda c: c.__setitem__("mode", "bogus")),
        ("b_claimed lowered below exact ub", lambda c: c.__setitem__("b_claimed", str(ub - Fraction(1, 10000)))),
        ("float coefficient in operator spec", lambda c: c["ops"][0][0].__setitem__(0, 1.0)),
        ("float lattice coordinate in operator", lambda c: c["ops"][0][0][1][0].__setitem__(2, 0.5)),
        ("mixed charge in operator", lambda c: c["ops"][0].append([1, [[0, 0, 0, 0]]])),
        ("charge-changing stat_op", lambda c: c["stat_ops"][0].append([1, [[1, 0, 0, 0]]])),
        ("negative lam_e multiplier", lambda c: c["terms"][0].__setitem__("lam_e", "-1/100")),
        ("nonzero lam_e when e_ub is null", lambda c: (c.__setitem__("e_ub", None), c.__setitem__("e_ub_interval", None), c["terms"][0].__setitem__("lam_e", "1/100"))),
        ("zero Gram scale", lambda c: c["terms"][0]["blocks"][0].__setitem__("scale", 0)),
        ("float entry in integer Gram factor U", lambda c: c["terms"][0]["blocks"][0]["U"][0].__setitem__(0, 1.5)),
        ("drop Gram block", lambda c: c["terms"][0]["blocks"].pop(0)),
        ("tamper Gram factor U entry", lambda c: c["terms"][0]["blocks"][0]["U"][0].__setitem__(0, c["terms"][0]["blocks"][0]["U"][0][0] + 500000)),
        ("tamper nonzero stat multiplier", lambda c: c["terms"][0]["stat"].__setitem__(nz_stat_idx, "1/2")),
        ("tamper nu multiplier", lambda c: c["terms"][0].__setitem__("nu", "0")),
        ("tamper mu0 > mu1", lambda c: c.__setitem__("mu_interval", ["2", "1"])),
        ("unsupported degree=5", lambda c: c.__setitem__("degree", 5)),
    ]
    if base.get("degree") == 1:
        attacks.extend([
            ("mono deg=1: e_ub_interval forbidden", lambda c: c.__setitem__("e_ub_interval", ["-1", "-1/2"])),
            ("mono deg=1: extra second term", lambda c: c["terms"].append(copy.deepcopy(c["terms"][0]))),
        ])
    if t0.get("anti") and t0["anti"][0].get("entries"):
        attacks.extend([
            ("anti: wrong bid=0", lambda c: c["terms"][0]["anti"][0].__setitem__("bid", 0)),
            ("anti: diagonal a == b", lambda c: c["terms"][0]["anti"][0]["entries"][0].__setitem__(1, c["terms"][0]["anti"][0]["entries"][0][0])),
            ("anti: tamper nonzero Z entry", lambda c: c["terms"][0]["anti"][0]["entries"][0].__setitem__(2, "99/1")),
        ])
    for name, fn in attacks:
        mut = copy.deepcopy(base)
        _expect_reject(name, lambda m=mut, f=fn: (f(m), vx.verify_single_cert(m)), results)


def run_pw_tampers(pw_path, results):
    base = _load(pw_path)
    ub, l1, _ = vx.verify_pw_cert(copy.deepcopy(base))
    if base.get("pw_kind") == "f3_k2":
        print(f"BASE PW PASSED (f3_k2, deg={base['degree']}): ub={float(ub):.8f} <= {base['b_claimed']}")
        attacks = [
            ("pw f3_k2: wrong alphas=[0,2]", lambda c: c.__setitem__("alphas", ["0", "2"])),
            ("pw f3_k2: wrong alphas=[1/10,1]", lambda c: c.__setitem__("alphas", ["1/10", "1"])),
            ("pw f3_k2: b_claimed lowered below exact ub", lambda c: c.__setitem__("b_claimed", str(ub - Fraction(1, 10000)))),
            ("pw f3_k2: negative theta_lam_e", lambda c: c["terms"][0].__setitem__("theta_lam_e", "-1/100")),
            ("pw f3_k2: drop knot 1", lambda c: c["terms"][0]["knots"].pop(1)),
            ("pw f3_k2: tamper Gram U entry", lambda c: c["terms"][0]["knots"][1]["blocks"][0]["U"][0].__setitem__(0, c["terms"][0]["knots"][1]["blocks"][0]["U"][0][0] + 500000)),
            ("pw f3_k2: tamper theta_nu", lambda c: c["terms"][0].__setitem__("theta_nu", "0")),
        ]
        for name, fn in attacks:
            mut = copy.deepcopy(base)
            _expect_reject(name, lambda m=mut, f=fn: (f(m), vx.verify_pw_cert(m)), results)
        return
    print(f"BASE PW PASSED (deg={base['degree']}, K={len(base['knots_s'])}): ub={float(ub):.8f} <= {base['b_claimed']}")
    attacks = [
        ("pw: knots not starting at -1", lambda c: c["knots_s"].__setitem__(0, "-9/10")),
        ("pw: knots not strictly increasing", lambda c: c["knots_s"].__setitem__(2, c["knots_s"][1])),
        ("pw: majorant degree > 4", lambda c: c["majorants"]["all_ge_5"].append("0")),
        ("pw: tamper majorant c0 downward", lambda c: c["majorants"]["all_ge_5"].__setitem__(0, str(Fraction(c["majorants"]["all_ge_5"][0]) - Fraction(1, 50)))),
        ("pw: negative theta_lam_e", lambda c: c["terms"][0].__setitem__("theta_lam_e", "-1/100")),
        ("pw: drop a knot term", lambda c: c["terms"][0]["knots"].pop(0)),
    ]
    if "J4" in base["majorants"]:
        attacks.append(("pw: negative J4 c4 coefficient", lambda c: c["majorants"]["J4"]["coeffs"].__setitem__(4, "-1/100")))
    for name, fn in attacks:
        mut = copy.deepcopy(base)
        _expect_reject(name, lambda m=mut, f=fn: (f(m), vx.verify_pw_cert(m)), results)


def run_bundle_tampers(bundle_path, results):
    base = _load(bundle_path)
    base_dir = os.path.dirname(os.path.abspath(bundle_path))
    va.verify_bundle(bundle_path)
    print("BASE BUNDLE PASSED")

    def test_mut(name, fn):
        mut = copy.deepcopy(base)
        fn(mut)
        with tempfile.NamedTemporaryFile("w", suffix=".json", dir=base_dir, delete=False) as tf:
            json.dump(mut, tf)
            tp = tf.name
        try:
            _expect_reject(name, lambda: va.verify_bundle(tp), results)
        finally:
            os.unlink(tp)

    test_mut("bundle: wrong sha256 digest", lambda b: b["families"]["pipi"][0].__setitem__("sha256", "0" * 64))
    test_mut("bundle: missing family pw", lambda b: b["families"].pop("pw"))
    test_mut("bundle: drop pipi interval (coverage gap)", lambda b: b["families"]["pipi"].pop(0))
    if "order4_cos_theta" in base:
        test_mut("bundle: invalid order4_cos_theta <= 1/sqrt(2)", lambda b: b.__setitem__("order4_cos_theta", "7/10"))
    else:
        test_mut("bundle: drop 10_4 interval (coverage gap)", lambda b: b["families"]["10_4"].pop(0))
    test_mut("bundle: fake lower b_target", lambda b: b.__setitem__("b_target", "1/100"))
    test_mut("bundle: tamper e_up_78 downward", lambda b: b["energy_inputs"].__setitem__("e_up_78", "-9/10"))
    test_mut("bundle: tamper e_up_1 downward", lambda b: b["energy_inputs"].__setitem__("e_up_1", "-6/10"))
    test_mut("bundle: tamper e_up_34 downward", lambda b: b["energy_inputs"].__setitem__("e_up_34", "-1"))
    test_mut("bundle: tamper mu_window", lambda b: b["mu_window"].__setitem__(0, "1/2"))


if __name__ == "__main__":
    results = []
    if len(sys.argv) < 2:
        print("Usage: python3 tamper_test.py <periodic_cert> [pw_cert] [bundle.json]")
        sys.exit(1)
    run_periodic_tampers(sys.argv[1], results)
    if len(sys.argv) >= 3 and sys.argv[2] != "-":
        run_pw_tampers(sys.argv[2], results)
    if len(sys.argv) >= 4:
        run_bundle_tampers(sys.argv[3], results)
    passed = sum(results)
    total = len(results)
    print(f"\nTAMPER_TESTS_REJECTED={passed}/{total}")
    sys.exit(0 if passed == total else 1)
