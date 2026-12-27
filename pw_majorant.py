"""Exact rational Chebyshev-Bernstein majorant verifier for H19 pointwise family (J >= 5, irrational q, q -> 0!).

Proves with ZERO floating point:
  Given piecewise-linear C(s) defined by knots -1 = s_0 < s_1 < ... < s_{K-1} = +1 and exact Fractions C_k,
  and given exact rational Chebyshev polynomial P_J(s) = c_0 + sum_{m=1}^{d} c_m T_m(s) with d <= J - 1:
    1. Certifies P_J(s) >= C(s) for ALL s in [-1, 1] by converting (P_J(s) - C_k(s)) on EVERY segment [s_k, s_{k+1}]
       into the exact rational Bernstein basis on [0, 1] (and recursively subdividing at 1/2 up to max_depth=8
       if any Bernstein coefficient is slightly negative, strictly proving positivity on the entire segment!).
    2. Since (1/J) sum_{j=0}^{J-1} T_m(cos(2*pi*j/J - alpha)) = 0 EXACTLY for all 1 <= m <= J - 1 and ALL alpha in R
       (and (1/2pi) int_0^{2pi} T_m(cos theta) dtheta = 0 for all m >= 1!),
       we conclude:
         avg_x C(cos(q.x - alpha)) <= c_0   EXACTLY for every wave of order J (and J = inf if d applies to all J >= J_min)!
"""
from fractions import Fraction


def cheb_to_power(cheb_coeffs):
    """Convert sum_{m=0}^d c_m T_m(s) -> power-basis list [a_0, a_1, ..., a_d] (exact Fraction)."""
    d = len(cheb_coeffs) - 1
    out = [Fraction(0)] * (d + 1)
    T_prev = [Fraction(1)]
    T_cur = [Fraction(0), Fraction(1)]
    for m, cm in enumerate(cheb_coeffs):
        if m == 0:
            Tm = T_prev
        elif m == 1:
            Tm = T_cur
        else:
            Tm = [Fraction(0)] * (len(T_cur) + 1)
            for i, v in enumerate(T_cur):
                Tm[i + 1] += 2 * v
            for i, v in enumerate(T_prev):
                Tm[i] -= v
            T_prev, T_cur = T_cur, Tm
        if cm != 0:
            for i, v in enumerate(Tm):
                out[i] += cm * v
    return out


def poly_shift_scale(coeffs, a, b):
    """Given P(s) = sum a_i s^i, return power-basis Q(t) = P(a + (b-a)t) on t in [0, 1] (exact Fraction)."""
    # Horner's method!
    d = len(coeffs) - 1
    ba = b - a
    res = [Fraction(0)]
    for i in range(d, -1, -1):
        # res = res * (a + ba * t) + coeffs[i]
        nxt = [Fraction(0)] * (len(res) + 1)
        for j, v in enumerate(res):
            nxt[j] += v * a
            nxt[j + 1] += v * ba
        nxt[0] += coeffs[i]
        res = nxt
    return res


def power_to_bernstein(q_coeffs):
    """Convert Q(t) = sum_{i=0}^d q_i t^i on [0, 1] to Bernstein basis [b_0, ..., b_d] (exact Fraction).
    Formula: b_k = sum_{i=0}^k q_i * C(k, i) / C(d, i).
    """
    import math
    d = len(q_coeffs) - 1
    bern = []
    for k in range(d + 1):
        s = Fraction(0)
        for i in range(min(k, d) + 1):
            s += q_coeffs[i] * Fraction(math.comb(k, i), math.comb(d, i))
        bern.append(s)
    return bern


def bernstein_nonneg(bern, depth=0, max_depth=8):
    """Certify sum b_k B_{k,d}(t) >= 0 for ALL t in [0, 1] via exact de Casteljau subdivision!"""
    if all(b >= 0 for b in bern):
        return True
    # Necessary check: endpoints must be >= 0!
    if bern[0] < 0 or bern[-1] < 0:
        return False
    if depth >= max_depth:
        return False
    # de Casteljau split at t = 1/2
    d = len(bern) - 1
    left = [bern[0]]
    right = [bern[d]]
    cur = list(bern)
    for r in range(1, d + 1):
        nxt = [(cur[i] + cur[i + 1]) / 2 for i in range(len(cur) - 1)]
        left.append(nxt[0])
        right.append(nxt[-1])
        cur = nxt
    right.reverse()
    return bernstein_nonneg(left, depth + 1, max_depth) and bernstein_nonneg(right, depth + 1, max_depth)


def verify_cheb_majorant_pwl(knots_s, knots_C, cheb_coeffs, b_target, max_depth=8):
    """Verify exact inequality P(s) >= C_pwl(s) for ALL s in [-1, 1] and cheb_coeffs[0] <= b_target!"""
    K = len(knots_s)
    assert K >= 2 and len(knots_C) == K
    assert knots_s[0] == Fraction(-1) and knots_s[-1] == Fraction(1)
    assert all(knots_s[i] < knots_s[i + 1] for i in range(K - 1))
    assert cheb_coeffs[0] <= b_target, f"c_0 = {float(cheb_coeffs[0])} > {float(b_target)}"
    p_pow = cheb_to_power(cheb_coeffs)
    for k in range(K - 1):
        a, b = knots_s[k], knots_s[k + 1]
        ca, cb = knots_C[k], knots_C[k + 1]
        # Subtract linear segment ca + (cb - ca) * t on t in [0, 1]
        q = poly_shift_scale(p_pow, a, b)
        while len(q) < 2:
            q.append(Fraction(0))
        q[0] -= ca
        q[1] -= (cb - ca)
        bern = power_to_bernstein(q)
        if not bernstein_nonneg(bern, 0, max_depth):
            return False, k
    return True, -1


if __name__ == "__main__":
    # Exact unit test: majorize C(s) = |s| on [-1, 1] with degree-4 Chebyshev polynomial!
    # True integral = (1/pi) int_0^pi |cos theta| dtheta = 2/pi = 0.63661977...
    # Chebyshev expansion of |s| = 2/pi + 4/(3pi) T_2(s) - 4/(15pi) T_4(s) + ...
    import math
    knots_s = [Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(1)]
    knots_C = [abs(s) for s in knots_s]
    # Note: PWL upper bound connects (-1,1) to (0,0) to (1,1) -> exactly |s|!
    c0 = Fraction(72, 100)
    c2 = Fraction(40, 100)
    c4 = Fraction(-12, 100)
    ok, bad = verify_cheb_majorant_pwl(knots_s, knots_C, [c0, Fraction(0), c2, Fraction(0), c4], Fraction(3, 4))
    assert ok, f"Failed at segment {bad}"
    # Tamper c0 downward slightly -> must reject!
    ok_bad, _ = verify_cheb_majorant_pwl(knots_s, knots_C, [Fraction(60, 100), Fraction(0), c2, Fraction(0), c4], Fraction(3, 4))
    assert not ok_bad, "Should have rejected invalid majorant!"
    print("pw_majorant unit tests PASSED!")
