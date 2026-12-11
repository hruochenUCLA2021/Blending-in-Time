"""Certification of the universal constants of the paper with interval arithmetic (mpmath.iv).

The constants are maxima of explicit functions of one variable on [0, 1].  A grid evaluation gives their
values but does not prove where a maximum is attained, nor that a rounded value is an upper bound.  This
script proves, with outward-rounded interval arithmetic and adaptive bisection, that

  kappa_1 = 3 pi/8 - 1/4        is the maximum of  -A'(x) - A'(1-x)  (attained only at x = 1/2), and max(-A') is smaller;
  kappa_3 = 6 + 9 pi^2/2        is the maximum of  |A'''(x) + A'''(1-x)|  (attained at x = 0 and 1), and max|A'''| is smaller;
  gamma_3 = 3 pi^2/2            is the maximum of  |g'''|  (attained at 0 and 1);
  eps_2   = 1 + pi/2            is the maximum of  |E''(x)| + |E''(1-x)|  (attained at x = 1/2);
  eps_3   = 6 + 3 pi^2/2        is the maximum of  |E'''(x)| + |E'''(1-x)|  (attained at 0 and 1);
  kappa_2 < 5.9628,  gamma_2 < 1.7775,  eps_1 < 0.3987,  kappa_2_hat < 6.5272     (upper roundings);
  over the 16 vertices of the admissible coefficient set of the generalized law:
      xi' <= 1 + kappa_1  (only the vertex l = r = 1, a = abar = 0 reaches it; all others stay below 1.90),
      |xi'''| <= kappa_3.

A(x) = cos^2(pi x/2)(x - x^3),  E(x) = cos^2(pi x/2) x^2 (1 - x),  g(x) = sin^2(pi x/2) x (1 - x).
Run:  python3 certify_constants.py     (writes results/certify_constants.json and results/certify_constants_log.txt)
"""
import json
import os
from math import comb

from mpmath import iv

iv.dps = 30
HERE = os.path.dirname(os.path.abspath(__file__))
PI = iv.pi


# ------------------------------------------------------------------ kernels in interval arithmetic
def c2(j, x):
    """Derivatives of cos^2(pi x/2) = (1 + cos(pi x))/2."""
    if j == 0:
        return (1 + iv.cos(PI * x)) / 2
    amp = PI**j / 2
    return [amp * iv.cos(PI * x), -amp * iv.sin(PI * x), -amp * iv.cos(PI * x), amp * iv.sin(PI * x)][j % 4]


def s2(j, x):
    return (1 if j == 0 else 0) - c2(j, x)


def psi(j, x):
    return [x - x**3, 1 - 3 * x**2, -6 * x, iv.mpf(-6)][j] if j < 4 else iv.mpf(0)


def chi(j, x):
    return [x**2 - x**3, 2 * x - 3 * x**2, 2 - 6 * x, iv.mpf(-6)][j] if j < 4 else iv.mpf(0)


def qq(j, x):
    return [x - x**2, 1 - 2 * x, iv.mpf(-2)][j] if j < 3 else iv.mpf(0)


def A(n, x):
    return sum(comb(n, j) * c2(j, x) * psi(n - j, x) for j in range(n + 1))


def E(n, x):
    return sum(comb(n, j) * c2(j, x) * chi(n - j, x) for j in range(n + 1))


def g(n, x):
    return sum(comb(n, j) * s2(j, x) * qq(n - j, x) for j in range(n + 1))


# ------------------------------------------------------------------ tools
def mean_value(f, df):
    """Mean-value enclosure f(X) in f(mid) + f'(X) (X - mid); much tighter than f(X) near an extremum."""
    def enc(X):
        m = iv.mpf(X.mid)
        return f(m) + df(X) * (X - m)
    return enc


def absup(I):
    return max(abs(I.a), abs(I.b))


def certify_below(upper, a, b, target, count=None):
    """Prove upper(X) < target on [a, b] by adaptive bisection.  Returns the largest bound that was used."""
    count = [0] if count is None else count
    stack, worst = [(a, b)], -float("inf")
    while stack:
        lo, hi = stack.pop()
        count[0] += 1
        u = iv.mpf(upper(iv.mpf([lo, hi]))).b                              # upper end point of the enclosure
        if u < target:
            worst = max(worst, float(u))
        elif hi - lo < 1e-10:
            raise AssertionError(f"cannot certify the bound {target} near x = {lo}")
        else:
            mid = (lo + hi) / 2
            stack += [(lo, mid), (mid, hi)]
    return worst


LOG = []


def log(msg):
    print(msg)
    LOG.append(msg)


def main():
    R = {}
    k1 = 3 * PI / 8 - iv.mpf(1) / 4
    k3 = 6 + 9 * PI**2 / 2
    g3 = 3 * PI**2 / 2
    e2 = 1 + PI / 2
    e3 = 6 + 3 * PI**2 / 2

    # ---- kappa_1
    f = lambda x: -A(1, x) - A(1, 1 - x)
    df = lambda x: -A(2, x) + A(2, 1 - x)
    d2f = lambda x: -A(3, x) - A(3, 1 - x)
    half = iv.mpf(1) / 2
    assert absup(f(half) - k1) < 1e-25                                   # value at x = 1/2
    w = certify_below(lambda X: mean_value(f, df)(X).b, 0.0, 0.45, k1.a)   # below kappa_1 away from 1/2 (and on [0.55, 1] by symmetry)
    certify_below(lambda X: d2f(X).b, 0.45, 0.55, 0.0)                     # concave near 1/2, symmetric  =>  unique maximum at 1/2
    w2 = certify_below(lambda X: mean_value(lambda x: -A(1, x), lambda x: -A(2, x))(X).b, 0.0, 1.0, k1.a)
    R["kappa1"] = dict(value=float(k1.mid), bound_outside_neighbourhood=w, max_minus_A1_below=w2)
    log(f"kappa_1 = {float(k1.mid):.10f}: -A'(x)-A'(1-x) <= {w:.4f} on [0,0.45], concave on [0.45,0.55]; -A' <= {w2:.4f}")

    # ---- kappa_3
    h = lambda x: -(A(3, x) + A(3, 1 - x))
    dh = lambda x: -(A(4, x) - A(4, 1 - x))
    assert absup(h(iv.mpf(0)) - k3) < 1e-25
    w = certify_below(lambda X: absup(mean_value(h, dh)(X)), 0.02, 0.5, k3.a)
    certify_below(lambda X: dh(X).b, 0.0, 0.02, 0.0)                       # decreasing on [0, 0.02]  =>  h <= h(0) there
    assert h(iv.mpf(0.02)).a > -k3.a
    w2 = certify_below(lambda X: absup(mean_value(lambda x: A(3, x), lambda x: A(4, x))(X)), 0.0, 1.0, k3.a)
    R["kappa3"] = dict(value=float(k3.mid), bound_outside_neighbourhood=w, max_abs_A3_below=w2)
    log(f"kappa_3 = {float(k3.mid):.10f}: |A'''(x)+A'''(1-x)| <= {w:.3f} on [0.02,0.5], monotone on [0,0.02]; |A'''| <= {w2:.3f}")

    # ---- gamma_3
    assert absup(g(3, iv.mpf(0)) - g3) < 1e-25 and absup(g(3, iv.mpf(1)) - g3) < 1e-25
    w = certify_below(lambda X: absup(mean_value(lambda x: g(3, x), lambda x: g(4, x))(X)), 0.02, 0.98, g3.a)
    certify_below(lambda X: g(4, X).b, 0.0, 0.02, 0.0)                     # decreasing from g'''(0)
    certify_below(lambda X: -g(4, X).a, 0.98, 1.0, 0.0)                    # increasing towards g'''(1)
    assert g(3, iv.mpf(0.02)).a > -g3.a and g(3, iv.mpf(0.98)).a > -g3.a
    R["gamma3"] = dict(value=float(g3.mid), bound_outside_neighbourhood=w)
    log(f"gamma_3 = {float(g3.mid):.10f}: |g'''| <= {w:.3f} on [0.02,0.98], monotone near both ends")

    # ---- eps_2 (maximum at x = 1/2)
    certify_below(lambda X: E(2, X).b, 0.4, 0.6, 0.0)                      # E'' < 0 near 1/2: the sum is -E''(x) - E''(1-x)
    certify_below(lambda X: (-E(4, X) - E(4, 1 - X)).b, 0.4, 0.6, 0.0)     # concave and symmetric  =>  maximum at 1/2
    assert absup(-2 * E(2, half) - e2) < 1e-25
    up = lambda X: absup(mean_value(lambda x: E(2, x), lambda x: E(3, x))(X)) + absup(mean_value(lambda x: E(2, x), lambda x: E(3, x))(1 - X))
    w = certify_below(up, 0.0, 0.4, e2.a)
    R["eps2"] = dict(value=float(e2.mid), bound_outside_neighbourhood=w)
    log(f"eps_2 = {float(e2.mid):.10f}: |E''(x)|+|E''(1-x)| <= {w:.4f} on [0,0.4], concave on [0.4,0.6]")

    # ---- eps_3 (maximum at x = 0 and 1)
    certify_below(lambda X: E(3, X).b, 0.0, 0.02, 0.0)
    certify_below(lambda X: E(3, 1 - X).b, 0.0, 0.02, 0.0)                 # both terms negative near 0
    certify_below(lambda X: (-E(4, X) + E(4, 1 - X)).b, 0.0, 0.02, 0.0)    # the sum decreases on [0, 0.02]
    assert absup(-E(3, iv.mpf(0)) - E(3, iv.mpf(1)) - e3) < 1e-25
    up = lambda X: absup(mean_value(lambda x: E(3, x), lambda x: E(4, x))(X)) + absup(mean_value(lambda x: E(3, x), lambda x: E(4, x))(1 - X))
    w = certify_below(up, 0.02, 0.5, e3.a)
    R["eps3"] = dict(value=float(e3.mid), bound_outside_neighbourhood=w)
    log(f"eps_3 = {float(e3.mid):.10f}: |E'''(x)|+|E'''(1-x)| <= {w:.3f} on [0.02,0.5], decreasing on [0,0.02]")

    # ---- constants without a closed form: upper roundings
    up = lambda X: absup(mean_value(lambda x: A(2, 1 - x) - A(2, x), lambda x: -A(3, 1 - x) - A(3, x))(X))
    certify_below(up, 0.0, 1.0, 5.9628)
    certify_below(lambda X: absup(mean_value(lambda x: A(2, x), lambda x: A(3, x))(X)), 0.0, 1.0, 5.9628)
    br = lambda x: PI**2 / 2 * iv.cos(PI * x) * x * (1 - x) + PI * iv.sin(PI * x) * (1 - 2 * x)
    dbr = lambda x: -PI**3 / 2 * iv.sin(PI * x) * x * (1 - x) + 3 * PI**2 / 2 * iv.cos(PI * x) * (1 - 2 * x) - 2 * PI * iv.sin(PI * x)
    certify_below(lambda X: absup(mean_value(br, dbr)(X)), 0.0, 1.0, 1.7775)
    up = lambda X: absup(mean_value(lambda x: E(1, x), lambda x: E(2, x))(X)) + absup(mean_value(lambda x: E(1, x), lambda x: E(2, x))(1 - X))
    certify_below(up, 0.0, 1.0, 0.3987)
    R["upper_roundings"] = dict(kappa2=5.9628, gamma2=1.7775, eps1=0.3987)
    log("kappa_2 < 5.9628, gamma_2 < 1.7775, eps_1 < 0.3987: certified")

    # ---- the 16 vertices of the admissible coefficient set of the generalized law
    def xi(n, x, v):
        l, a, r, ab = v
        sg = (-1) ** n
        return (1 if n == 1 else 0) - l * A(n, x) + r * sg * A(n, 1 - x) + a * E(n, x) + ab * sg * E(n, 1 - x)

    vertices = [(l, a, r, ab) for (l, a) in ((0, 0), (0, -2), (1, 0), (1, 2)) for (r, ab) in ((0, 0), (0, 2), (1, 0), (1, -2))]
    worst1 = worst2 = worst3 = 0.0
    for v in vertices:
        if v != (1, 0, 1, 0):                                             # this vertex is 1 + (kappa_1 function), certified above
            worst1 = max(worst1, certify_below(lambda X: mean_value(lambda x: xi(1, x, v), lambda x: xi(2, x, v))(X).b, 0.0, 1.0, 1.90))
        worst2 = max(worst2, certify_below(lambda X: absup(mean_value(lambda x: xi(2, x, v), lambda x: xi(3, x, v))(X)), 0.0, 1.0, 6.5272))
        f3 = lambda x: xi(3, x, v)
        f4 = lambda x: xi(4, x, v)
        worst3 = max(worst3, certify_below(lambda X: absup(mean_value(f3, f4)(X)), 0.02, 0.98, k3.a))
        for (a_, b_, end) in ((0.0, 0.02, 0.0), (0.98, 1.0, 1.0)):
            try:
                certify_below(lambda X: absup(mean_value(f3, f4)(X)), a_, b_, k3.a)
            except AssertionError:
                # the vertex reaches kappa_3 at this end: |xi'''| is monotone there and equals kappa_3 at the end point
                I4 = f4(iv.mpf([a_, b_]))
                assert I4.a > 0 or I4.b < 0, v
                inner = a_ if end == 1.0 else b_
                assert absup(abs(f3(iv.mpf(end))) - k3) < 1e-24 and absup(f3(iv.mpf(inner))) < k3.a, v
    R["vertices"] = dict(xi1_other_vertices_below=worst1, xi2_all_below=6.5272, xi3_interior_bound=worst3, kappa2_hat_upper=6.5272)
    log(f"16 vertices: xi' <= {worst1:.4f} < 1.90 except for l=r=1, a=abar=0 (which gives 1+kappa_1); "
        f"|xi''| < 6.5272 (kappa_2_hat); |xi'''| <= {worst3:.3f} on [0.02,0.98] and <= kappa_3 near the ends")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(R, open(os.path.join(HERE, "results", "certify_constants.json"), "w"), indent=1)
    open(os.path.join(HERE, "results", "certify_constants_log.txt"), "w").write("\n".join(LOG) + "\nALL CERTIFIED\n")
    log("ALL CERTIFIED")


if __name__ == "__main__":
    main()
