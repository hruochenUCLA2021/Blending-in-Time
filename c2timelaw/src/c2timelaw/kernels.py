"""Kernel functions and universal constants of the time-law.

Every function takes an ``order`` argument (0 to 3) and returns the derivative
of that order.  The names follow the paper:

    psi(y)   = y - y^3                      cubic part of a three-point law
    chi(y)   = y^2 (1 - y)                  acceleration part (generalized law)
    cos2(x)  = cos^2(pi x / 2)              blending weight
    A(x)     = cos2(x) psi(x)               kernel of the original law
    E(x)     = cos2(x) chi(x)               kernel of the generalized law
    g(xi)    = sin^2(pi xi / 2) xi (1 - xi) kernel of Yuksel's blended segment
    omega(y) = 6 y^3 - 8 y^4 + 3 y^5        rest-to-rest warp
"""
from math import comb, pi

import numpy as np

__all__ = [
    "psi", "chi", "cos2", "sin2", "A", "E", "g", "omega", "compute_constants",
    "KAPPA1", "KAPPA2", "KAPPA3", "KAPPA2_HAT", "EPS1", "EPS2", "EPS3",
    "GAMMA2", "GAMMA3", "OMEGA1", "OMEGA2", "OMEGA3",
]


def _leibniz(f, h, x, order):
    """Derivative of the product f(x) h(x)."""
    return sum(comb(order, j) * f(x, j) * h(x, order - j) for j in range(order + 1))


def psi(y, order=0):
    y = np.asarray(y, float)
    if order == 0:
        return y - y**3
    if order == 1:
        return 1.0 - 3.0 * y**2
    if order == 2:
        return -6.0 * y
    if order == 3:
        return np.full_like(y, -6.0)
    return np.zeros_like(y)


def chi(y, order=0):
    y = np.asarray(y, float)
    if order == 0:
        return y**2 - y**3
    if order == 1:
        return 2.0 * y - 3.0 * y**2
    if order == 2:
        return 2.0 - 6.0 * y
    if order == 3:
        return np.full_like(y, -6.0)
    return np.zeros_like(y)


def cos2(x, order=0):
    x = np.asarray(x, float)
    k = order % 4
    amp = 0.5 * pi**order
    if order == 0:
        return 0.5 * (1.0 + np.cos(pi * x))
    if k == 1:
        return -amp * np.sin(pi * x)
    if k == 2:
        return -amp * np.cos(pi * x)
    if k == 3:
        return amp * np.sin(pi * x)
    return amp * np.cos(pi * x)


def sin2(x, order=0):
    if order == 0:
        return 1.0 - cos2(x, 0)
    return -cos2(x, order)


def _q(x, order=0):
    """q(x) = x (1 - x)."""
    x = np.asarray(x, float)
    if order == 0:
        return x - x**2
    if order == 1:
        return 1.0 - 2.0 * x
    if order == 2:
        return np.full_like(x, -2.0)
    return np.zeros_like(x)


def A(x, order=0):
    return _leibniz(cos2, psi, x, order)


def E(x, order=0):
    return _leibniz(cos2, chi, x, order)


def g(xi, order=0):
    return _leibniz(sin2, _q, xi, order)


def omega(y, order=0):
    y = np.asarray(y, float)
    if order == 0:
        return 6.0 * y**3 - 8.0 * y**4 + 3.0 * y**5
    if order == 1:
        return 18.0 * y**2 - 32.0 * y**3 + 15.0 * y**4
    if order == 2:
        return 36.0 * y - 96.0 * y**2 + 60.0 * y**3
    if order == 3:
        return 36.0 - 192.0 * y + 180.0 * y**2
    raise ValueError("omega is implemented up to order 3")


# ---------------------------------------------------------------------------
# Universal constants.  The ones without a closed form are maxima of explicit
# functions of one variable; they are rounded upwards in the last digit so
# that the bounds stay valid.  ``compute_constants`` recomputes all of them.
# ---------------------------------------------------------------------------
KAPPA1 = 3.0 * pi / 8.0 - 0.25          # 0.92810, rate bound of an interior segment
KAPPA2 = 5.9627421443                   # bound on the second derivative
KAPPA3 = 6.0 + 4.5 * pi**2              # 50.413, bound on the third derivative
KAPPA2_HAT = 6.5271004008               # data-independent bound, generalized law
EPS1 = 0.3986897100                     # contributions of the acceleration coefficients
EPS2 = 1.0 + pi / 2.0
EPS3 = 6.0 + 1.5 * pi**2
GAMMA2 = 1.7774564031                   # second derivative of Yuksel's blended segment
GAMMA3 = 1.5 * pi**2                    # third derivative of Yuksel's blended segment
OMEGA1 = 189.0 / 125.0                  # max of omega'
OMEGA2 = 3.9402339530                   # max of |omega''|
OMEGA3 = 36.0                           # max of |omega'''|


def compute_constants(n=400001):
    """Recompute the constants on a grid of ``n`` points (for verification)."""
    x = np.linspace(0.0, 1.0, n)
    y = 1.0 - x
    out = {
        "KAPPA1": np.max(-A(x, 1) - A(y, 1)),
        "KAPPA2": max(np.max(np.abs(A(y, 2) - A(x, 2))), np.max(np.abs(A(x, 2)))),
        "KAPPA3": max(np.max(np.abs(A(x, 3) + A(y, 3))), np.max(np.abs(A(x, 3)))),
        "EPS1": np.max(np.abs(E(x, 1)) + np.abs(E(y, 1))),
        "EPS2": np.max(np.abs(E(x, 2)) + np.abs(E(y, 2))),
        "EPS3": np.max(np.abs(E(x, 3)) + np.abs(E(y, 3))),
        "GAMMA2": np.max(np.abs(0.5 * pi**2 * np.cos(pi * x) * x * y + pi * np.sin(pi * x) * (1 - 2 * x))),
        "GAMMA3": np.max(np.abs(g(x, 3))),
        "OMEGA1": np.max(omega(x, 1)),
        "OMEGA2": np.max(np.abs(omega(x, 2))),
        "OMEGA3": np.max(np.abs(omega(x, 3))),
    }
    # data-independent bounds of the generalized law: the derivatives of xi are
    # affine in (l, a, r, abar), so the maxima are attained at the 16 vertices
    # of the admissible set
    vert_left = [(0, 0), (0, -2), (1, 0), (1, 2)]
    vert_right = [(0, 0), (0, 2), (1, 0), (1, -2)]
    cap = [0.0, 0.0, 0.0]
    for l, a in vert_left:
        for r, ab in vert_right:
            d1 = 1 - l * A(x, 1) - r * A(y, 1) + a * E(x, 1) - ab * E(y, 1)
            d2 = -l * A(x, 2) + r * A(y, 2) + a * E(x, 2) + ab * E(y, 2)
            d3 = -l * A(x, 3) - r * A(y, 3) + a * E(x, 3) - ab * E(y, 3)
            cap = [max(cap[0], d1.max()), max(cap[1], np.abs(d2).max()), max(cap[2], np.abs(d3).max())]
    out["CAP1"], out["KAPPA2_HAT"], out["CAP3"] = cap
    return {k: float(v) for k, v in out.items()}
