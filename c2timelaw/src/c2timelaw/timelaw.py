"""The time-law in its normal form.

A path consists of N segments.  Segment k is traversed during
[T_k, T_{k+1}] and has the duration h_k.  With the local time
y = (t - T_k) / h_k in [0, 1], the time-law gives the local path parameter

    xi_k(y) in [0, 1],     xi_k(0) = 0,  xi_k(1) = 1,  xi_k' > 0,

so that the trajectory is C(t) = C_k(xi_k(y)).  The law of a segment depends
only on the data of its two joints and on the durations of the two
neighbouring segments, which is why it is local.

The joints are described by the numbers (beta1, beta2) of second-order
geometric continuity,

    C_k'(0)  = beta1 C_{k-1}'(1),
    C_k''(0) = beta1^2 C_{k-1}''(1) + beta2 C_{k-1}'(1).

beta2 = 0 at every joint gives the original law (Yuksel's spline); a non-zero
beta2 gives the generalized law for curvature-continuous paths.
"""
from collections import namedtuple
from math import sqrt

import numpy as np

from . import kernels as K

__all__ = ["TimeLaw", "RateBounds", "lam"]

RateBounds = namedtuple("RateBounds", "lower upper second third")
RateBounds.__doc__ = """Bounds on the normalized time-law of every segment.

lower <= xi'(y) <= upper,  |xi''(y)| <= second,  |xi'''(y)| <= third.
The parameter rate is ds/dt = mu_k xi'(y), with the mean rate mu_k."""


def lam(D):
    """Factor by which the rate at a joint is reduced (1 for 0 <= D <= 2)."""
    D = float(D)
    if D > 0.0:
        return min(1.0, 2.0 / D)
    return 2.0 / (1.0 + sqrt(1.0 + 2.0 * abs(D)))


class TimeLaw:
    """Time-law for N segments with given durations and joint data.

    Parameters
    ----------
    durations : array (N,)
        Durations h_k > 0 of the segments.
    beta1, beta2 : array (N+1,)
        Joint data, indexed by the joint (joint k lies between segment k-1 and
        segment k).  For an open path the entries 0 and N are not used.  For a
        periodic path joint N is joint 0 and entry N must repeat entry 0.
        ``beta2=None`` means zero.
    theta : float or array (N+1,)
        Split in [0, 1]: share of the acceleration jump that is produced after
        the joint.  Only relevant where beta2 is not zero.
    periodic : bool
        True: every segment blends two three-point laws (closed path that is
        traversed periodically).  False: the first and the last segment use a
        single three-point law.
    rest : bool
        Start and end at rest (not available for a periodic law).
    w0 : float
        Width of the first parameter interval (only scales the parameter s).
    """

    def __init__(self, durations, beta1, beta2=None, theta=0.5, periodic=False, rest=False, w0=1.0):
        h = np.array(durations, float).ravel()
        N = h.size
        if N < 2:
            raise ValueError("at least two segments are required")
        if not np.all(np.isfinite(h)) or np.any(h <= 0):
            raise ValueError("the durations must be positive (prescribed times strictly increasing)")
        if periodic and rest:
            raise ValueError("a periodic time-law cannot start and end at rest")
        b1 = np.array(beta1, float).ravel()
        b2 = np.zeros(N + 1) if beta2 is None else np.array(beta2, float).ravel()
        th = np.broadcast_to(np.asarray(theta, float), (N + 1,)).copy()
        if b1.size != N + 1 or b2.size != N + 1:
            raise ValueError("beta1 and beta2 must have one entry per joint (N + 1 entries)")
        used = slice(0, N + 1) if periodic else slice(1, N)
        if np.any(b1[used] <= 0):
            raise ValueError("beta1 must be positive")
        if np.any(th[used] < 0) or np.any(th[used] > 1):
            raise ValueError("theta must lie in [0, 1]")

        self.N = N
        self.h = h
        self.periodic = bool(periodic)
        self.rest = bool(rest)
        self.beta1, self.beta2, self.theta = b1, b2, th
        self.Dplus = th * b2 / (2.0 * b1)
        self.Dminus = (1.0 - th) * b2 / (2.0 * b1**2)
        self.has_left = np.array([periodic or k >= 1 for k in range(N)])
        self.has_right = np.array([periodic or k <= N - 2 for k in range(N)])

        # coefficients of the normal form
        self.l = np.zeros(N)
        self.r = np.zeros(N)
        self.a = np.zeros(N)
        self.abar = np.zeros(N)
        for k in range(N):
            if self.has_left[k]:
                hp = h[(k - 1) % N]
                ratio = min(lam(self.Dminus[k]) * h[k] / (b1[k] * hp), lam(self.Dplus[k]))   # m_k / mu_k
                self.l[k] = 1.0 - ratio
                self.a[k] = -self.Dplus[k] * ratio**2
            if self.has_right[k]:
                hn = h[(k + 1) % N]
                ratio = min(lam(self.Dminus[k + 1]), lam(self.Dplus[k + 1]) * b1[k + 1] * h[k] / hn)   # m_{k+1} / mu_k
                self.r[k] = 1.0 - ratio
                self.abar[k] = self.Dminus[k + 1] * ratio**2

        # rest-to-rest warp: 1 on the first segment, 2 on the last one
        self.warp = np.zeros(N, int)
        if rest:
            self.warp[0], self.warp[-1] = 1, 2

        # global parameter (one traversal): widths, knots, mean rates
        w = np.empty(N)
        w[0] = w0
        for k in range(1, N):
            w[k] = b1[k] * w[k - 1]
        self.w = w
        self.s = np.concatenate([[0.0], np.cumsum(w)])
        self.mu = w / h

    # ------------------------------------------------------------------ evaluation
    def _xi_unwarped(self, k, x, order):
        l, r, a, ab = self.l[k], self.r[k], self.a[k], self.abar[k]
        left, right = self.has_left[k], self.has_right[k]
        out = []
        for o in range(order + 1):
            sg = (-1.0) ** o
            v = x.copy() if o == 0 else (np.ones_like(x) if o == 1 else np.zeros_like(x))
            if left and right:
                v = v - l * K.A(x, o) + r * sg * K.A(1 - x, o) + a * K.E(x, o) + ab * sg * K.E(1 - x, o)
            elif right:
                v = v + r * sg * K.psi(1 - x, o) + ab * sg * K.chi(1 - x, o)
            elif left:
                v = v - l * K.psi(x, o) + a * K.chi(x, o)
            out.append(v)
        return out

    def xi(self, k, y, order=3):
        """xi_k(y) and its derivatives with respect to y, up to ``order`` (at most 3).

        Returns a list ``[xi, xi', xi'', ...]``.
        """
        if not 0 <= order <= 3:
            raise ValueError("order must be between 0 and 3")
        y = np.asarray(y, float)
        wp = self.warp[k]
        if wp == 0:
            return self._xi_unwarped(k, y, order)
        if wp == 1:                                     # x = omega(y)
            xd = [K.omega(y, o) for o in range(order + 1)]
        else:                                           # x = 1 - omega(1 - y)
            xd = [1.0 - K.omega(1 - y, 0)] + [-((-1.0) ** o) * K.omega(1 - y, o) for o in range(1, order + 1)]
        X = self._xi_unwarped(k, xd[0], order)
        out = [X[0]]
        if order >= 1:
            out.append(X[1] * xd[1])
        if order >= 2:
            out.append(X[2] * xd[1] ** 2 + X[1] * xd[2])
        if order >= 3:
            out.append(X[3] * xd[1] ** 3 + 3.0 * X[2] * xd[1] * xd[2] + X[1] * xd[3])
        return out

    # ------------------------------------------------------------------ bounds
    def rate_bounds(self):
        """Proved bounds on xi' , |xi''| and |xi'''| of every segment (:class:`RateBounds`)."""
        N = self.N
        lower, up1, up2, up3 = (np.empty(N) for _ in range(4))
        for k in range(N):
            rho = max(self.l[k], self.r[k])
            al = max(abs(self.a[k]), abs(self.abar[k]))
            if self.has_left[k] and self.has_right[k]:
                X1 = min(1.0 + K.KAPPA1 * rho + K.EPS1 * al, 1.0 + K.KAPPA1)
                X2 = min(K.KAPPA2 * rho + K.EPS2 * al, K.KAPPA2_HAT)
                X3 = min(K.KAPPA3 * rho + K.EPS3 * al, K.KAPPA3)
            else:
                X1 = min(1.0 + 2.0 * rho + al, 3.0)
                X2 = min(6.0 * rho + 4.0 * al, 8.0)
                X3 = min(6.0 * rho + 6.0 * al, 12.0)
            joints = ([k] if self.has_left[k] else []) + ([k + 1] if self.has_right[k] else [])
            q = 1.0 if all(self.beta2[j] <= 0.0 for j in joints) else 1.0 / 3.0
            lo = q * min(1.0 - self.l[k], 1.0 - self.r[k])
            if self.warp[k]:
                # composition with the rest-to-rest warp (chain rule)
                lo = 0.0
                X3 = X3 * K.OMEGA1**3 + 3.0 * X2 * K.OMEGA1 * K.OMEGA2 + X1 * K.OMEGA3
                X2 = X2 * K.OMEGA1**2 + X1 * K.OMEGA2
                X1 = X1 * K.OMEGA1
            lower[k], up1[k], up2[k], up3[k] = lo, X1, X2, X3
        return RateBounds(lower, up1, up2, up3)
