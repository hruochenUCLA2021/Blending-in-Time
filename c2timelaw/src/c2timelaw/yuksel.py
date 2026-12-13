"""Timed trajectory on Yuksel's C^2 interpolating spline (quadratic Bezier interpolation functions)."""
from math import pi

import numpy as np

from . import kernels as K
from .timelaw import TimeLaw
from .trajectory import Trajectory, _check_ends, _check_times

__all__ = ["YukselTrajectory", "curvature_max_parameter"]


def curvature_max_parameter(p0, p1, p2):
    """Parameter t in (0, 1) at which the parabola through p0, p1, p2 passes p1.

    The parabola is the quadratic Bezier curve from p0 to p2 that has its point
    of maximal curvature at p1 (Yuksel 2020).  t is the root of a cubic equation.
    """
    u, v = p0 - p1, p2 - p0
    if not (np.dot(u, u) > 0 and np.dot(p2 - p1, p2 - p1) > 0):
        raise ValueError("two consecutive via-points coincide")
    c = [np.dot(v, v), 3.0 * np.dot(v, u), np.dot(2.0 * u - v, u), -np.dot(u, u)]
    roots = np.roots(c)
    roots = roots[np.abs(roots.imag) < 1e-9].real
    roots = roots[(roots > 0.0) & (roots < 1.0)]
    if roots.size == 0:
        raise ValueError("no admissible parameter for the via-points %s, %s, %s" % (p0, p1, p2))
    return float(roots[0])


class YukselTrajectory(Trajectory):
    """C^2 trajectory through via-points at prescribed times.

    The path is Yuksel's C^2 interpolating spline with quadratic Bezier
    interpolation functions.  The trajectory reaches ``points[k]`` at
    ``times[k]``, has continuous velocity and acceleration, and never moves
    backwards along the path, for every choice of the times.

    Parameters
    ----------
    points : array (n, d)
        Via-points, n >= 3, in any dimension d.
    times : array
        Strictly increasing prescribed times.  Open path: one time per
        via-point.  Closed path: n + 1 times; the last one is the time at which
        the motion is back at ``points[0]``.
    closed : bool
        Closed path through the via-points.
    ends : {"free", "rest", "periodic"}
        "free" (default for an open path): the first and the last segment are
        timed by a single three-point law; the motion starts and ends with a
        non-zero velocity.
        "rest": the motion starts and ends with zero velocity and acceleration.
        "periodic" (default for a closed path, not available for an open one):
        the motion repeats with the period ``times[-1] - times[0]`` and is C^2
        everywhere; it can be evaluated at any time.
    """

    max_order = 3

    def __init__(self, points, times, closed=False, ends=None):
        P = np.array(points, float)
        if P.ndim != 2:
            raise ValueError("points must be an array of shape (n, d)")
        closed = bool(closed)
        if closed and len(P) > 3 and np.allclose(P[0], P[-1]):
            P = P[:-1]                                   # first point repeated at the end
        if len(P) < 3:
            raise ValueError("at least three via-points are required")
        n = len(P)
        N = n if closed else n - 1                       # number of segments
        self.closed = closed
        self.ends = _check_ends(closed, ends)
        self.points = P
        self.dim = P.shape[1]
        self.times = _check_times(times, N + 1)

        # interpolation functions F_i (parabola through p_{i-1}, p_i, p_{i+1})
        centres = range(n) if closed else range(1, n - 1)
        self.t = np.full(n, np.nan)                      # p_i = F_i(t_i)
        self.b = np.full_like(P, np.nan)                 # middle Bezier point of F_i
        for i in centres:
            pm, pp = P[(i - 1) % n], P[(i + 1) % n]
            ti = curvature_max_parameter(pm, P[i], pp)
            self.t[i] = ti
            self.b[i] = (P[i] - (1 - ti) ** 2 * pm - ti**2 * pp) / (2 * (1 - ti) * ti)

        # segments: C_k(xi) = Bezier(p_k, q_k, p_{k+1})(xi) - e_k g(xi)
        self._p0 = np.array([P[k] for k in range(N)])
        self._p1 = np.array([P[(k + 1) % n] for k in range(N)])
        self._qplus = np.full((N, self.dim), np.nan)     # control point of the arc of F_k
        self._qminus = np.full((N, self.dim), np.nan)    # control point of the arc of F_{k+1}
        self._q = np.empty((N, self.dim))
        self._e = np.zeros((N, self.dim))
        for k in range(N):
            i, j = k, (k + 1) % n                        # centres of the two interpolation functions
            if not np.isnan(self.t[i]):
                self._qplus[k] = (1 - self.t[i]) * self.b[i] + self.t[i] * self._p1[k]
            if not np.isnan(self.t[j]):
                self._qminus[k] = (1 - self.t[j]) * self._p0[k] + self.t[j] * self.b[j]
            both = not np.isnan(self.t[i]) and not np.isnan(self.t[j])
            if both:
                self._q[k] = self._qplus[k]
                self._e[k] = 2.0 * (self._qplus[k] - self._qminus[k])
            else:
                self._q[k] = self._qplus[k] if not np.isnan(self.t[i]) else self._qminus[k]

        # joint data: beta1 = (1 - t_k) / t_k, beta2 = 0
        beta1 = np.ones(N + 1)
        for k in range(N + 1):
            tk = self.t[k % n]
            if not np.isnan(tk):
                beta1[k] = (1 - tk) / tk
        self.law = TimeLaw(np.diff(self.times), beta1, None, periodic=self.ends == "periodic",
                           rest=self.ends == "rest", w0=self.t[1])

    # ------------------------------------------------------------------ paper quantities
    @property
    def mismatch_left(self):
        """Left mismatches l_k = max(0, 1 - mu_{k-1} / mu_k)."""
        return self.law.l

    @property
    def mismatch_right(self):
        """Right mismatches r_k = max(0, 1 - mu_{k+1} / mu_k)."""
        return self.law.r

    # ------------------------------------------------------------------ geometry
    def _geometry(self, k, xi, order):
        p0, q, p1, e = self._p0[k], self._q[k], self._p1[k], self._e[k]
        x = xi[:, None]
        out = [(1 - x) ** 2 * p0 + 2 * (1 - x) * x * q + x**2 * p1 - K.g(xi, 0)[:, None] * e]
        if order >= 1:
            out.append(2 * ((1 - x) * (q - p0) + x * (p1 - q)) - K.g(xi, 1)[:, None] * e)
        if order >= 2:
            out.append(2 * (p0 - 2 * q + p1) - K.g(xi, 2)[:, None] * e)
        if order >= 3:
            out.append(-K.g(xi, 3)[:, None] * e)
        return out

    def path(self, k, xi, order=0):
        """Segment k of the path at the local parameter ``xi`` in [0, 1] (derivative of order ``order``)."""
        xi = np.atleast_1d(np.asarray(xi, float))
        return self._geometry(k, xi, order)[order]

    def enclosure(self, k):
        """Corner points of the region Q_k that contains the trajectory during [T_k, T_{k+1}].

        The region is the convex hull of the returned points.  It depends only
        on the via-points, not on the prescribed times.
        """
        pts = [self._p0[k]]
        if not np.isnan(self._qplus[k, 0]):
            pts.append(self._qplus[k])
        if not np.isnan(self._qminus[k, 0]):
            pts.append(self._qminus[k])
        pts.append(self._p1[k])
        return np.array(pts)

    def _derivative_bounds(self, k, axis=None):
        # the bounds hold for every seminorm; axis selects the absolute value of one coordinate
        n = np.linalg.norm if axis is None else (lambda v: abs(float(v[axis])))
        p0, p1 = self._p0[k], self._p1[k]
        arcs = [q for q in (self._qplus[k], self._qminus[k]) if not np.isnan(q[0])]
        ne = n(self._e[k])
        V = 2.0 * max(max(n(q - p0), n(p1 - q)) for q in arcs) + pi / 8.0 * ne
        W = 2.0 * max(n(p0 - 2 * q + p1) for q in arcs) + K.GAMMA2 * ne
        U = K.GAMMA3 * ne
        return V, W, U

    def with_times(self, times):
        pts = self.points
        return YukselTrajectory(pts, times, closed=self.closed, ends=self.ends)

    def __repr__(self):
        return (f"YukselTrajectory({len(self.points)} via-points in R^{self.dim}, "
                f"{'closed' if self.closed else 'open'}, ends={self.ends!r}, "
                f"t in [{self.times[0]:g}, {self.times[-1]:g}])")
