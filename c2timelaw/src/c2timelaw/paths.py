"""Path segments for :class:`c2timelaw.G2Trajectory`.

A segment is any callable ``seg(v, order)`` that returns the derivative of
order ``order`` of the segment at the local parameters ``v`` (an array with
values in [0, 1]) as an array of shape ``(len(v), dim)``.  Orders 0, 1 and 2
are required; order 3 is required only for the jerk.

Optional attributes of a segment:

    max_order            highest available derivative (default 3)
    derivative_bounds()  -> (V, W, U), upper bounds on the norms of the first
                         three derivatives on [0, 1] (needed for the kinematic bounds)
    hull_points()        -> points whose convex hull contains the segment
"""
from math import comb, factorial

import numpy as np

__all__ = ["BezierSegment", "FunctionSegment", "beta_spline"]


class BezierSegment:
    """Bezier curve of any degree, given by its control points (array (n + 1, d))."""

    max_order = 3

    def __init__(self, control_points):
        b = np.array(control_points, float)
        if b.ndim != 2 or len(b) < 2:
            raise ValueError("control_points must be an array of shape (n + 1, d) with n >= 1")
        self.control_points = b
        self.degree = len(b) - 1
        # forward differences Delta^o b_i for o = 0..3
        self._diff = [b]
        for _ in range(3):
            prev = self._diff[-1]
            self._diff.append(np.diff(prev, axis=0) if len(prev) > 1 else np.zeros((0, b.shape[1])))

    def __call__(self, v, order=0):
        v = np.atleast_1d(np.asarray(v, float))
        n, d = self.degree, self.control_points.shape[1]
        if order > n:
            return np.zeros((v.size, d))
        m = n - order                                    # degree of the derivative curve
        c = self._diff[order]
        basis = np.stack([comb(m, i) * v**i * (1 - v) ** (m - i) for i in range(m + 1)], axis=1)
        return factorial(n) / factorial(m) * basis @ c

    def derivative_bounds(self, axis=None):
        """Upper bounds on the first three derivatives: of their norms, or of coordinate ``axis`` if given."""
        n = self.degree
        out = []
        for o in (1, 2, 3):
            c = self._diff[o]
            scale = factorial(n) / factorial(n - o) if o <= n else 0.0
            size = np.linalg.norm(c, axis=1) if axis is None else np.abs(c[:, axis])
            out.append(scale * float(np.max(size)) if len(c) else 0.0)
        return tuple(out)

    def hull_points(self):
        return self.control_points

    def __repr__(self):
        return f"BezierSegment(degree {self.degree}, R^{self.control_points.shape[1]})"


class FunctionSegment:
    """Segment given by functions for the position and its derivatives.

    ``f``, ``df``, ``d2f`` (and optionally ``d3f``) take an array ``v`` of
    local parameters in [0, 1] and return an array of shape ``(len(v), dim)``.
    ``bounds=(V, W, U)`` are optional upper bounds on the norms of the first
    three derivatives; they are needed only for ``kinematic_bounds``.  For
    bounds per coordinate (``kinematic_bounds(per_axis=True)``), give each of
    V, W, U as a sequence with one bound per coordinate.
    """

    def __init__(self, f, df, d2f, d3f=None, bounds=None):
        self._f = [f, df, d2f] + ([d3f] if d3f is not None else [])
        self.max_order = len(self._f) - 1
        self._bounds = bounds

    def __call__(self, v, order=0):
        v = np.atleast_1d(np.asarray(v, float))
        if order > self.max_order:
            raise ValueError(f"this segment provides derivatives up to order {self.max_order}")
        out = np.asarray(self._f[order](v), float)
        return out.reshape(v.size, -1)

    def derivative_bounds(self, axis=None):
        if self._bounds is None:
            raise ValueError("no derivative bounds were given for this segment (argument bounds=(V, W, U))")
        if axis is None:
            return tuple(float(np.linalg.norm(b)) if np.ndim(b) else float(b) for b in self._bounds)
        if any(np.ndim(b) == 0 for b in self._bounds):
            raise ValueError("bounds per coordinate need bounds=(V, W, U) with one value per coordinate in each entry")
        return tuple(float(np.asarray(b, float)[axis]) for b in self._bounds)


def beta_spline(control_points, beta1=1.0, beta2=0.0, closed=False):
    """Cubic Beta-spline (Barsky) as a list of :class:`BezierSegment`.

    The curve is curvature-continuous (G^2) with the same shape parameters
    ``beta1 > 0`` (bias) and ``beta2`` (tension) at every joint; it is C^2 in
    its own parameter only for beta1 = 1, beta2 = 0 (uniform cubic B-spline).
    An open curve with m control points has m - 3 segments, a closed one m.
    """
    V = np.array(control_points, float)
    m = len(V)
    if m < 4:
        raise ValueError("at least four control points are required")
    b1, b2 = float(beta1), float(beta2)
    dl = b2 + 2 * b1**3 + 4 * b1**2 + 4 * b1 + 2
    if b1 <= 0 or dl <= 0:
        raise ValueError("beta1 must be positive and beta2 + 2 beta1^3 + 4 beta1^2 + 4 beta1 + 2 > 0")
    # basis polynomials in u, highest power first
    basis = [
        np.array([-1, 3, -3, 1]) * 2 * b1**3,
        2 * b1**3 * np.array([1, -3, 3, 0]) + 2 * b1**2 * np.array([1, -3, 0, 2])
        + 2 * b1 * np.array([1, 0, -3, 2]) + b2 * np.array([2, -3, 0, 1]),
        2 * b1**2 * np.array([-1, 3, 0, 0]) + 2 * b1 * np.array([-1, 0, 3, 0])
        + b2 * np.array([-2, 3, 0, 0]) + 2 * np.array([-1, 0, 0, 1]),
        np.array([2, 0, 0, 0]),
    ]
    basis = [np.asarray(c, float) / dl for c in basis]
    val = lambda u, o: np.array([np.polyval(np.polyder(c, o) if o else c, u) for c in basis])
    segs = []
    for i in (range(m) if closed else range(2, m - 1)):
        ctrl = V[[(i - 2) % m, (i - 1) % m, i % m, (i + 1) % m]]
        p0, d0, p3, d3 = val(0.0, 0) @ ctrl, val(0.0, 1) @ ctrl, val(1.0, 0) @ ctrl, val(1.0, 1) @ ctrl
        segs.append(BezierSegment([p0, p0 + d0 / 3.0, p3 - d3 / 3.0, p3]))
    return segs
