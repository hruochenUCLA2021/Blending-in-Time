"""Common interface of the timed trajectories."""
from collections import namedtuple

import numpy as np

from .timelaw import RateBounds  # noqa: F401  (re-exported)

__all__ = ["Trajectory", "KinematicBounds"]

KinematicBounds = namedtuple("KinematicBounds", "speed acceleration jerk")
KinematicBounds.__doc__ = """Upper bounds on velocity, acceleration and jerk.

Bounds on the norms: each field is an array with one entry per segment.
Bounds per coordinate (``per_axis=True``): each field has the shape (n_segments, dim)."""

_NAMES = ("position", "velocity", "acceleration", "jerk")


def _check_ends(closed, ends):
    if ends is None:
        ends = "periodic" if closed else "free"
    allowed = ("periodic", "free", "rest") if closed else ("free", "rest")
    if ends not in allowed:
        raise ValueError(f"ends must be one of {allowed} for a {'closed' if closed else 'open'} path, got {ends!r}")
    return ends


def _check_times(times, n_expected):
    T = np.array(times, float).ravel()
    if T.size != n_expected:
        raise ValueError(f"{n_expected} prescribed times are required, got {T.size}")
    if not np.all(np.isfinite(T)) or np.any(np.diff(T) <= 0):
        raise ValueError("the prescribed times must be finite and strictly increasing")
    return T


class Trajectory:
    """A path that is traversed with the closed-form time-law.

    Subclasses provide the geometry.  They set ``times``, ``dim``, ``law``,
    ``closed``, ``ends`` and ``max_order`` and implement ``_geometry``,
    ``_derivative_bounds``, ``enclosure`` and ``with_times``.
    """

    # ------------------------------------------------------------------ basic data
    @property
    def n_segments(self):
        return self.law.N

    @property
    def durations(self):
        """Durations h_k of the segments."""
        return self.law.h

    @property
    def periodic(self):
        return self.law.periodic

    @property
    def knots(self):
        """Knots s_k of the global parameter in which the path is C^1 (C^2 for Yuksel's spline)."""
        return self.law.s

    @property
    def mean_rates(self):
        """Mean parameter rates mu_k = (s_{k+1} - s_k) / h_k."""
        return self.law.mu

    # ------------------------------------------------------------------ evaluation
    def _locate(self, t):
        T = self.times
        if self.periodic:
            t = T[0] + np.mod(t - T[0], T[-1] - T[0])
        else:
            tol = 1e-12 * max(1.0, abs(T[0]), abs(T[-1]))
            if np.any(t < T[0] - tol) or np.any(t > T[-1] + tol):
                raise ValueError(f"t must lie in [{T[0]}, {T[-1]}]")
        k = np.clip(np.searchsorted(T, t, side="right") - 1, 0, self.law.N - 1)
        y = np.clip((t - T[k]) / self.law.h[k], 0.0, 1.0)
        return k, y

    def _eval_segment(self, k, y, order):
        """Position and time derivatives on segment k at local times y (array)."""
        h = self.law.h[k]
        X = self.law.xi(k, y, order)
        G = self._geometry(k, X[0], order)
        out = [G[0]]
        if order >= 1:
            out.append(G[1] * X[1][:, None] / h)
        if order >= 2:
            out.append((G[2] * (X[1] ** 2)[:, None] + G[1] * X[2][:, None]) / h**2)
        if order >= 3:
            out.append((G[3] * (X[1] ** 3)[:, None] + 3.0 * G[2] * (X[1] * X[2])[:, None]
                        + G[1] * X[3][:, None]) / h**3)
        return out

    def evaluate(self, t, order=2):
        """Position and time derivatives up to ``order`` at the times ``t``.

        Returns a tuple ``(position, velocity, ...)`` with ``order + 1`` arrays
        of shape ``(len(t), dim)``, or of shape ``(dim,)`` for a scalar ``t``.
        """
        if not 0 <= order <= self.max_order:
            raise ValueError(f"order must be between 0 and {self.max_order}")
        scalar = np.ndim(t) == 0
        t = np.atleast_1d(np.asarray(t, float)).ravel()
        k, y = self._locate(t)
        out = [np.empty((t.size, self.dim)) for _ in range(order + 1)]
        for kk in np.unique(k):
            m = k == kk
            res = self._eval_segment(int(kk), y[m], order)
            for o in range(order + 1):
                out[o][m] = res[o]
        if scalar:
            out = [o[0] for o in out]
        return tuple(out)

    def __call__(self, t, order=0):
        """The derivative of order ``order`` at the times ``t`` (0: position)."""
        return self.evaluate(t, order)[order]

    def position(self, t):
        return self.evaluate(t, 0)[0]

    def velocity(self, t):
        return self.evaluate(t, 1)[1]

    def acceleration(self, t):
        return self.evaluate(t, 2)[2]

    def jerk(self, t):
        return self.evaluate(t, 3)[3]

    def sample(self, num=200, order=2):
        """``num`` equally spaced times over the whole motion and the trajectory there.

        Returns ``(t, position, velocity, ...)``.
        """
        t = np.linspace(self.times[0], self.times[-1], num)
        return (t,) + self.evaluate(t, order)

    def parameter(self, t, order=2):
        """Global parameter s(t) and its time derivatives up to ``order``.

        Returns a tuple of arrays.  For a periodic trajectory s is reported
        within one traversal.
        """
        if not 0 <= order <= 3:
            raise ValueError("order must be between 0 and 3")
        scalar = np.ndim(t) == 0
        t = np.atleast_1d(np.asarray(t, float)).ravel()
        k, y = self._locate(t)
        out = [np.empty(t.size) for _ in range(order + 1)]
        law = self.law
        for kk in np.unique(k):
            m = k == kk
            X = law.xi(int(kk), y[m], order)
            out[0][m] = law.s[kk] + law.w[kk] * X[0]
            for o in range(1, order + 1):
                out[o][m] = law.w[kk] * X[o] / law.h[kk] ** o
        if scalar:
            out = [o[0] for o in out]
        return tuple(out)

    # ------------------------------------------------------------------ joints
    def via_velocities(self):
        """Velocity at every prescribed time (closed form, no sampling)."""
        return self.evaluate(self.times, 1)[1]

    def via_accelerations(self):
        """Acceleration at every prescribed time (closed form, no sampling)."""
        return self.evaluate(self.times, 2)[2]

    def joint_jumps(self, order=None):
        """Norm of the difference between the left and the right limit at the joints.

        The one-sided limits are exact (no finite differences).  Returns a dict
        with the keys ``position``, ``velocity``, ``acceleration`` (and ``jerk``
        if available); each value is an array with one entry per joint at which
        two segments meet.  For a C^2 trajectory the first three are zero up to
        rounding; the jerk is bounded but jumps.
        """
        order = self.max_order if order is None else order
        N = self.law.N
        joints = range(0, N) if self.periodic else range(1, N)
        zero, one = np.array([0.0]), np.array([1.0])
        rows = []
        for k in joints:
            left = self._eval_segment((k - 1) % N, one, order)
            right = self._eval_segment(k, zero, order)
            rows.append([float(np.linalg.norm(right[o] - left[o])) for o in range(order + 1)])
        rows = np.array(rows).reshape(len(rows), order + 1)
        return {_NAMES[o]: rows[:, o] for o in range(order + 1)}

    # ------------------------------------------------------------------ bounds
    def rate_bounds(self):
        """Bounds on the normalized time-law of every segment (:class:`RateBounds`).

        ``lower[k] <= xi'`` shows that the motion never goes backwards, and
        ``xi' <= upper[k] <= 1.93`` on every segment that blends two laws.
        """
        return self.law.rate_bounds()

    def kinematic_bounds(self, per_axis=False):
        """Upper bounds on speed, acceleration and jerk of every segment.

        Evaluated in closed form with O(1) operations per segment
        (:class:`KinematicBounds`).  By default the bounds are on the Euclidean
        norms of velocity, acceleration and jerk, and each field has one entry
        per segment.  With ``per_axis=True`` the bounds are on the absolute
        value of every coordinate separately (for a trajectory in joint space:
        on every joint), and each field has the shape ``(n_segments, dim)``.
        """
        rb = self.law.rate_bounds()
        N = self.law.N
        axes = range(self.dim) if per_axis else (None,)
        v, a, j = (np.empty((N, len(axes))) for _ in range(3))
        for k in range(N):
            h = self.law.h[k]
            X1, X2, X3 = rb.upper[k], rb.second[k], rb.third[k]
            for i, axis in enumerate(axes):
                V, W, U = self._derivative_bounds(k, axis)
                v[k, i] = V * X1 / h
                a[k, i] = (W * X1**2 + V * X2) / h**2
                j[k, i] = (U * X1**3 + 3.0 * W * X1 * X2 + V * X3) / h**3
        if not per_axis:
            v, a, j = v[:, 0], a[:, 0], j[:, 0]
        return KinematicBounds(v, a, j)

    def time_scale_for(self, v_max=None, a_max=None, j_max=None):
        """Factor c such that ``scaled(c)`` respects the given limits.

        The factor is computed from the kinematic bounds, so the limits are
        guaranteed.  It is sufficient, not the smallest possible factor; it is
        larger than 1 if the motion has to be slowed down and smaller than 1 if
        it may be sped up.  Limits that are ``None`` are ignored.

        A scalar limit applies to the Euclidean norm.  A limit given as a
        sequence with one value per coordinate applies to every coordinate
        separately (for example joint speed and acceleration limits); if any
        limit is given in this form, scalar limits are applied to every
        coordinate as well.
        """
        limits = [None if x is None else np.asarray(x, float) for x in (v_max, a_max, j_max)]
        if all(x is None for x in limits):
            raise ValueError("give at least one of v_max, a_max, j_max")
        per_axis = any(x is not None and x.ndim > 0 for x in limits)
        kb = self.kinematic_bounds(per_axis=per_axis)
        c = 0.0
        for bound, limit, power in zip((kb.speed, kb.acceleration, kb.jerk), limits, (1.0, 2.0, 3.0)):
            if limit is None:
                continue
            if per_axis:
                limit = np.broadcast_to(limit, (self.dim,))
            if np.any(limit <= 0):
                raise ValueError("limits must be positive")
            c = max(c, float(np.max(np.max(bound, axis=0) / limit)) ** (1.0 / power))
        return c

    def scaled(self, c):
        """The same motion with every duration multiplied by ``c`` (start time kept).

        Speed, acceleration and jerk are divided by c, c^2 and c^3.
        """
        if c <= 0:
            raise ValueError("c must be positive")
        T = self.times
        return self.with_times(T[0] + c * (T - T[0]))

    # ------------------------------------------------------------------ to be provided by subclasses
    def with_times(self, times):
        """The same path with other prescribed times."""
        raise NotImplementedError

    def enclosure(self, k):
        """Points whose convex hull contains segment k of the trajectory for every choice of the times."""
        raise NotImplementedError

    def _geometry(self, k, xi, order):
        raise NotImplementedError

    def _derivative_bounds(self, k, axis=None):
        raise NotImplementedError
