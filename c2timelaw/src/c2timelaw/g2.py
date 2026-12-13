"""Timed trajectory on an arbitrary curvature-continuous (G^2) path."""
import warnings
from collections import namedtuple

import numpy as np

from .timelaw import TimeLaw
from .trajectory import Trajectory, _check_ends, _check_times

__all__ = ["G2Trajectory", "joint_data", "JointData"]

JointData = namedtuple("JointData", "beta1 beta2 position tangent curvature")
JointData.__doc__ = """Data of the joints of a path.

Arrays with one entry per joint (N + 1 entries; for an open path the entries 0
and N are 1, 0 and zero residuals).  ``beta1``, ``beta2``: numbers of the
G^2 conditions.  ``position``, ``tangent``, ``curvature``: residuals that are
zero for a curvature-continuous joint (gap between the segment ends, difference
of the unit tangents, difference of the curvature vectors)."""


def joint_data(segments, closed=False):
    """beta1, beta2 and the continuity residuals at the joints of a path (:class:`JointData`)."""
    N = len(segments)
    b1, b2 = np.ones(N + 1), np.zeros(N + 1)
    res = np.zeros((3, N + 1))
    zero, one = np.array([0.0]), np.array([1.0])
    for k in (range(0, N) if closed else range(1, N)):
        pL, dL, ddL = (np.asarray(segments[(k - 1) % N](one, o), float).reshape(-1) for o in (0, 1, 2))
        pR, dR, ddR = (np.asarray(segments[k](zero, o), float).reshape(-1) for o in (0, 1, 2))
        nL, nR = np.linalg.norm(dL), np.linalg.norm(dR)
        if nL == 0 or nR == 0:
            raise ValueError(f"the first derivative vanishes at joint {k}")
        b1[k] = nR / nL
        b2[k] = np.dot(ddR - b1[k] ** 2 * ddL, dL) / nL**2
        curv = lambda d, dd: (dd - np.dot(dd, d) / np.dot(d, d) * d) / np.dot(d, d)
        res[:, k] = (np.linalg.norm(pR - pL), np.linalg.norm(dR / nR - dL / nL),
                     np.linalg.norm(curv(dR, ddR) - curv(dL, ddL)))
    if closed:
        b1[N], b2[N], res[:, N] = b1[0], b2[0], res[:, 0]
    return JointData(b1, b2, res[0], res[1], res[2])


class G2Trajectory(Trajectory):
    """C^2 trajectory along a curvature-continuous path with prescribed joint times.

    The path is a list of segments; consecutive segments must join with a
    continuous tangent direction and a continuous curvature (G^2), but their
    parameterizations may be unrelated.  The trajectory reaches the joint
    between segment k-1 and segment k at ``times[k]``, has continuous velocity
    and acceleration, and never moves backwards.  No arc length is needed: only
    the first and second derivatives of the segments at their ends are used.

    Parameters
    ----------
    segments : list
        N >= 2 segments, see :mod:`c2timelaw.paths` for the interface.
    times : array (N + 1,)
        Strictly increasing times of the joints (including start and end).
    theta : float or array
        Split in [0, 1] of the acceleration jump of the time-law at a joint
        (share produced after the joint).  One value for all joints, or one
        value per joint with two neighbours (N - 1 values for an open path,
        N for a closed one).  Every choice gives a C^2 monotone trajectory; the
        choice influences the peak acceleration.
    closed : bool
        The last segment ends where the first one starts, with a G^2 joint.
    ends : {"free", "rest", "periodic"}
        As for :class:`c2timelaw.YukselTrajectory`.
    check : {"warn", "raise", "ignore"}
        What to do if a joint is not curvature-continuous within ``tol``.  At
        such a joint the acceleration necessarily jumps.
    tol : float
        Relative tolerance of the continuity check.
    """

    def __init__(self, segments, times, theta=0.5, closed=False, ends=None, check="warn", tol=1e-6):
        segments = list(segments)
        N = len(segments)
        if N < 2:
            raise ValueError("at least two segments are required")
        if check not in ("warn", "raise", "ignore"):
            raise ValueError("check must be 'warn', 'raise' or 'ignore'")
        self.segments = segments
        self.closed = bool(closed)
        self.ends = _check_ends(self.closed, ends)
        self.times = _check_times(times, N + 1)
        self.max_order = int(min(getattr(s, "max_order", 3) for s in segments))
        if self.max_order < 2:
            raise ValueError("the segments must provide derivatives up to order 2")
        z = np.array([0.0])
        self.dim = np.asarray(segments[0](z, 0)).reshape(1, -1).shape[1]

        jd = joint_data(segments, self.closed)
        self.joints = jd
        if check != "ignore":
            ends_ = [np.asarray(s(np.array([0.0, 1.0]), 0), float) for s in segments]
            scale = max(float(np.mean([np.linalg.norm(e[1] - e[0]) for e in ends_])), 1e-300)
            bad = (jd.position > tol * scale) | (jd.tangent > tol) | (jd.curvature * scale > tol)
            if np.any(bad):
                msg = (f"the path is not curvature-continuous at joint(s) {np.flatnonzero(bad[:N]).tolist()}: "
                       f"largest gap {jd.position.max():.2e}, tangent difference {jd.tangent.max():.2e}, "
                       f"curvature difference {jd.curvature.max():.2e}; the trajectory is not C^2 there")
                if check == "raise":
                    raise ValueError(msg)
                warnings.warn(msg, stacklevel=2)

        # splits: one per joint with two neighbouring segments
        self._theta_input = theta
        th = np.full(N + 1, 0.5)
        idx = np.arange(0, N) if self.closed else np.arange(1, N)
        tv = np.asarray(theta, float)
        if tv.ndim == 0:
            th[:] = float(tv)
        elif tv.size == idx.size:
            th[idx] = tv.ravel()
        else:
            raise ValueError(f"theta must be a number or have {idx.size} entries")
        if self.closed:
            th[N] = th[0]
        self.theta = th
        self.law = TimeLaw(np.diff(self.times), jd.beta1, jd.beta2, th, periodic=self.ends == "periodic",
                           rest=self.ends == "rest")

    # ------------------------------------------------------------------ geometry
    def _geometry(self, k, xi, order):
        seg = self.segments[k]
        return [np.asarray(seg(xi, o), float).reshape(xi.size, self.dim) for o in range(order + 1)]

    def enclosure(self, k):
        """Points whose convex hull contains segment k (for Bezier segments: the control points).

        The trajectory lies on segment k of the path during [T_k, T_{k+1}], for
        every choice of the times and of the splits.
        """
        seg = self.segments[k]
        if not hasattr(seg, "hull_points"):
            raise ValueError("segment %d does not provide hull_points()" % k)
        return np.asarray(seg.hull_points(), float)

    def _derivative_bounds(self, k, axis=None):
        seg = self.segments[k]
        if not hasattr(seg, "derivative_bounds"):
            raise ValueError("segment %d does not provide derivative_bounds(); the kinematic bounds need "
                             "upper bounds on its first three derivatives" % k)
        return seg.derivative_bounds() if axis is None else seg.derivative_bounds(axis=axis)

    def with_times(self, times):
        return G2Trajectory(self.segments, times, theta=self._theta_input, closed=self.closed,
                            ends=self.ends, check="ignore")

    def __repr__(self):
        return (f"G2Trajectory({self.law.N} segments in R^{self.dim}, "
                f"{'closed' if self.closed else 'open'}, ends={self.ends!r}, "
                f"t in [{self.times[0]:g}, {self.times[-1]:g}])")
