"""c2timelaw: closed-form C^2 monotone time-laws for paths with prescribed via-point times.

    YukselTrajectory   via-points + times  -> C^2 trajectory on Yuksel's C^2 interpolating spline
    G2Trajectory       G^2 path  + times   -> C^2 trajectory on any curvature-continuous path

Both classes share the interface of :class:`Trajectory`: evaluation with exact
derivatives, proved bounds on the parameter rate, on speed, acceleration and
jerk, a timing-independent enclosure, and uniform time scaling.
"""
from . import kernels
from .g2 import G2Trajectory, JointData, joint_data
from .paths import BezierSegment, FunctionSegment, beta_spline
from .timelaw import RateBounds, TimeLaw
from .trajectory import KinematicBounds, Trajectory
from .yuksel import YukselTrajectory, curvature_max_parameter

__version__ = "0.1.0"

__all__ = [
    "YukselTrajectory", "G2Trajectory", "Trajectory", "TimeLaw",
    "BezierSegment", "FunctionSegment", "beta_spline", "joint_data", "JointData",
    "RateBounds", "KinematicBounds", "curvature_max_parameter", "kernels",
]
