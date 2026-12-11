"""A curvature-continuous (G^2) path with prescribed joint times -> C^2 trajectory, without arc length.

Run:  python3 examples/g2_path.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from c2timelaw import BezierSegment, FunctionSegment, G2Trajectory, beta_spline  # noqa: E402

# ---- 1. a cubic Beta-spline: curvature-continuous, but not C^2 in its own parameter ----------------
polygon = np.array([[0, 0], [1, 2.2], [3, 2.6], [4.2, 0.6], [6, 0.2], [7, 2.4], [9, 3.0], [10, 1.0]], float)
segments = beta_spline(polygon, beta1=1.6, beta2=8.0)   # a list of five cubic Bezier segments
times = [0.0, 0.8, 1.6, 3.2, 5.0, 8.0]                  # one time per joint, including start and end

traj = G2Trajectory(segments, times)
print(traj)
print("joint data beta1:", traj.joints.beta1[1:-1].round(3), " beta2:", traj.joints.beta2[1:-1].round(3))
for name, jump in traj.joint_jumps().items():
    print(f"largest jump of the {name} at a joint: {jump.max():.2e}")
rb = traj.rate_bounds()
print("parameter rate / mean rate lies between", rb.lower.round(3), "and", rb.upper.round(3))
kb = traj.kinematic_bounds()
t, pos, vel, acc = traj.sample(4001)
print(f"peak speed {np.linalg.norm(vel, axis=1).max():.3f} <= bound {kb.speed.max():.3f};  "
      f"peak acceleration {np.linalg.norm(acc, axis=1).max():.3f} <= bound {kb.acceleration.max():.3f}")

# the split theta is free: every value gives a C^2 monotone trajectory, with a different peak acceleration
for theta in (0.0, 0.5, 1.0):
    a = G2Trajectory(segments, times, theta=theta).sample(4001)[3]
    print(f"theta = {theta}: peak acceleration {np.linalg.norm(a, axis=1).max():.3f}")

# ---- 2. your own segments: any callable seg(v, order), or the helper classes --------------------
# a quarter circle followed by a quintic Bezier segment that continues it with the same tangent and curvature
arc = FunctionSegment(
    f=lambda v: np.stack([np.cos(np.pi / 2 * v), np.sin(np.pi / 2 * v)], axis=1),
    df=lambda v: np.pi / 2 * np.stack([-np.sin(np.pi / 2 * v), np.cos(np.pi / 2 * v)], axis=1),
    d2f=lambda v: -(np.pi / 2) ** 2 * np.stack([np.cos(np.pi / 2 * v), np.sin(np.pi / 2 * v)], axis=1),
)
# quintic Bezier from (0, 1): first derivative (-L, 0); second derivative (0, -L^2) gives curvature 1, as on the circle
L = 3.0
b0 = np.array([0.0, 1.0])
b1 = b0 + np.array([-L, 0.0]) / 5
b2 = 2 * b1 - b0 + np.array([0.0, -L**2]) / 20
quintic = BezierSegment([b0, b1, b2, [-2.0, 0.2], [-2.6, 0.0], [-3.2, 0.0]])
mixed = G2Trajectory([arc, quintic], [0.0, 1.0, 3.0], ends="rest")
print(mixed, "| curvature residual at the joint:", f"{mixed.joints.curvature[1]:.1e}",
      "| acceleration jump:", f"{mixed.joint_jumps()['acceleration'].max():.1e}",
      "| speed at start and end:", np.linalg.norm(mixed.velocity([0.0, 3.0]), axis=1))
