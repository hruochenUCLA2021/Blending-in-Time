"""Via-points with prescribed times -> C^2 trajectory (running example of the paper).

Run:  python3 examples/quickstart.py
Writes examples/output/quickstart.png if matplotlib is installed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from c2timelaw import YukselTrajectory  # noqa: E402

points = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3], [-2, -3], [-3, -4], [-1, -4]], float)
times = np.array([-0.5, 1.0, 2.5, 4.0, 4.5, 6.0, 7.5])

traj = YukselTrajectory(points, times)                  # ends="rest" starts and ends at standstill
print(traj)

# 1. the via-points are reached at the prescribed times
print("largest distance to a via-point at its time:", np.abs(traj.position(times) - points).max())

# 2. position, velocity, acceleration and jerk at any time (exact derivatives)
pos, vel, acc, jerk = traj.evaluate(2.0, order=3)
print("at t = 2.0: position", pos, "velocity", vel)

# 3. velocity and acceleration are continuous at the via-points; only the jerk jumps
for name, jump in traj.joint_jumps().items():
    print(f"largest jump of the {name} at a via-point: {jump.max():.2e}")

# 4. the motion never goes backwards, and the rate is bounded
rb = traj.rate_bounds()
print("parameter rate / mean rate lies between", rb.lower.round(3), "and", rb.upper.round(3))

# 5. bounds on speed, acceleration and jerk, known before the trajectory is sampled
kb = traj.kinematic_bounds()
t, pos, vel, acc = traj.sample(4001)
print(f"peak speed {np.linalg.norm(vel, axis=1).max():.3f}  <=  bound {kb.speed.max():.3f}")
print(f"peak acceleration {np.linalg.norm(acc, axis=1).max():.3f}  <=  bound {kb.acceleration.max():.3f}")

# 6. slow the motion down uniformly so that given limits are guaranteed
c = traj.time_scale_for(v_max=1.0, a_max=1.0)
safe = traj.scaled(c)
_, _, v2, a2 = safe.sample(4001)
print(f"time scale factor {c:.3f}: peak speed {np.linalg.norm(v2, axis=1).max():.3f}, "
      f"peak acceleration {np.linalg.norm(a2, axis=1).max():.3f} (limits 1.0, 1.0)")

# 7. the same via-points as a closed path that is traversed periodically
loop = YukselTrajectory(points, [0, 1.0, 1.3, 3.0, 3.4, 5.0, 6.0, 6.5], closed=True)
print(loop, "-> position after 10 periods equals the first via-point:",
      np.allclose(loop.position(10 * 6.5), points[0]))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)

BLUE, INK, GREY = "#257de0", "#191919", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "axes.axisbelow": True})
fig = plt.figure(figsize=(9.0, 4.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], hspace=0.3, wspace=0.25)
ax = fig.add_subplot(gs[:, 0])


def hull_2d(pts):
    """Corners of the convex hull of planar points, in counter-clockwise order (monotone chain)."""
    pts = sorted(map(tuple, pts))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for seq, out in ((pts, lower), (pts[::-1], upper)):
        for p in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
    return np.array(lower[:-1] + upper[:-1])


for k in range(traj.n_segments):                         # regions that contain the motion for every timing
    q = hull_2d(traj.enclosure(k))
    ax.fill(q[:, 0], q[:, 1], color=BLUE, alpha=0.10, lw=0)
ax.plot(pos[:, 0], pos[:, 1], color=BLUE, lw=1.8)
ax.plot(points[:, 0], points[:, 1], "o", ms=5, mfc="white", mec=INK)
offsets = [(6, 6), (6, 6), (8, 4), (8, -12), (-8, 8), (-30, 8), (8, 6)]
for p, T, off in zip(points, times, offsets):
    ax.annotate(f"t = {T:g}", p, xytext=off, textcoords="offset points", fontsize=8, color=GREY)
ax.set_aspect("equal")
ax.set_xlim(-3.7, 1.9)
ax.set_title("Path, via-points and enclosures", loc="left", fontsize=9)
for row, (values, bound, label) in enumerate(((vel, kb.speed, "speed"), (acc, kb.acceleration, "acceleration"))):
    a = fig.add_subplot(gs[row, 1])
    a.plot(t, np.linalg.norm(values, axis=1), color=BLUE, lw=1.6, label=label)
    a.step(times, np.append(bound, bound[-1]), where="post", color=GREY, lw=1.0, ls=(0, (4, 2)), label="closed-form bound")
    for T in times:
        a.axvline(T, color="#d0d0d0", lw=0.6, zorder=0)
    a.set_title(f"{label.capitalize()} and its bound per segment", loc="left", fontsize=9)
    a.legend(frameon=False, fontsize=8, loc="upper left")
a.set_xlabel("time")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "quickstart.png"), dpi=160, bbox_inches="tight")
print("figure written to", os.path.join(out, "quickstart.png"))
