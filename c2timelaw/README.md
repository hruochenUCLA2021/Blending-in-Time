# c2timelaw

A small Python toolbox for the method of the paper

> R. Hou and D. Hong, *Blending in Time: A Closed-Form Monotone C² Time-Law
> for Interpolating Splines and Curvature-Continuous Paths with Prescribed
> Via-Point Times*.

You give via-points and the time at which each one must be reached. The
toolbox returns a trajectory that

- reaches every via-point exactly at its prescribed time,
- has continuous velocity and acceleration (it is C² in time),
- never moves backwards along the path, for any choice of the times,
- is evaluated from an explicit formula: no linear system, no optimization,
  no numerical integration.

It also returns, in closed form, bounds on speed, acceleration and jerk, and a
region that contains the motion whatever times are prescribed.

The only dependency is NumPy. Matplotlib is used by one example, and SciPy by
the tests.

## Installation

From the root of the repository:

```bash
pip install -e ./c2timelaw      # or add c2timelaw/src to PYTHONPATH
```

## Via-points with prescribed times

```python
import numpy as np
from c2timelaw import YukselTrajectory

points = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3], [-2, -3], [-3, -4], [-1, -4]], float)
times  = [-0.5, 1.0, 2.5, 4.0, 4.5, 6.0, 7.5]

traj = YukselTrajectory(points, times)

traj.position(2.0)                       # array of shape (2,)
pos, vel, acc, jerk = traj.evaluate(np.linspace(-0.5, 7.5, 1000), order=3)
```

The path is Yuksel's C² interpolating spline with quadratic Bézier
interpolation functions. The via-points may have any dimension, so the same
call works for planar paths, spatial paths and joint-space configurations.

### End conditions and closed paths

| Call | Motion |
|---|---|
| `YukselTrajectory(points, times)` | Open path. Starts and ends with a non-zero velocity. |
| `YukselTrajectory(points, times, ends="rest")` | Open path. Starts and ends with zero velocity and zero acceleration. |
| `YukselTrajectory(points, times, closed=True)` | Closed path, traversed periodically. C² everywhere, and it can be evaluated at any time. |
| `YukselTrajectory(points, times, closed=True, ends="rest")` | Closed path, one lap that starts and ends at rest at the first via-point. |

For a closed path, give one more time than there are via-points. The last time
is the moment at which the motion is back at the first via-point.

## Curvature-continuous paths

If you already have a path, and it is curvature-continuous (G²), use
`G2Trajectory`. The segments do not need a common parameterization and no arc
length is computed. Only the first and second derivatives of the segments at
their ends are used.

```python
from c2timelaw import G2Trajectory, beta_spline

segments = beta_spline(control_polygon, beta1=1.6, beta2=8.0)   # a list of cubic Bezier segments
traj = G2Trajectory(segments, times)        # one time per joint, including start and end
```

A segment is any callable `seg(v, order)` that returns the derivative of order
`order` at the local parameters `v` in [0, 1] as an array of shape
`(len(v), dim)`. Two helper classes are provided:

- `BezierSegment(control_points)` for a Bézier curve of any degree,
- `FunctionSegment(f, df, d2f, d3f=None, bounds=None)` for a segment given by
  functions.

`G2Trajectory` checks the joints when it is created. If a joint is not
curvature-continuous it warns, because the acceleration then necessarily jumps
at that joint. The argument `theta` (default 0.5) is the split of the paper.
Every value in [0, 1] gives a C² monotone trajectory; the value changes the
peak acceleration.

## What a trajectory offers

Both classes have the same interface.

| Method | Result |
|---|---|
| `evaluate(t, order)` | Position and exact time derivatives up to `order` (at most 3). |
| `position(t)`, `velocity(t)`, `acceleration(t)`, `jerk(t)` | One derivative. `traj(t, order)` does the same. |
| `sample(num, order)` | Equally spaced times and the trajectory there. |
| `parameter(t, order)` | The global path parameter s(t) and its time derivatives. |
| `via_velocities()`, `via_accelerations()` | Velocity and acceleration at the prescribed times, without sampling. |
| `joint_jumps()` | Difference between the left and right limits at every joint. Useful to confirm C² continuity on your own data. |
| `rate_bounds()` | Proved lower and upper bounds on the parameter rate (relative to the mean rate of the segment) and on its next two derivatives. |
| `kinematic_bounds()` | Proved upper bounds on speed, acceleration and jerk for every segment. With `per_axis=True` the bounds are given for every coordinate separately, for example for every joint of a robot. |
| `time_scale_for(v_max, a_max, j_max)` | A factor that slows the motion down uniformly so that the given limits are guaranteed. A limit can be one number (for the norm) or one value per coordinate (for example per joint). |
| `scaled(c)` | The same motion with all durations multiplied by `c`. |
| `with_times(times)` | The same path with other prescribed times. |
| `enclosure(k)` | Points whose convex hull contains segment `k` of the motion for every choice of the times. |

## Where the results of the paper are implemented

| Result in the paper | Code |
|---|---|
| Yuksel's spline, curvature-maximum parameter, global parameter and knots | `YukselTrajectory`, `curvature_max_parameter`, `.knots`, `.mean_rates` |
| Three-point laws, blend in time, normal form of the time-law | `TimeLaw.xi`, `.mismatch_left`, `.mismatch_right` |
| Timed interpolation and C² continuity | `evaluate`, `joint_jumps` |
| Monotonicity and rate bounds (below 1.93 times the mean rate on interior segments, below 3 times on the first and the last segment) | `rate_bounds` |
| Via-point velocity and acceleration | `via_velocities`, `via_accelerations` |
| Enclosure | `enclosure` |
| Segment in closed form; speed, acceleration and jerk bounds | `YukselTrajectory.path`, `kinematic_bounds` |
| Uniform time scaling | `scaled`, `time_scale_for` |
| Bounds per coordinate and per joint | `kinematic_bounds(per_axis=True)`, `time_scale_for` with one limit per joint, `enclosure` |
| Rest-to-rest ends and the bounds on the two modified segments | `ends="rest"`, `rate_bounds`, `kinematic_bounds` |
| Closed curves | `closed=True` |
| G² joint data β₁, β₂ | `joint_data`, `G2Trajectory.joints` |
| Generalized three-point law, splits, reduced rate at a joint | `TimeLaw`, argument `theta` |
| Generalized law: continuity, monotonicity, upper rate bounds, joint velocity and acceleration, kinematic bounds | `G2Trajectory` with the methods above |
| Kernels and constants (κ, ε, γ) | `c2timelaw.kernels`, `kernels.compute_constants()` |

## Tests

```bash
cd c2timelaw
python3 -m pytest
```

The tests check every statement above numerically on the examples of the paper
and on random problems: interpolation at the prescribed times, continuity of
velocity and acceleration, monotonicity, all rate and kinematic bounds, the
enclosure, the closed forms at the via-points and time scaling. Two groups of
tests compare the toolbox with other code and are skipped automatically if
that code is not next to the toolbox:

- `reference_code/line_interpolation/C2_interpolation_spline_v3_good_job_version_v2_old.py`,
  the original implementation of the method (open and closed paths);
- `paper_experiments/`, the scripts that produced the numbers of the paper.

## Scope

- **Interpolation functions.** `YukselTrajectory` uses quadratic Bézier
  interpolation functions. Yuksel's circular, elliptical and hybrid
  interpolation functions are not included. A spline built with them can be
  timed by passing its segments to `G2Trajectory`.
- **Comparison methods.** The cubic-spline and PCHIP time-laws that the paper
  compares against are in `paper_experiments/baselines.py`, not in the toolbox.
- **Two options that the paper does not state.** Everything else in the
  toolbox implements a result of the paper. These two options are
  combinations of results of the paper. The paper contains no theorem for
  them, so they are supported by the tests of this toolbox and not by a
  published proof:
  1. *Rest-to-rest ends on a general G² path.* The paper states the
     rest-to-rest modification for Yuksel's spline only. The toolbox applies
     the same modification to the first and the last segment of a
     `G2Trajectory` (`ends="rest"`), together with the corresponding bounds.
  2. *One lap of a closed path.* The paper treats a closed curve as a periodic
     motion. The toolbox can also traverse a closed path once, with free ends
     (`closed=True, ends="free"`) or starting and ending at rest
     (`closed=True, ends="rest"`). With free ends this reproduces the
     closed-path mode of the original implementation.

## Examples

```bash
python3 examples/quickstart.py     # via-points and times; writes examples/output/quickstart.png
python3 examples/g2_path.py        # Beta-spline path and a path built from your own segments
```
