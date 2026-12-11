"""Shared test data.  The cross-checks against the paper's experiment scripts and against the
original reference implementation are skipped automatically when those folders are not present."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.abspath(os.path.join(HERE, "..", ".."))
EXPERIMENTS = os.path.join(WORKSPACE, "paper_experiments")
REFERENCE = os.path.join(WORKSPACE, "reference_code", "line_interpolation")
for path in (EXPERIMENTS, REFERENCE):
    if os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)

# running example of the paper
EX_POINTS = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3], [-2, -3], [-3, -4], [-1, -4]], float)
EX_TIMES = np.array([-0.5, 1.0, 2.5, 4.0, 4.5, 6.0, 7.5])
EX3_POINTS = np.array([[0, 0, 1], [1, 3, 2], [-1, 0, 3], [3, 1, 4], [4, 0, 1.1], [5, 1, 1.213], [6, 1.5, 2.213]], float)
EX3_TIMES = np.array([-1, 2, 5, 8, 10, 12, 15], float)
# control polygon of the Beta-spline examples of the paper
BETA_POLYGON = np.array([[0, 0], [1, 2.2], [3, 2.6], [4.2, 0.6], [6, 0.2], [7, 2.4], [9, 3.0], [10, 1.0]], float)
BETA_TIMES = np.array([0.0, 1.0, 1.5, 3.0, 3.6, 5.0])


def random_times(rng, n_segments, lo=0.1, hi=10.0):
    return np.concatenate([[0.0], np.cumsum(np.exp(rng.uniform(np.log(lo), np.log(hi), n_segments)))])


def random_points(rng, n, dim):
    return np.cumsum(rng.normal(size=(n, dim)) * np.exp(rng.uniform(-1.5, 1.5, (n, 1))), axis=0)


def in_hull(corners, Y, tol=1e-9):
    """True if all rows of Y lie in the convex hull of the corners; None if the hull is degenerate."""
    spatial = pytest.importorskip("scipy.spatial")
    try:
        hull = spatial.ConvexHull(corners)
    except Exception:
        return None
    scale = max(float(np.max(np.linalg.norm(corners - corners.mean(0), axis=1))), 1.0)
    return bool(np.all(hull.equations[:, :-1] @ Y.T + hull.equations[:, -1:] <= tol * scale))


def segment_peaks(traj, k, n=201, order=3):
    """Largest norms of velocity, acceleration (and jerk) on segment k, sampled inside the segment."""
    y = np.linspace(0.0, 1.0, n)
    out = traj._eval_segment(k, y, order)
    return [float(np.linalg.norm(out[o], axis=1).max()) for o in range(1, order + 1)], out[0]
