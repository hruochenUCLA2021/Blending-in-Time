"""Bounds per coordinate (for example per joint of a robot): the kinematic bounds hold for every seminorm."""
import numpy as np
import pytest

from c2timelaw import FunctionSegment, G2Trajectory, YukselTrajectory, beta_spline
from conftest import random_points, random_times

Y = np.linspace(0.0, 1.0, 201)


def axis_peaks(tr, k):
    out = tr._eval_segment(k, Y, 3)
    return [np.abs(out[o]).max(axis=0) for o in (1, 2, 3)]


def check(tr):
    kb, kn = tr.kinematic_bounds(per_axis=True), tr.kinematic_bounds()
    assert kb.speed.shape == (tr.n_segments, tr.dim)
    for k in range(tr.n_segments):
        peaks = axis_peaks(tr, k)
        for peak, bound, norm_bound in zip(peaks, (kb.speed[k], kb.acceleration[k], kb.jerk[k]),
                                           (kn.speed[k], kn.acceleration[k], kn.jerk[k])):
            assert np.all(peak <= bound * (1 + 1e-9) + 1e-12)
            assert np.all(bound <= norm_bound * (1 + 1e-12) + 1e-12)       # a coordinate is never larger than the norm


@pytest.mark.parametrize("closed,ends", [(False, "free"), (False, "rest"), (True, "periodic"), (True, "rest")])
def test_per_axis_bounds_on_random_via_points(closed, ends):
    rng = np.random.default_rng(7)
    done = 0
    for _ in range(150):
        dim = int(rng.integers(2, 8))
        pts = random_points(rng, int(rng.integers(3, 9)), dim)
        n_seg = len(pts) if closed else len(pts) - 1
        try:
            tr = YukselTrajectory(pts, random_times(rng, n_seg), closed=closed, ends=ends)
        except ValueError:
            continue
        check(tr)
        done += 1
    assert done > 100


@pytest.mark.parametrize("ends", ["free", "rest", "periodic"])
def test_per_axis_bounds_on_random_beta_splines(ends):
    rng = np.random.default_rng(8)
    closed = ends == "periodic"
    for _ in range(80):
        dim = int(rng.integers(2, 5))
        npts = int(rng.integers(5, 10))
        poly = np.cumsum(rng.normal(size=(npts, dim)) * np.exp(rng.uniform(-1, 1, (npts, 1))), axis=0)
        segs = beta_spline(poly, float(np.exp(rng.uniform(np.log(0.4), np.log(2.5)))), float(rng.uniform(-1.5, 20)), closed=closed)
        tr = G2Trajectory(segs, random_times(rng, len(segs)), theta=float(rng.random()), closed=closed, ends=ends, check="raise")
        check(tr)


def test_time_scaling_for_limits_per_joint():
    rng = np.random.default_rng(9)
    for _ in range(40):
        dim = 7
        pts = random_points(rng, 7, dim)
        tr = YukselTrajectory(pts, random_times(rng, 6), ends="rest")
        v_max = rng.uniform(0.5, 2.0, dim)
        a_max = rng.uniform(1.0, 5.0, dim)
        c = tr.time_scale_for(v_max=v_max, a_max=a_max)
        safe = tr.scaled(c)
        kb = safe.kinematic_bounds(per_axis=True)
        assert np.all(kb.speed.max(axis=0) <= v_max * (1 + 1e-9))
        assert np.all(kb.acceleration.max(axis=0) <= a_max * (1 + 1e-9))
        # at least one limit is active in the bound, so the factor is the smallest one the bounds allow
        assert max((kb.speed.max(axis=0) / v_max).max(), (kb.acceleration.max(axis=0) / a_max).max()) > 1 - 1e-9
        _, vel, acc = safe.sample(2000, order=2)[1:]
        assert np.all(np.abs(vel).max(axis=0) <= v_max) and np.all(np.abs(acc).max(axis=0) <= a_max)
        # a scalar limit together with a per-joint limit is applied to every joint
        c2 = tr.time_scale_for(v_max=1.0, a_max=a_max)
        assert np.all(tr.scaled(c2).kinematic_bounds(per_axis=True).speed <= 1.0 + 1e-9)


def test_function_segment_needs_bounds_per_coordinate():
    f = lambda v: np.stack([v, v**2], axis=1)
    df = lambda v: np.stack([np.ones_like(v), 2 * v], axis=1)
    d2f = lambda v: np.stack([np.zeros_like(v), 2 * np.ones_like(v)], axis=1)
    d3f = lambda v: np.zeros((v.size, 2))
    g = lambda v: np.stack([1 + v, 1 + 2 * v], axis=1)                    # joins f with the same tangent direction
    dg = lambda v: np.stack([np.ones_like(v), 2 * np.ones_like(v)], axis=1)
    zero = lambda v: np.zeros((v.size, 2))
    scalar = [FunctionSegment(f, df, d2f, d3f, bounds=(3.0, 2.0, 0.0)), FunctionSegment(g, dg, zero, zero, bounds=(3.0, 0.0, 0.0))]
    tr = G2Trajectory(scalar, [0.0, 1.0, 2.0], check="ignore")
    tr.kinematic_bounds()
    with pytest.raises(ValueError):
        tr.kinematic_bounds(per_axis=True)
    vector = [FunctionSegment(f, df, d2f, d3f, bounds=([1.0, 2.0], [0.0, 2.0], [0.0, 0.0])),
              FunctionSegment(g, dg, zero, zero, bounds=([1.0, 2.0], [0.0, 0.0], [0.0, 0.0]))]
    tr = G2Trajectory(vector, [0.0, 1.0, 2.0], check="ignore")
    check(tr)
