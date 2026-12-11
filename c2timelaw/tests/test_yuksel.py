import contextlib
import io

import numpy as np
import pytest

from c2timelaw import YukselTrajectory, kernels as K
from conftest import (EX3_POINTS, EX3_TIMES, EX_POINTS, EX_TIMES, in_hull, random_points,
                      random_times, segment_peaks)

STRESS_TIMES = np.array([0.0, 2.0, 2.4, 4.4, 4.8, 6.8, 7.2])          # alternating long and short durations
CLOSED_TIMES = np.array([0.0, 1.0, 1.3, 3.0, 3.4, 5.0, 6.0, 6.5])


def all_modes():
    return [dict(closed=False, ends="free"), dict(closed=False, ends="rest"),
            dict(closed=True, ends="periodic"), dict(closed=True, ends="free"), dict(closed=True, ends="rest")]


def make(points, rng, **mode):
    n_seg = len(points) if mode["closed"] else len(points) - 1
    return YukselTrajectory(points, random_times(rng, n_seg), **mode)


# ------------------------------------------------------------------ the running example of the paper
def test_running_example_table():
    tr = YukselTrajectory(EX_POINTS, EX_TIMES)
    assert np.allclose(tr.knots[:-1], [0, 0.5, 1.0, 1.9652, 2.4293, 3.0572], atol=5e-5)
    assert np.allclose(tr.mean_rates, [0.3333, 0.3333, 0.6435, 0.9281, 0.4186, 0.5047], atol=5e-5)
    assert np.allclose(tr.mismatch_left, [0, 0, 0.4820, 0.3066, 0, 0.1705], atol=5e-5)
    assert np.allclose(tr.mismatch_right, [0, 0, 0, 0.5489, 0, 0], atol=5e-5)


@pytest.mark.parametrize("points,times", [(EX_POINTS, EX_TIMES), (EX3_POINTS, EX3_TIMES), (EX_POINTS, STRESS_TIMES)])
def test_timed_interpolation_and_c2(points, times):
    tr = YukselTrajectory(points, times)
    assert np.abs(tr.position(times) - points).max() < 1e-13
    jumps = tr.joint_jumps()
    scale = np.abs(tr.sample(400, 2)[3]).max()
    assert jumps["position"].max() < 1e-13
    assert jumps["velocity"].max() < 1e-12 * scale
    assert jumps["acceleration"].max() < 1e-11 * scale
    assert jumps["jerk"].max() > 1e-3                   # the trajectory is C^2 but not C^3


def test_derivatives_match_finite_differences():
    tr = YukselTrajectory(EX_POINTS, EX_TIMES)
    t = np.linspace(EX_TIMES[0], EX_TIMES[-1], 2001)[1:-1]
    t = t[np.min(np.abs(t[:, None] - EX_TIMES[None, :]), axis=1) > 2e-3]
    e = 1e-4
    C = tr.evaluate(t, 3)
    for order, tol in ((1, 1e-5), (2, 1e-4), (3, 1e-2)):
        fd = (tr(t + e, order - 1) - tr(t - e, order - 1)) / (2 * e)
        assert np.abs(fd - C[order]).max() < tol
    s = tr.parameter(t, 3)
    assert np.abs((tr.parameter(t + e, 0)[0] - tr.parameter(t - e, 0)[0]) / (2 * e) - s[1]).max() < 1e-6


def test_scalar_and_array_evaluation():
    tr = YukselTrajectory(EX_POINTS, EX_TIMES)
    assert tr.position(1.0).shape == (2,) and np.allclose(tr.position(1.0), EX_POINTS[1])
    assert tr.velocity([1.0, 2.0]).shape == (2, 2)
    assert np.allclose(tr(2.0, 2), tr.acceleration(2.0))
    t, pos, vel, acc = tr.sample(50)
    assert pos.shape == vel.shape == acc.shape == (50, 2)
    with pytest.raises(ValueError):
        tr.position(EX_TIMES[-1] + 1.0)


# ------------------------------------------------------------------ agreement with other implementations
def test_agrees_with_paper_experiment_code():
    timelaw = pytest.importorskip("timelaw")
    for points, times in ((EX_POINTS, EX_TIMES), (EX3_POINTS, EX3_TIMES), (EX_POINTS, STRESS_TIMES)):
        t = np.linspace(times[0], times[-1], 1501)
        for ends, flag in (("free", False), ("rest", True)):
            new = YukselTrajectory(points, times, ends=ends).evaluate(t, 3)
            old = timelaw.TimedSpline(points, times, rest_to_rest=flag)(t)
            for o, tol in enumerate((1e-13, 1e-12, 1e-11, 1e-9)):
                assert np.abs(new[o] - old[o]).max() < tol * max(1.0, np.abs(old[o]).max())
        tr, ts = YukselTrajectory(points, times), timelaw.TimedSpline(points, times)
        old_bounds = np.array([timelaw.kinematic_bounds(ts, k) for k in range(ts.N)]).T
        assert np.allclose(np.array(tr.kinematic_bounds()), old_bounds, rtol=1e-8)


@pytest.mark.parametrize("closed", [False, True])
def test_agrees_with_original_reference_implementation(closed):
    pytest.importorskip("matplotlib").use("Agg")
    REF = pytest.importorskip("C2_interpolation_spline_v3_good_job_version_v2_old")
    for points, times in ((EX_POINTS, CLOSED_TIMES if closed else EX_TIMES), (EX3_POINTS, EX3_TIMES)):
        if closed and len(times) != len(points) + 1:
            times = np.append(times, times[-1] + 2.0)
        sp = REF.C2SplineInterpolation(points, circle_join=closed)
        with contextlib.redirect_stdout(io.StringIO()):
            Y = sp.get_curve_sample_in_time(times, 0.01)
        t = sp.get_curve_global_parameter_in_time()
        # the reference code times the first and the last segment with a single three-point law
        tr = YukselTrajectory(points, times, closed=closed, ends="free")
        assert np.abs(tr.position(t) - Y).max() < 1e-12
        assert np.allclose(tr.knots, np.array(sp.s)[: len(tr.knots)], atol=1e-13)


# ------------------------------------------------------------------ closed forms of the paper
def test_via_point_velocity_and_acceleration_formula():
    for points, times in ((EX_POINTS, EX_TIMES), (EX3_POINTS, EX3_TIMES)):
        tr = YukselTrajectory(points, times)
        vel, acc = tr.via_velocities(), tr.via_accelerations()
        h = tr.durations
        for k in range(1, len(points) - 1):
            tk, b = tr.t[k], tr.b[k]
            nu = min(tk / h[k - 1], (1 - tk) / h[k])
            dF = 2 * ((1 - tk) * (b - points[k - 1]) + tk * (points[k + 1] - b))
            ddF = 2 * (points[k - 1] - 2 * b + points[k + 1])
            assert np.allclose(vel[k], nu * dF, atol=1e-12)
            assert np.allclose(acc[k], nu**2 * ddF, atol=1e-12)


def test_uniform_time_scaling():
    tr = YukselTrajectory(EX_POINTS, EX_TIMES)
    c = 2.5
    slow = tr.scaled(c)
    t = np.linspace(EX_TIMES[0] + 0.01, EX_TIMES[-1] - 0.01, 300)
    a = tr.evaluate(t, 3)
    b = slow.evaluate(EX_TIMES[0] + c * (t - EX_TIMES[0]), 3)
    for o in range(4):
        assert np.allclose(a[o], c**o * b[o], rtol=1e-10, atol=1e-10)
    # a factor that guarantees given limits
    limits = dict(v_max=1.5, a_max=2.0, j_max=10.0)
    safe = tr.scaled(tr.time_scale_for(**limits))
    _, _, v, acc, j = safe.sample(4001, 3)
    assert np.linalg.norm(v, axis=1).max() <= limits["v_max"]
    assert np.linalg.norm(acc, axis=1).max() <= limits["a_max"]
    assert np.linalg.norm(j, axis=1).max() <= limits["j_max"]
    kb = safe.kinematic_bounds()
    assert max(kb.speed.max() / 1.5, kb.acceleration.max() / 2.0, kb.jerk.max() / 10.0) == pytest.approx(1.0)


def test_enclosure_does_not_depend_on_the_times():
    a = YukselTrajectory(EX_POINTS, EX_TIMES)
    b = YukselTrajectory(EX_POINTS, STRESS_TIMES)
    for k in range(a.n_segments):
        assert np.allclose(a.enclosure(k), b.enclosure(k))
        assert len(a.enclosure(k)) == (3 if k in (0, a.n_segments - 1) else 4)


# ------------------------------------------------------------------ end conditions and closed paths
def test_rest_to_rest_ends():
    tr = YukselTrajectory(EX_POINTS, EX_TIMES, ends="rest")
    ends = tr.evaluate(EX_TIMES[[0, -1]], 2)
    assert np.abs(ends[1]).max() == 0.0 and np.abs(ends[2]).max() < 1e-13
    assert np.abs(tr.position(EX_TIMES) - EX_POINTS).max() < 1e-13
    jumps = tr.joint_jumps(2)
    assert jumps["velocity"].max() < 1e-12 and jumps["acceleration"].max() < 1e-11
    s1 = tr.parameter(np.linspace(EX_TIMES[0], EX_TIMES[-1], 4001)[1:-1], 1)[1]
    assert s1.min() > 0.0
    # the rate of a modified segment is at most 189/125 times the rate without the modification
    free = YukselTrajectory(EX_POINTS, EX_TIMES)
    y = np.linspace(0, 1, 2001)
    for k in (0, tr.n_segments - 1):
        assert tr.law.xi(k, y)[1].max() <= K.OMEGA1 * free.law.xi(k, y)[1].max() + 1e-12


def test_closed_periodic_trajectory():
    tr = YukselTrajectory(EX_POINTS, CLOSED_TIMES, closed=True)
    assert tr.periodic and tr.n_segments == len(EX_POINTS)
    period = CLOSED_TIMES[-1] - CLOSED_TIMES[0]
    assert np.abs(tr.position(CLOSED_TIMES[:-1]) - EX_POINTS).max() < 1e-13
    assert np.allclose(tr.position(CLOSED_TIMES[-1]), EX_POINTS[0])
    t = np.linspace(0.0, period, 200)
    for o in range(3):
        assert np.allclose(tr(t, o), tr(t + 3 * period, o), atol=1e-9)
    jumps = tr.joint_jumps()
    assert len(jumps["velocity"]) == len(EX_POINTS)      # includes the joint at which the period closes
    assert jumps["velocity"].max() < 1e-12 and jumps["acceleration"].max() < 1e-10
    # a repeated first point is accepted
    again = YukselTrajectory(np.vstack([EX_POINTS, EX_POINTS[:1]]), CLOSED_TIMES, closed=True)
    assert np.allclose(again.position(t), tr.position(t))


def test_closed_path_single_lap_from_rest():
    tr = YukselTrajectory(EX_POINTS, CLOSED_TIMES, closed=True, ends="rest")
    ends = tr.evaluate(CLOSED_TIMES[[0, -1]], 2)
    assert np.allclose(ends[0], EX_POINTS[0]) and np.abs(ends[1]).max() == 0.0 and np.abs(ends[2]).max() < 1e-12
    jumps = tr.joint_jumps(2)
    assert jumps["velocity"].max() < 1e-12 and jumps["acceleration"].max() < 1e-10


# ------------------------------------------------------------------ randomized test of the theorems
@pytest.mark.parametrize("mode", all_modes(), ids=lambda m: f"{'closed' if m['closed'] else 'open'}-{m['ends']}")
def test_theorems_on_random_problems(mode):
    rng = np.random.default_rng(2026)
    y = np.linspace(0.0, 1.0, 201)
    n_segments = 0
    for _ in range(250):
        dim = int(rng.integers(2, 4))
        pts = random_points(rng, int(rng.integers(3, 9)), dim)
        try:
            tr = make(pts, rng, **mode)
        except ValueError:
            continue
        rb, kb = tr.rate_bounds(), tr.kinematic_bounds()
        jumps = tr.joint_jumps(2)
        acc_scale = max(kb.acceleration.max(), 1e-300)
        assert jumps["velocity"].max() <= 1e-9 * kb.speed.max()
        assert jumps["acceleration"].max() <= 1e-9 * acc_scale
        for k in range(tr.n_segments):
            n_segments += 1
            X = tr.law.xi(k, y)
            # the local parameter runs from 0 to 1 and never decreases
            assert abs(X[0][0]) < 1e-12 and abs(X[0][-1] - 1) < 1e-12
            assert X[1].min() >= rb.lower[k] - 1e-12
            inner = X[1][1:-1].min()
            assert inner > 0.0
            # upper bounds on the derivatives of the time-law
            assert X[1].max() <= rb.upper[k] * (1 + 1e-12)
            assert np.abs(X[2]).max() <= rb.second[k] * (1 + 1e-12) + 1e-12
            assert np.abs(X[3]).max() <= rb.third[k] * (1 + 1e-12) + 1e-12
            if tr.law.has_left[k] and tr.law.has_right[k]:
                assert rb.upper[k] <= 1 + K.KAPPA1 < 1.93
            # speed, acceleration, jerk
            peaks, pos = segment_peaks(tr, k)
            assert peaks[0] <= kb.speed[k] * (1 + 1e-9)
            assert peaks[1] <= kb.acceleration[k] * (1 + 1e-9)
            assert peaks[2] <= kb.jerk[k] * (1 + 1e-9) + 1e-12
            # enclosure
            corners = tr.enclosure(k)
            if len(corners) > dim:                      # otherwise the region is flat (a triangle in space)
                inside = in_hull(corners, pos)
                assert inside is None or inside
    assert n_segments > 500


def test_original_law_lower_rate_bound_is_one_minus_rho():
    rng = np.random.default_rng(7)
    for _ in range(50):
        tr = make(random_points(rng, 6, 2), rng, closed=False, ends="free")
        rho = np.maximum(tr.mismatch_left, tr.mismatch_right)
        assert np.allclose(tr.rate_bounds().lower, 1 - rho)
        assert np.all(tr.law.a == 0) and np.all(tr.law.abar == 0)


# ------------------------------------------------------------------ input checks
def test_input_validation():
    with pytest.raises(ValueError):
        YukselTrajectory(EX_POINTS[:2], [0, 1])
    with pytest.raises(ValueError):
        YukselTrajectory(EX_POINTS, EX_TIMES[::-1])
    with pytest.raises(ValueError):
        YukselTrajectory(EX_POINTS, EX_TIMES[:-1])
    with pytest.raises(ValueError):
        YukselTrajectory(EX_POINTS, EX_TIMES, ends="periodic")       # an open path cannot be periodic
    with pytest.raises(ValueError):
        YukselTrajectory(np.array([[0, 0], [0, 0], [1, 1.0]]), [0, 1, 2])
