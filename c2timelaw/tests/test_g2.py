import warnings

import numpy as np
import pytest

from c2timelaw import (BezierSegment, FunctionSegment, G2Trajectory, YukselTrajectory, beta_spline,
                       joint_data, kernels as K)
from conftest import BETA_POLYGON, BETA_TIMES, EX_POINTS, EX_TIMES, in_hull, random_times, segment_peaks


def parabola_pieces():
    """The parabola (u, u^2), cut into four pieces that are parameterized independently of each other."""
    breaks = [0.0, 0.5, 1.0, 1.5, 2.0]
    skew = [0.6, -0.5, 0.4, -0.3]
    segs = []
    for u0, u1, c in zip(breaks[:-1], breaks[1:], skew):
        D = u1 - u0
        u = lambda v, u0=u0, D=D, c=c: u0 + D * (v + c * v * (1 - v))
        du = lambda v, D=D, c=c: D * (1 + c * (1 - 2 * v))
        ddu = lambda v, D=D, c=c: -2 * c * D * np.ones_like(v)
        f = lambda v, u=u: np.stack([u(v), u(v) ** 2], axis=1)
        df = lambda v, u=u, du=du: np.stack([du(v), 2 * u(v) * du(v)], axis=1)
        d2f = lambda v, u=u, du=du, ddu=ddu: np.stack([ddu(v), 2 * du(v) ** 2 + 2 * u(v) * ddu(v)], axis=1)
        segs.append(FunctionSegment(f, df, d2f))
    return segs


def two_arcs():
    """Two circular arcs of radius 1 and 2 with a common tangent: the curvature jumps (G^1 only)."""
    def arc(cx, cy, R, a0, a1):
        ang = lambda v: a0 + (a1 - a0) * v
        f = lambda v: np.stack([cx + R * np.cos(ang(v)), cy + R * np.sin(ang(v))], axis=1)
        df = lambda v: (a1 - a0) * np.stack([-R * np.sin(ang(v)), R * np.cos(ang(v))], axis=1)
        d2f = lambda v: (a1 - a0) ** 2 * np.stack([-R * np.cos(ang(v)), -R * np.sin(ang(v))], axis=1)
        return FunctionSegment(f, df, d2f)
    return [arc(0, 0, 1, -np.pi / 2, 0), arc(-1, 0, 2, 0, np.pi / 3), arc(-1, 0, 2, np.pi / 3, np.pi / 2)]


# ------------------------------------------------------------------ segments
def test_bezier_segment():
    rng = np.random.default_rng(0)
    for degree in (1, 2, 3, 5):
        seg = BezierSegment(rng.normal(size=(degree + 1, 3)))
        v = np.linspace(0.1, 0.9, 9)
        e = 1e-5
        for order in (1, 2, 3):
            fd = (seg(v + e, order - 1) - seg(v - e, order - 1)) / (2 * e)
            assert np.allclose(seg(v, order), fd, atol=1e-5)
        assert np.allclose(seg([0.0, 1.0]), seg.control_points[[0, -1]])
        V, W, U = seg.derivative_bounds()
        vv = np.linspace(0, 1, 501)
        for order, bound in ((1, V), (2, W), (3, U)):
            assert np.linalg.norm(seg(vv, order), axis=1).max() <= bound + 1e-12


@pytest.mark.parametrize("b1,b2", [(1.0, 0.0), (1.6, 8.0), (0.5, -1.5), (2.0, 20.0)])
def test_beta_spline_is_curvature_continuous(b1, b2):
    for closed in (False, True):
        segs = beta_spline(BETA_POLYGON, b1, b2, closed=closed)
        assert len(segs) == (len(BETA_POLYGON) if closed else len(BETA_POLYGON) - 3)
        jd = joint_data(segs, closed=closed)
        inner = slice(0, len(segs)) if closed else slice(1, len(segs))
        assert jd.position.max() < 1e-12 and jd.tangent.max() < 1e-12 and jd.curvature.max() < 1e-11
        assert np.allclose(jd.beta1[inner], b1) and np.allclose(jd.beta2[inner], b2)


# ------------------------------------------------------------------ consistency with the original law
def test_yuksel_spline_through_the_general_class():
    ref = YukselTrajectory(EX_POINTS, EX_TIMES)
    segs = [FunctionSegment(*[(lambda v, k=k, o=o: ref.path(k, v, o)) for o in range(4)]) for k in range(ref.n_segments)]
    tr = G2Trajectory(segs, EX_TIMES, check="raise")
    assert np.abs(tr.joints.beta2).max() < 1e-13         # Yuksel's spline is the special case beta2 = 0
    t = np.linspace(EX_TIMES[0], EX_TIMES[-1], 1501)
    for a, b, tol in zip(tr.evaluate(t, 3), ref.evaluate(t, 3), (1e-13, 1e-12, 1e-11, 1e-9)):
        assert np.abs(a - b).max() < tol


def test_agrees_with_paper_experiment_code():
    g2x = pytest.importorskip("g2_extension")
    t = np.linspace(BETA_TIMES[0], BETA_TIMES[-1], 1501)
    for b1, b2 in ((1.6, 8.0), (0.5, -1.5)):
        for theta in (0.0, 0.5, 1.0, 0.3):
            old = g2x.G2TimedCurve(g2x.beta_spline_segments(BETA_POLYGON, b1, b2), BETA_TIMES, theta=theta)
            new = G2Trajectory(beta_spline(BETA_POLYGON, b1, b2), BETA_TIMES, theta=theta)
            for o, tol in enumerate((1e-13, 1e-12, 1e-11, 1e-9)):
                ref = old(t)[o]
                assert np.abs(new.evaluate(t, 3)[o] - ref).max() < tol * max(1.0, np.abs(ref).max())
            rb = new.rate_bounds()
            for k in range(old.N):
                assert rb.lower[k] == pytest.approx(
                    (1.0 if all(old.law.delta[j] <= 0 for j in (k, k + 1) if 1 <= j < old.N) else 1 / 3)
                    * min(1 - old.law.l[k], 1 - old.law.r[k]))
                assert np.allclose([rb.upper[k], rb.second[k], rb.third[k]], g2x.rate_upper_bounds(old.law, k), rtol=1e-8)


# ------------------------------------------------------------------ continuity
@pytest.mark.parametrize("b1,b2", [(1.6, 8.0), (0.5, -1.5), (2.0, 20.0)])
@pytest.mark.parametrize("ends", ["free", "rest"])
def test_c2_on_beta_splines(b1, b2, ends):
    tr = G2Trajectory(beta_spline(BETA_POLYGON, b1, b2), BETA_TIMES, ends=ends, check="raise")
    jumps = tr.joint_jumps()
    peak_acc = np.linalg.norm(tr.sample(2001, 2)[3], axis=1).max()
    assert jumps["position"].max() < 1e-12
    assert jumps["velocity"].max() < 1e-12 * peak_acc
    assert jumps["acceleration"].max() < 1e-12 * peak_acc
    for k in range(1, tr.n_segments + 1):
        assert np.allclose(tr.position(BETA_TIMES[k]), tr.segments[k - 1]([1.0])[0])
    if ends == "rest":
        e = tr.evaluate(BETA_TIMES[[0, -1]], 2)
        assert np.abs(e[1]).max() == 0.0 and np.abs(e[2]).max() < 1e-12


def test_c2_without_arc_length_on_independently_parameterized_pieces():
    tr = G2Trajectory(parabola_pieces(), [0.0, 1.0, 1.4, 3.0, 3.5], check="raise")
    assert tr.max_order == 2
    assert np.abs(tr.joints.beta2[1:-1]).min() > 0.1      # the given parameter is not C^2
    jumps = tr.joint_jumps()
    assert jumps["velocity"].max() < 1e-13 and jumps["acceleration"].max() < 1e-12
    pos = tr.position(np.linspace(0.0, 3.5, 400))
    assert np.abs(pos[:, 1] - pos[:, 0] ** 2).max() < 1e-13   # the trajectory stays on the parabola
    with pytest.raises(ValueError):
        tr.jerk(1.0)                                     # third derivatives were not supplied
    with pytest.raises(ValueError):
        tr.kinematic_bounds()                            # derivative bounds were not supplied


def test_closed_periodic_path():
    segs = beta_spline(BETA_POLYGON, 0.7, 5.0, closed=True)
    times = np.cumsum([0, 1, 0.5, 1.5, 0.6, 1.4, 1, 2, 0.7])
    tr = G2Trajectory(segs, times, closed=True, check="raise")
    jumps = tr.joint_jumps()
    assert len(jumps["velocity"]) == len(segs)
    assert jumps["velocity"].max() < 1e-12 and jumps["acceleration"].max() < 1e-11
    t = np.linspace(0, times[-1], 100)
    for o in range(3):
        assert np.allclose(tr(t, o), tr(t + 2 * times[-1], o), atol=1e-9)
    y = np.linspace(0, 1, 501)
    rb = tr.rate_bounds()
    for k in range(tr.n_segments):
        assert tr.law.xi(k, y)[1].min() >= rb.lower[k] - 1e-12 > -1e-12


def test_path_with_a_curvature_jump_is_reported():
    with pytest.warns(UserWarning, match="not curvature-continuous"):
        tr = G2Trajectory(two_arcs(), [0.0, 1.0, 1.8, 2.5])
    with pytest.raises(ValueError):
        G2Trajectory(two_arcs(), [0.0, 1.0, 1.8, 2.5], check="raise")
    # the acceleration jumps by speed^2 times the jump of the curvature, the velocity stays continuous
    speed = np.linalg.norm(tr.velocity(1.0))
    jumps = tr.joint_jumps()
    assert jumps["velocity"].max() < 1e-13
    assert jumps["acceleration"][0] == pytest.approx(speed**2 * 0.5, rel=1e-10)
    assert jumps["acceleration"][1] < 1e-12             # same circle on both sides of the second joint


# ------------------------------------------------------------------ theorems on random problems
def test_time_law_bounds_on_random_joint_data():
    from c2timelaw import TimeLaw
    rng = np.random.default_rng(1)
    y = np.linspace(0.0, 1.0, 801)
    reduced = 0
    for _ in range(1500):
        N = int(rng.integers(2, 9))
        periodic = bool(rng.random() < 0.3)
        h = np.exp(rng.uniform(np.log(0.05), np.log(5), N))
        b1 = np.exp(rng.uniform(np.log(0.2), np.log(5), N + 1))
        b2 = rng.normal(0, 1, N + 1) * np.exp(rng.uniform(np.log(0.1), np.log(30), N + 1)) * b1
        th = rng.choice([0.0, 0.5, 1.0, float(rng.random())]) * np.ones(N + 1)
        if periodic:
            b1[N], b2[N] = b1[0], b2[0]
        law = TimeLaw(h, b1, b2, th, periodic=periodic)
        rb = law.rate_bounds()
        for k in range(N):
            X = law.xi(k, y)
            assert abs(X[0][0]) < 1e-12 and abs(X[0][-1] - 1) < 1e-12
            assert X[1].min() > 0.0                                       # strictly monotone
            assert X[1].min() >= rb.lower[k] * (1 - 1e-9)
            assert X[1].max() <= rb.upper[k] * (1 + 1e-9)
            assert np.abs(X[2]).max() <= rb.second[k] * (1 + 1e-9) + 1e-12
            assert np.abs(X[3]).max() <= rb.third[k] * (1 + 1e-9) + 1e-12
            if law.has_left[k] and law.has_right[k]:
                assert X[1].max() < 1.93                                  # same constant as for Yuksel's spline
            reduced += law.l[k] > 0 and law.a[k] != 0
            # coefficients stay in the admissible set
            assert -2 * (1 - law.l[k]) - 1e-12 <= law.a[k] <= 2 * law.l[k] + 1e-12
            assert -2 * law.r[k] - 1e-12 <= law.abar[k] <= 2 * (1 - law.r[k]) + 1e-12
    assert reduced > 100


@pytest.mark.parametrize("ends", ["free", "rest", "periodic"])
def test_kinematic_bounds_enclosure_and_joint_formulas_on_random_beta_splines(ends):
    rng = np.random.default_rng(3)
    closed = ends == "periodic"
    for _ in range(150):
        dim = int(rng.integers(2, 4))
        npts = int(rng.integers(5, 10))
        poly = np.cumsum(rng.normal(size=(npts, dim)) * np.exp(rng.uniform(-1, 1, (npts, 1))), axis=0)
        b1 = float(np.exp(rng.uniform(np.log(0.4), np.log(2.5))))
        b2 = float(rng.uniform(-1.5, 20))
        segs = beta_spline(poly, b1, b2, closed=closed)
        N = len(segs)
        theta = rng.choice([0.0, 0.5, 1.0, float(rng.random())])
        tr = G2Trajectory(segs, random_times(rng, N), theta=theta, closed=closed, ends=ends, check="raise")
        kb = tr.kinematic_bounds()
        jumps = tr.joint_jumps(2)
        assert jumps["velocity"].max() <= 1e-9 * kb.speed.max()
        assert jumps["acceleration"].max() <= 1e-9 * kb.acceleration.max()
        vel, acc = tr.via_velocities(), tr.via_accelerations()
        law = tr.law
        for k in range(N):
            peaks, pos = segment_peaks(tr, k)
            assert peaks[0] <= kb.speed[k] * (1 + 1e-9)
            assert peaks[1] <= kb.acceleration[k] * (1 + 1e-9)
            assert peaks[2] <= kb.jerk[k] * (1 + 1e-9)
            inside = in_hull(tr.enclosure(k), pos)
            assert inside is None or inside
            if law.has_left[k] and not law.warp[k]:
                # closed forms of velocity and acceleration at joint k
                d0, dd0 = segs[k]([0.0], 1)[0], segs[k]([0.0], 2)[0]
                hp = law.h[(k - 1) % N]
                nu = min(_lam(law.Dminus[k]) / (law.beta1[k] * hp), _lam(law.Dplus[k]) / law.h[k])
                assert np.allclose(vel[k], nu * d0, rtol=1e-9, atol=1e-12)
                assert np.allclose(acc[k], nu**2 * (dd0 - 2 * law.Dplus[k] * d0), rtol=1e-8, atol=1e-10)


def _lam(D):
    from c2timelaw.timelaw import lam
    return lam(D)


def test_rate_bound_factor_one_third_is_attained():
    """Last segment with l = 0, a = -2: xi' = 1 - 4x + 6x^2 has the minimum 1/3."""
    from c2timelaw import TimeLaw
    # joint 1 with D+ = 2 (theta = 1, beta2 = 4 beta1) and a slow segment before it, so that l_1 = 0
    law = TimeLaw([1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 4.0, 0.0], theta=1.0)
    assert law.l[1] == 0.0 and law.a[1] == pytest.approx(-2.0)
    y = np.linspace(0, 1, 30001)
    assert law.xi(1, y)[1].min() == pytest.approx(1 / 3, abs=1e-8)
    assert law.rate_bounds().lower[1] == pytest.approx(1 / 3)


def test_splits_and_time_scaling():
    segs = beta_spline(BETA_POLYGON, 1.6, 8.0)
    a = G2Trajectory(segs, BETA_TIMES, theta=[0.0, 0.3, 0.7, 1.0])
    assert np.allclose(a.theta[1:-1], [0.0, 0.3, 0.7, 1.0])
    assert a.joint_jumps()["acceleration"].max() < 1e-11
    with pytest.raises(ValueError):
        G2Trajectory(segs, BETA_TIMES, theta=[0.5, 0.5])
    with pytest.raises(ValueError):
        G2Trajectory(segs, BETA_TIMES, theta=1.5)
    c = a.time_scale_for(v_max=2.0, a_max=3.0, j_max=20.0)
    safe = a.scaled(c)
    _, _, v, acc, j = safe.sample(4001, 3)
    assert np.linalg.norm(v, axis=1).max() <= 2.0
    assert np.linalg.norm(acc, axis=1).max() <= 3.0
    assert np.linalg.norm(j, axis=1).max() <= 20.0
    t = np.linspace(BETA_TIMES[0], BETA_TIMES[-1], 200)
    assert np.allclose(a.acceleration(t), c**2 * safe.acceleration(BETA_TIMES[0] + c * (t - BETA_TIMES[0])))


def test_no_warning_for_a_valid_path():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        G2Trajectory(beta_spline(BETA_POLYGON, 1.6, 8.0), BETA_TIMES)
