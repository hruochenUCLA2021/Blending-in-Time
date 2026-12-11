import numpy as np
import pytest

from c2timelaw import kernels as K


@pytest.mark.parametrize("f", [K.psi, K.chi, K.cos2, K.sin2, K.A, K.E, K.g, K.omega])
def test_derivatives_match_finite_differences(f):
    x = np.linspace(0.05, 0.95, 37)
    e = 1e-5
    for order in (1, 2, 3):
        fd = (f(x + e, order - 1) - f(x - e, order - 1)) / (2 * e)
        assert np.allclose(f(x, order), fd, atol=1e-6, rtol=1e-6)


def test_end_values_used_in_the_proofs():
    z, o = np.array([0.0]), np.array([1.0])
    assert K.A(z, 1)[0] == pytest.approx(1.0) and abs(K.A(o, 1)[0]) < 1e-12
    assert abs(K.A(z, 2)[0]) < 1e-12 and abs(K.A(o, 2)[0]) < 1e-12
    assert abs(K.E(z, 1)[0]) < 1e-12 and abs(K.E(o, 1)[0]) < 1e-12
    assert K.E(z, 2)[0] == pytest.approx(2.0) and abs(K.E(o, 2)[0]) < 1e-12
    # rest-to-rest warp
    assert [K.omega(z, j)[0] for j in (0, 1, 2)] == [0.0, 0.0, 0.0]
    assert [K.omega(o, j)[0] for j in (0, 1, 2)] == pytest.approx([1.0, 1.0, 0.0])
    assert K.omega(np.array([0.6]), 1)[0] == pytest.approx(189 / 125)


def test_constants():
    C = K.compute_constants(200001)
    for name in ("KAPPA1", "KAPPA2", "KAPPA3", "KAPPA2_HAT", "EPS1", "EPS2", "EPS3",
                 "GAMMA2", "GAMMA3", "OMEGA1", "OMEGA2", "OMEGA3"):
        stored = getattr(K, name)
        assert stored >= C[name] - 1e-12, name          # a stored constant is never too small
        assert stored == pytest.approx(C[name], rel=1e-8), name
    # data-independent bounds: the rate never exceeds 1.93 times the mean rate
    assert C["CAP1"] == pytest.approx(1 + K.KAPPA1, rel=1e-9) and 1 + K.KAPPA1 < 1.93
    assert C["CAP3"] == pytest.approx(K.KAPPA3, rel=1e-9)
    # values quoted in the paper
    assert K.KAPPA1 == pytest.approx(0.9281, abs=5e-5)
    assert K.KAPPA2 == pytest.approx(5.9627, abs=5e-5)
    assert K.KAPPA3 == pytest.approx(50.413, abs=5e-4)
    assert K.KAPPA2_HAT == pytest.approx(6.5271, abs=5e-5)
    assert (K.EPS1, K.EPS2, K.EPS3) == pytest.approx((0.3987, 2.5708, 20.804), abs=5e-4)
    assert (K.GAMMA2, K.GAMMA3) == pytest.approx((1.7775, 14.804), abs=5e-4)
