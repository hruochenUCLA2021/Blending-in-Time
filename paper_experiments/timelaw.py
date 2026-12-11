"""Closed-form evaluator for the time-blended Yuksel-Bezier trajectory.

This is an independent, vectorised re-implementation of the method in
reference_code/line_interpolation/C2_interpolation_spline_v3_good_job_version_v2_old.py
(open curves, quadratic Bezier interpolation functions), written in the
normalised local form used in the paper:

    x  = (t - T_k) / h_k                       local time,   in [0, 1]
    xi = x + beta*A(1-x) - alpha*A(x)          local parameter, in [0, 1]
    C  = cos^2(pi xi/2) F_k(t_k + (1-t_k) xi) + sin^2(pi xi/2) F_{k+1}(t_{k+1} xi)

It returns position and the exact first three time derivatives.
"""
import numpy as np

PI = np.pi


# ---------------------------------------------------------------- scalar kernels
def P(y, order=0):
    """P(y) = y - y^3 and derivatives."""
    if order == 0: return y - y**3
    if order == 1: return 1 - 3*y**2
    if order == 2: return -6*y
    if order == 3: return -6*np.ones_like(y)


def cosq(x, order=0):
    """c(x) = cos^2(pi x/2) and derivatives."""
    if order == 0: return 0.5*(1 + np.cos(PI*x))
    if order == 1: return -0.5*PI*np.sin(PI*x)
    if order == 2: return -0.5*PI**2*np.cos(PI*x)
    if order == 3: return 0.5*PI**3*np.sin(PI*x)


def A(x, order=0):
    """A(x) = cos^2(pi x/2) (x - x^3) and derivatives (Leibniz)."""
    from math import comb
    return sum(comb(order, j)*cosq(x, j)*P(x, order-j) for j in range(order+1))


def g(xi, order=0):
    """g(xi) = sin^2(pi xi/2) xi (1-xi) and derivatives."""
    from math import comb
    S = [0.5*(1 - np.cos(PI*xi)), 0.5*PI*np.sin(PI*xi), 0.5*PI**2*np.cos(PI*xi), -0.5*PI**3*np.sin(PI*xi)]
    q = [xi - xi**2, 1 - 2*xi, -2*np.ones_like(xi), np.zeros_like(xi)]
    return sum(comb(order, j)*S[j]*q[order-j] for j in range(order+1))


# ---------------------------------------------------------------- geometry
def bezier_ti(p0, p1, p2):
    """Curvature-maximum parameter of the quadratic Bezier through p0,p1,p2 (Yuksel 2020, Eq. 7)."""
    c = [np.dot(p2-p0, p2-p0), 3*np.dot(p2-p0, p0-p1), np.dot(3*p0-2*p1-p2, p0-p1), -np.dot(p0-p1, p0-p1)]
    r = np.roots(c)
    r = r[np.abs(r.imag) < 1e-9].real
    r = r[(r > 0) & (r < 1)]
    if len(r) == 0:
        raise ValueError("no admissible t_i")
    return float(r[0])


class TimedSpline:
    """Open Yuksel-Bezier spline through P[0..N] with prescribed timestamps T[0..N]."""

    def __init__(self, Pts, T, rest_to_rest=False):
        Pts = np.asarray(Pts, float); T = np.asarray(T, float)
        assert len(Pts) == len(T) >= 3 and np.all(np.diff(T) > 0)
        self.P, self.T = Pts, T
        self.N = N = len(Pts) - 1                      # number of segments
        self.rest_to_rest = rest_to_rest
        # interpolation functions F_i, i = 1..N-1 (centred on p_i)
        self.ti = np.full(N+1, np.nan); self.b = np.full_like(Pts, np.nan); self.d = np.full_like(Pts, np.nan)
        for i in range(1, N):
            ti = bezier_ti(Pts[i-1], Pts[i], Pts[i+1])
            self.ti[i] = ti
            self.b[i] = (Pts[i] - (1-ti)**2*Pts[i-1] - ti**2*Pts[i+1])/(2*(1-ti)*ti)
            self.d[i] = Pts[i-1] - 2*self.b[i] + Pts[i+1]          # F_i'' = 2 d_i
        # Yuksel's global parameter (Eqs. 8-9): s_i = s_{i-1} + alpha_i t_i, s_{i+1} = s_{i-1} + alpha_i
        s = np.zeros(N+1); alpha = 1.0
        s[1] = alpha*self.ti[1]; s[2] = alpha
        for i in range(2, N):
            alpha = (s[i] - s[i-1])/self.ti[i]
            s[i+1] = s[i-1] + alpha
        self.s = s
        self.w = np.diff(s); self.h = np.diff(T); self.mu = self.w/self.h
        mu = self.mu
        self.al = np.zeros(N); self.be = np.zeros(N)       # alpha_hat_k, beta_k
        for k in range(N):
            if k >= 1:   self.al[k] = max(0.0, 1 - mu[k-1]/mu[k])
            if k <= N-2: self.be[k] = max(0.0, 1 - mu[k+1]/mu[k])

    # ---- local time-law xi(x) on segment k and its x-derivatives
    def xi(self, k, x):
        N = self.N; al, be = self.al[k], self.be[k]
        out = []
        for o in range(4):
            sgn = (-1)**o                                   # d/dx of f(1-x)
            base = x if o == 0 else (np.ones_like(x) if o == 1 else np.zeros_like(x))
            if k == 0:                                      # only sigma_1 (centred on the right knot)
                v = base + be*sgn*P(1-x, o)
            elif k == N-1:                                  # only sigma_{N-1} (centred on the left knot)
                v = base - al*P(x, o)
            else:
                v = base + be*sgn*A(1-x, o) - al*A(x, o)
            out.append(v)
        return out

    # ---- segment geometry C(xi) and its xi-derivatives
    def geom(self, k, xi):
        N = self.N; Pts = self.P
        def F(i, u, o):
            if o == 0: return ((1-u)**2)[:, None]*Pts[i-1] + (2*(1-u)*u)[:, None]*self.b[i] + (u**2)[:, None]*Pts[i+1]
            if o == 1: return 2*((1-u)[:, None]*(self.b[i]-Pts[i-1]) + u[:, None]*(Pts[i+1]-self.b[i]))
            if o == 2: return 2*np.broadcast_to(self.d[i], (len(u), Pts.shape[1]))
            return np.zeros((len(u), Pts.shape[1]))
        if k == 0:
            t1 = self.ti[1]
            return [t1**o*F(1, t1*xi, o) for o in range(4)]
        if k == N-1:
            tk = self.ti[k]
            return [(1-tk)**o*F(k, tk + (1-tk)*xi, o) for o in range(4)]
        tk, tk1 = self.ti[k], self.ti[k+1]
        e = tk1**2*self.d[k+1] - (1-tk)**2*self.d[k]
        G = [(1-tk)**o*F(k, tk + (1-tk)*xi, o) for o in range(4)]
        return [G[o] - g(xi, o)[:, None]*e for o in range(4)]

    def segment_index(self, t):
        return np.clip(np.searchsorted(self.T, t, side="right") - 1, 0, self.N-1)

    def __call__(self, t):
        """Return C, dC/dt, d2C/dt2, d3C/dt3 at times t (exact, closed form)."""
        t = np.atleast_1d(np.asarray(t, float)); d = self.P.shape[1]
        out = [np.zeros((len(t), d)) for _ in range(4)]
        ks = self.segment_index(t)
        for k in np.unique(ks):
            m = ks == k; h = self.h[k]
            y = (t[m] - self.T[k])/h
            # optional rest-to-rest warp of the first / last segment
            if self.rest_to_rest and k == 0:
                x = 6*y**3 - 8*y**4 + 3*y**5
                x1, x2, x3 = 18*y**2 - 32*y**3 + 15*y**4, 36*y - 96*y**2 + 60*y**3, 36 - 192*y + 180*y**2
            elif self.rest_to_rest and k == self.N-1:
                z = 1 - y
                x = 1 - (6*z**3 - 8*z**4 + 3*z**5)
                x1, x2, x3 = 18*z**2 - 32*z**3 + 15*z**4, -(36*z - 96*z**2 + 60*z**3), 36 - 192*z + 180*z**2
            else:
                x, x1, x2, x3 = y, np.ones_like(y), np.zeros_like(y), np.zeros_like(y)
            X0, X1, X2, X3 = self.xi(k, x)
            # chain rule xi(x(y))
            q1 = X1*x1
            q2 = X2*x1**2 + X1*x2
            q3 = X3*x1**3 + 3*X2*x1*x2 + X1*x3
            C0, C1, C2, C3 = self.geom(k, X0)
            out[0][m] = C0
            out[1][m] = C1*q1[:, None]/h
            out[2][m] = (C2*(q1**2)[:, None] + C1*q2[:, None])/h**2
            out[3][m] = (C3*(q1**3)[:, None] + 3*C2*(q1*q2)[:, None] + C1*q3[:, None])/h**3
        return out

    def param(self, t):
        """Global parameter s(t) and its first three time derivatives."""
        t = np.atleast_1d(np.asarray(t, float)); out = [np.zeros(len(t)) for _ in range(4)]
        ks = self.segment_index(t)
        for k in np.unique(ks):
            m = ks == k; h = self.h[k]; x = (t[m] - self.T[k])/h
            X = self.xi(k, x)
            out[0][m] = self.s[k] + self.w[k]*X[0]
            for o in (1, 2, 3): out[o][m] = self.w[k]*X[o]/h**o
        return out


# ---------------------------------------------------------------- universal constants
def constants(n=400001):
    x = np.linspace(0, 1, n)
    A1, A2, A3 = A(x, 1), A(x, 2), A(x, 3)
    B1, B2, B3 = A1[::-1], A2[::-1], A3[::-1]             # A^(j)(1-x)
    # xi_x  = 1 - al A'(x) - be A'(1-x);  xi_xx = be A''(1-x) - al A''(x);  xi_xxx = -be A'''(1-x) - al A'''(x)
    k1 = max(np.max(-A1 - B1), np.max(-A1))
    k2 = max(np.max(np.abs(B2 - A2)), np.max(np.abs(A2)))
    k3 = max(np.max(np.abs(A3 + B3)), np.max(np.abs(A3)))
    r = 0.5*PI**2*np.cos(PI*x)*x*(1-x) + PI*np.sin(PI*x)*(1-2*x)
    return dict(kappa1=k1, kappa2=k2, kappa3=k3,
                nu1=np.max(-A1), nu1_arg=x[np.argmax(-A1)],
                sym1=np.max(-A1-B1), sym1_arg=x[np.argmax(-A1-B1)],
                A2max=np.max(np.abs(A2)), A2sym=np.max(np.abs(B2-A2)),
                A3max=np.max(np.abs(A3)), A3sym=np.max(np.abs(A3+B3)),
                gamma1=np.max(np.abs(g(x, 1))), gamma2=np.max(np.abs(r)), gamma3=np.max(np.abs(g(x, 3))),
                g0max=np.max(g(x, 0)), A0max=np.max(A(x, 0)))


# ---------------------------------------------------------------- kinematic bounds (speed/acceleration/jerk theorem of the paper)
GAMMA2 = None; GAMMA3 = 1.5*PI**2; KAPPA1 = 3*PI/8 - 0.25; KAPPA2 = None; KAPPA3 = 6 + 4.5*PI**2

def _init_constants():
    global GAMMA2, KAPPA2
    K = constants(); GAMMA2 = K["gamma2"]; KAPPA2 = K["kappa2"]


def seg_consts(ts, k):
    """V, W, U of the paper for segment k."""
    if KAPPA2 is None: _init_constants()
    N, Pts, ti, b, d = ts.N, ts.P, ts.ti, ts.b, ts.d
    n = np.linalg.norm
    if k == 0:
        t1 = ti[1]; F0 = 2*(b[1]-Pts[0]); Ft = 2*((1-t1)*(b[1]-Pts[0]) + t1*(Pts[2]-b[1]))
        return t1*max(n(F0), n(Ft)), 2*t1**2*n(d[1]), 0.0
    if k == N-1:
        tk = ti[k]; Ft = 2*((1-tk)*(b[k]-Pts[k-1]) + tk*(Pts[k+1]-b[k])); F1 = 2*(Pts[k+1]-b[k])
        return (1-tk)*max(n(Ft), n(F1)), 2*(1-tk)**2*n(d[k]), 0.0
    tk, tk1 = ti[k], ti[k+1]
    G0 = (1-tk)*2*((1-tk)*(b[k]-Pts[k-1]) + tk*(Pts[k+1]-b[k])); G1 = (1-tk)*2*(Pts[k+1]-b[k])
    H0 = tk1*2*(b[k+1]-Pts[k]); H1 = tk1*2*((1-tk1)*(b[k+1]-Pts[k]) + tk1*(Pts[k+2]-b[k+1]))
    e = tk1**2*d[k+1] - (1-tk)**2*d[k]
    V = max(n(G0), n(G1), n(H0), n(H1)) + PI/8*n(e)
    W = 2*max((1-tk)**2*n(d[k]), tk1**2*n(d[k+1])) + GAMMA2*n(e)
    U = GAMMA3*n(e)
    return V, W, U


def kinematic_bounds(ts, k):
    """Upper bounds on speed, acceleration and jerk on segment k (closed form, O(1))."""
    if KAPPA2 is None: _init_constants()
    interior = 0 < k < ts.N-1
    c1, c2, c3 = (KAPPA1, KAPPA2, KAPPA3) if interior else (2.0, 6.0, 6.0)
    rho = max(ts.al[k], ts.be[k]); h = ts.h[k]; hi = 1 + c1*rho
    V, W, U = seg_consts(ts, k)
    return V*hi/h, (W*hi**2 + V*c2*rho)/h**2, (U*hi**3 + 3*W*hi*c2*rho + V*c3*rho)/h**3


if __name__ == "__main__":
    for k, v in constants().items():
        print(f"{k:10s} {v:.6f}")
