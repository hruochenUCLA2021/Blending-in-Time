"""Extension of the time-law to general G2 curves (section "Generalization to curvature-continuous paths" of the paper).

Input : segments gamma_k(v), v in [0,1], k = 0..N-1, joined G2 at the joints p_k = gamma_{k-1}(1) = gamma_k(0),
        and prescribed joint times T_0 < ... < T_N.
Output: C(t) = gamma_k(xi_k(x)), x = (t - T_k)/h_k, a C2, strictly forward trajectory with C(T_k) = p_k.
No arc length and no numerical integration: only gamma', gamma'' at the segment ends are used.

Joint data (beta-constraints of a G2 joint):
    gamma_k'(0)  = beta1 gamma_{k-1}'(1)
    gamma_k''(0) = beta1^2 gamma_{k-1}''(1) + beta2 gamma_{k-1}'(1)
Knot widths w_k = beta1_k w_{k-1} make the curve C1 in the global parameter s; what is left is a tangential
jump of the second derivative,  Gamma_ss(s_k+) - Gamma_ss(s_k-) = delta_k Gamma_s(s_k),  delta_k = beta2_k w_{k-1}/w_k^2.

Generalised three-point law sigma_k: two cubics through (T_{k-1},s_{k-1}), (T_k,s_k), (T_{k+1},s_{k+1}) with common
slope m_k at T_k and one-sided second derivatives
    sigma_k''(T_k+) = -theta delta_k m_k^2,      sigma_k''(T_k-) = (1-theta) delta_k m_k^2,
so that the jump of s'' is -delta_k m_k^2, which cancels the jump of Gamma_ss.  The blend in time is unchanged:
    s(t) = cos^2(pi x/2) sigma_k(t) + sin^2(pi x/2) sigma_{k+1}(t).
Normal form on an interior segment (A as in the paper, B(x) = cos^2(pi x/2) x^2 (1-x)):
    xi(x) = x - l_k A(x) + r_k A(1-x) + a_k B(x) + c_k B(1-x).
delta_k = 0 at every joint gives a_k = c_k = 0 and the original law.

Knot rate (keeps the law strictly increasing, see check_monotone):
    m_k = min( mu_{k-1} cap(D_k^-), mu_k cap(D_k^+) ),   D_k^+ = theta |delta_k| w_k / 2,  D_k^- = (1-theta) |delta_k| w_{k-1} / 2,
    cap(D) = min(1, 2/D)               if delta_k > 0,
    cap(D) = 2 / (1 + sqrt(1 + 2 D))   if delta_k < 0,          cap = 1 if delta_k = 0.

Run:  python3 g2_extension.py     (writes results/g2_extension.json, results/g2_extension_log.txt, preview/fig_g2.png and
      figures/fig_g2.pdf; the PDF goes to the folder named in the optional local file figures_dir.txt if that file exists)
"""
import os, json
from math import comb
import numpy as np
from timelaw import A, P, cosq, TimedSpline

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ kernels
def chi(x, o=0):
    """chi(x) = x^2 (1-x) and derivatives."""
    return [x**2 - x**3, 2*x - 3*x**2, 2 - 6*x, -6*np.ones_like(x)][o]


def B(x, o=0):
    """B(x) = cos^2(pi x/2) x^2 (1-x) and derivatives."""
    return sum(comb(o, j)*cosq(x, j)*chi(x, o-j) for j in range(o+1))


# ------------------------------------------------------------------ the time-law alone
class G2TimeLaw:
    """Time-law for joints with beta-constraint data (beta1[k], beta2[k]) at the interior joints k = 1..N-1.
    Arrays beta1, beta2 have length N+1; entries 0 and N are ignored.  mode='naive' ignores beta2."""

    def __init__(self, beta1, beta2, T, theta=0.5, mode="general"):
        T = np.asarray(T, float); self.T = T; self.N = N = len(T) - 1; self.h = h = np.diff(T)
        assert N >= 2 and np.all(h > 0)
        w = np.ones(N)
        for k in range(1, N): w[k] = w[k-1]*beta1[k]
        self.w = w; self.s = np.concatenate([[0.0], np.cumsum(w)]); self.mu = mu = w/h
        delta = np.zeros(N+1)
        if mode == "general":
            for k in range(1, N): delta[k] = beta2[k]*w[k-1]/w[k]**2
        self.delta = delta
        # split of the jump between the two sides of joint k: th[k] on the right (segment k), 1-th[k] on the left.
        # theta = "ends": the first and the last joint put the whole jump on their interior side, so that the two
        # end segments (which are timed by a single three-point law) keep the original, acceleration-free arrival.
        if isinstance(theta, str):
            th = np.full(N+1, 0.5)
            if N >= 3: th[1] = 1.0; th[N-1] = 0.0
        else:
            th = np.broadcast_to(np.asarray(theta, float), (N+1,)).copy()
        self.theta = th
        m = np.zeros(N+1)
        for k in range(1, N):
            Dp, Dm = th[k]*abs(delta[k])*w[k]/2, (1-th[k])*abs(delta[k])*w[k-1]/2
            if delta[k] > 0:   cap = lambda D: min(1.0, 2.0/D) if D > 0 else 1.0
            elif delta[k] < 0: cap = lambda D: 2.0/(1 + np.sqrt(1 + 2*D))
            else:              cap = lambda D: 1.0
            m[k] = min(mu[k-1]*cap(Dm), mu[k]*cap(Dp))
        self.m = m
        self.l = np.zeros(N); self.r = np.zeros(N); self.a = np.zeros(N); self.c = np.zeros(N)
        for k in range(N):
            if k >= 1:                                   # left end of segment k: right piece of sigma_k
                rho = m[k]/mu[k]; self.l[k] = 1 - rho; self.a[k] = -th[k]*delta[k]*w[k]/2*rho**2
            if k <= N-2:                                 # right end of segment k: left piece of sigma_{k+1}
                rho = m[k+1]/mu[k]; self.r[k] = 1 - rho; self.c[k] = (1-th[k+1])*delta[k+1]*w[k]/2*rho**2

    def xi(self, k, x):
        """Local parameter xi(x) on segment k and its first three x-derivatives."""
        N = self.N; l, r, a, c = self.l[k], self.r[k], self.a[k], self.c[k]
        out = []
        for o in range(4):
            sg = (-1)**o
            base = x if o == 0 else (np.ones_like(x) if o == 1 else np.zeros_like(x))
            if k == 0:     v = base + r*sg*P(1-x, o) + c*sg*chi(1-x, o)
            elif k == N-1: v = base - l*P(x, o) + a*chi(x, o)
            else:          v = base - l*A(x, o) + r*sg*A(1-x, o) + a*B(x, o) + c*sg*B(1-x, o)
            out.append(v)
        return out

    def rate_lower_bound(self, k):
        """Proved lower bound on xi'(x) on segment k."""
        N = self.N; vals = []
        if k >= 1:
            rho = 1 - self.l[k]; vals.append(rho*((3-rho)/(3*(1+rho)) if self.delta[k] > 0 else 1.0))
        if k <= N-2:
            rho = 1 - self.r[k]; vals.append(rho*((3-rho)/(3*(1+rho)) if self.delta[k+1] > 0 else 1.0))
        return min(vals)

    def param(self, t):
        """s(t) and its first two time derivatives."""
        t = np.atleast_1d(np.asarray(t, float)); out = [np.zeros(len(t)) for _ in range(3)]
        ks = np.clip(np.searchsorted(self.T, t, side="right") - 1, 0, self.N-1)
        for k in np.unique(ks):
            mk = ks == k; h = self.h[k]; X = self.xi(k, (t[mk] - self.T[k])/h)
            out[0][mk] = self.s[k] + self.w[k]*X[0]
            for o in (1, 2): out[o][mk] = self.w[k]*X[o]/h**o
        return out


# ------------------------------------------------------------------ upper rate bounds
VERT_L = [(0, 0), (0, -2), (1, 0), (1, 2)]        # vertices of the admissible set of (l, a):     -2(1-l) <= a    <= 2 l
VERT_R = [(0, 0), (0, 2), (1, 0), (1, -2)]        # vertices of the admissible set of (r, abar):  -2 r    <= abar <= 2(1-r)
_BC = None


def bound_constants(n=400001):
    """eps_j = max_x |E^(j)(x)| + |E^(j)(1-x)|  (data-dependent bounds) and the data-independent caps, which are
    maxima over the 16 vertices of the admissible parameter set (the derivatives of xi are affine in l, r, a, abar)."""
    global _BC
    if _BC is not None: return _BC
    from timelaw import constants
    x = np.linspace(0, 1, n); K = constants(n)
    eps = [float(np.max(np.abs(B(x, j)) + np.abs(B(x, j)[::-1]))) for j in (1, 2, 3)]
    eps_arg = [float(x[np.argmax(np.abs(B(x, j)) + np.abs(B(x, j)[::-1]))]) for j in (1, 2, 3)]
    cap = [-np.inf]*3; cap_arg = [None]*3; table = []
    for (l, a) in VERT_L:
        for (r, ab) in VERT_R:
            d = [1 - l*A(x, 1) - r*A(x, 1)[::-1] + a*B(x, 1) - ab*B(x, 1)[::-1],
                 np.abs(-l*A(x, 2) + r*A(x, 2)[::-1] + a*B(x, 2) + ab*B(x, 2)[::-1]),
                 np.abs(-l*A(x, 3) - r*A(x, 3)[::-1] + a*B(x, 3) - ab*B(x, 3)[::-1])]
            table.append(dict(l=l, a=a, r=r, abar=ab, max_d1=float(d[0].max()), max_d2=float(d[1].max()), max_d3=float(d[2].max())))
            for j in range(3):
                if d[j].max() > cap[j]: cap[j] = float(d[j].max()); cap_arg[j] = dict(l=l, a=a, r=r, abar=ab, x=float(x[d[j].argmax()]))
    cap_end = [-np.inf]*3
    for (l, a) in VERT_L:                               # end segment: xi = x - l psi(x) + a chi(x)
        d = [1 - l*(1 - 3*x**2) + a*(2*x - 3*x**2), np.abs(6*l*x + a*(2 - 6*x)), np.abs(6*l - 6*a + 0*x)]
        for j in range(3): cap_end[j] = max(cap_end[j], float(d[j].max()))
    _BC = dict(kappa=[float(K["kappa1"]), float(K["kappa2"]), float(K["kappa3"])], eps=eps, eps_arg=eps_arg, cap=cap, cap_arg=cap_arg,
               cap_end=cap_end, vertex_table=table)
    return _BC


def rate_upper_bounds(law, k, use_cap=True):
    """Upper bounds on the first three derivatives of xi on segment k:  c_j rho + e_j alpha  (plus 1 for the first),
    capped by the data-independent constants.  rho = max(l, r), alpha = max(|a|, |abar|)."""
    C = bound_constants(); interior = 0 < k < law.N - 1
    rho = max(law.l[k], law.r[k]); al = max(abs(law.a[k]), abs(law.c[k]))
    c, e, cap = (C["kappa"], C["eps"], C["cap"]) if interior else ([2.0, 6.0, 6.0], [1.0, 4.0, 6.0], C["cap_end"])
    out = [1 + c[0]*rho + e[0]*al, c[1]*rho + e[1]*al, c[2]*rho + e[2]*al]
    return [min(o, cp) for o, cp in zip(out, cap)] if use_cap else out


# ------------------------------------------------------------------ geometry + time-law
def joint_data(segs):
    """beta1, beta2 at the interior joints and the residuals that tell whether each joint really is G2."""
    N = len(segs); b1 = np.ones(N+1); b2 = np.zeros(N+1); res = []
    one, zero = np.array([1.0]), np.array([0.0])
    for k in range(1, N):
        pL, dL, ddL = (segs[k-1](one, o)[0] for o in (0, 1, 2))
        pR, dR, ddR = (segs[k](zero, o)[0] for o in (0, 1, 2))
        nL, nR = np.linalg.norm(dL), np.linalg.norm(dR)
        b1[k] = nR/nL
        b2[k] = np.dot(ddR - b1[k]**2*ddL, dL)/nL**2
        kap = lambda d, dd: (dd - np.dot(dd, d)/np.dot(d, d)*d)/np.dot(d, d)        # curvature vector
        res.append(dict(position=float(np.linalg.norm(pR - pL)),
                        tangent=float(np.linalg.norm(dR/nR - dL/nL)),
                        curvature=float(np.linalg.norm(kap(dR, ddR) - kap(dL, ddL)))))
    return b1, b2, res


class G2TimedCurve:
    """segs[k](v, order) -> array (len(v), dim): k-th segment and its v-derivatives up to order nd."""

    def __init__(self, segs, T, theta=0.5, mode="general", nd=3):
        self.segs = segs; self.nd = nd
        self.beta1, self.beta2, self.residuals = joint_data(segs)
        self.law = G2TimeLaw(self.beta1, self.beta2, T, theta, mode)
        self.T = self.law.T; self.N = self.law.N

    def eval_seg(self, k, x):
        """C and its time derivatives (up to order nd) on segment k at local times x in [0,1]."""
        h = self.law.h[k]; X = self.law.xi(k, x)
        G = [self.segs[k](X[0], o) for o in range(self.nd+1)]
        out = [G[0], G[1]*X[1][:, None]/h, (G[2]*(X[1]**2)[:, None] + G[1]*X[2][:, None])/h**2]
        if self.nd >= 3:
            out.append((G[3]*(X[1]**3)[:, None] + 3*G[2]*(X[1]*X[2])[:, None] + G[1]*X[3][:, None])/h**3)
        return out

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        ks = np.clip(np.searchsorted(self.T, t, side="right") - 1, 0, self.N-1); out = None
        for k in np.unique(ks):
            mk = ks == k; res = self.eval_seg(k, (t[mk] - self.T[k])/self.law.h[k])
            if out is None: out = [np.zeros((len(t), res[0].shape[1])) for _ in res]
            for o, v in enumerate(res): out[o][mk] = v
        return out

    def knot_jumps(self):
        """Exact one-sided limits at the interior joints: |jump of velocity|, |jump of acceleration|."""
        one, zero = np.array([1.0]), np.array([0.0]); dv, da = [], []
        for k in range(1, self.N):
            L = self.eval_seg(k-1, one); R = self.eval_seg(k, zero)
            dv.append(float(np.linalg.norm(R[1] - L[1]))); da.append(float(np.linalg.norm(R[2] - L[2])))
        return np.array(dv), np.array(da)


# ------------------------------------------------------------------ test curves
def reparam_segment(base, u0, u1, c, d):
    """Segment of the smooth curve base(u, order) between u0 and u1, traversed with its own local parameter
    u = u0 + (u1-u0) phi(v),  phi(v) = v + c v(1-v) + d v(1-v)(1-2v),  |c|+|d| < 1  (phi' > 0)."""
    D = u1 - u0
    def seg(v, o):
        ph = [v + c*v*(1-v) + d*v*(1-v)*(1-2*v), 1 + c*(1-2*v) + d*(1 - 6*v + 6*v**2), -2*c + d*(-6 + 12*v), 12*d*np.ones_like(v)]
        u = u0 + D*ph[0]; u1_, u2_, u3_ = D*ph[1], D*ph[2], D*ph[3]
        if o == 0: return base(u, 0)
        if o == 1: return base(u, 1)*u1_[:, None]
        if o == 2: return base(u, 2)*(u1_**2)[:, None] + base(u, 1)*u2_[:, None]
        return base(u, 3)*(u1_**3)[:, None] + 3*base(u, 2)*(u1_*u2_)[:, None] + base(u, 1)*u3_[:, None]
    return seg


def parabola(u, o):
    z, e = np.zeros_like(u), np.ones_like(u)
    return np.stack([[u, u*u], [e, 2*u], [z, 2*e], [z, z]][o], axis=1)


def space_curve(u, o):
    """A regular 3-D curve (speed >= 1 everywhere)."""
    f = [[np.cos(u), np.sin(u), 0.3*u + 0.2*np.sin(3*u)],
         [-np.sin(u), np.cos(u), 0.3 + 0.6*np.cos(3*u)],
         [-np.cos(u), -np.sin(u), -1.8*np.sin(3*u)],
         [np.sin(u), -np.cos(u), -5.4*np.cos(3*u)]][o]
    return np.stack(f, axis=1)


def beta_spline_segments(V, b1, b2):
    """Uniformly shaped cubic Beta-spline (Barsky): G2 with the same (beta1, beta2) at every joint."""
    V = np.asarray(V, float); dl = b2 + 2*b1**3 + 4*b1**2 + 4*b1 + 2
    # polynomial coefficients in u, highest power first
    basis = [np.array([-1, 3, -3, 1])*2*b1**3,
             2*b1**3*np.array([1, -3, 3, 0]) + 2*b1**2*np.array([1, -3, 0, 2]) + 2*b1*np.array([1, 0, -3, 2]) + b2*np.array([2, -3, 0, 1]),
             2*b1**2*np.array([-1, 3, 0, 0]) + 2*b1*np.array([-1, 0, 3, 0]) + b2*np.array([-2, 3, 0, 0]) + 2*np.array([-1, 0, 0, 1]),
             np.array([2, 0, 0, 0])]
    basis = [np.asarray(b, float)/dl for b in basis]
    segs = []
    for i in range(2, len(V) - 1):
        ctrl = V[i-2:i+2]
        def seg(v, o, ctrl=ctrl):
            return sum(np.polyval(np.polyder(b, o) if o else b, v)[:, None]*ctrl[j] for j, b in enumerate(basis))
        segs.append(seg)
    return segs


def arc_segments():
    """Two circular arcs of radius 1 and 2 with a common tangent: G1 only (curvature jumps from 1 to 1/2)."""
    def arc(cx, cy, R, a0, a1):
        def seg(v, o):
            a = a0 + (a1 - a0)*v; q = (a1 - a0)**o
            f = [[cx + R*np.cos(a), cy + R*np.sin(a)], [-R*np.sin(a), R*np.cos(a)],
                 [-R*np.cos(a), -R*np.sin(a)], [R*np.sin(a), -R*np.cos(a)]][o]
            return q*np.stack(f, axis=1)
        return seg
    return [arc(0, 0, 1, -np.pi/2, 0), arc(-1, 0, 2, 0, np.pi/3), arc(-1, 0, 2, np.pi/3, np.pi/2)]


# ------------------------------------------------------------------ checks
def fd_check(tc, n=400):
    """Analytic velocity/acceleration against central differences of position/velocity (interior of segments)."""
    worst_v = worst_a = 0.0; e = 1e-6
    for k in range(tc.N):
        t = np.linspace(tc.T[k] + 0.02*tc.law.h[k], tc.T[k+1] - 0.02*tc.law.h[k], n)
        C0, C1, C2 = tc(t)[:3]
        v_fd = (tc(t + e)[0] - tc(t - e)[0])/(2*e); a_fd = (tc(t + e)[1] - tc(t - e)[1])/(2*e)
        worst_v = max(worst_v, np.max(np.abs(v_fd - C1))/max(1e-12, np.max(np.abs(C1))))
        worst_a = max(worst_a, np.max(np.abs(a_fd - C2))/max(1e-12, np.max(np.abs(C2))))
    return float(worst_v), float(worst_a)


def profile(tc, n=4000):
    t = np.linspace(tc.T[0], tc.T[-1], n*tc.N + 1); out = tc(t)
    return t, out, float(np.max(np.linalg.norm(out[1], axis=1))), float(np.max(np.linalg.norm(out[2], axis=1)))


def report(name, tc, log):
    dv, da = tc.knot_jumps(); t, out, vmax, amax = profile(tc)
    x = np.linspace(0, 1, 4001)
    rate = [float(np.min(tc.law.xi(k, x)[1])) for k in range(tc.N)]
    r = dict(max_g2_residual={q: max(z[q] for z in tc.residuals) for q in ("position", "tangent", "curvature")},
             beta1=tc.beta1[1:-1].tolist(), beta2=tc.beta2[1:-1].tolist(), delta_w=(tc.law.delta[1:-1]*tc.law.w[1:]).tolist(),
             knot_rate_over_min_mean_rate=[float(tc.law.m[k]/min(tc.law.mu[k-1], tc.law.mu[k])) for k in range(1, tc.N)],
             vel_jump_rel=float(dv.max()/vmax), acc_jump_rel=float(da.max()/amax), acc_jump_abs=da.tolist(),
             min_rate=min(rate), peak_speed=vmax, peak_acc=amax)
    log(f"{name:34s} G2 residual (tangent, curvature) = {r['max_g2_residual']['tangent']:.1e}, {r['max_g2_residual']['curvature']:.1e}"
        f" | vel jump/peak {r['vel_jump_rel']:.1e} | acc jump/peak {r['acc_jump_rel']:.1e} | min xi' {r['min_rate']:.3f}"
        f" | peak speed {vmax:.3f} | peak acc {amax:.3f}")
    return r


def check_monotone(log, n_problems=10000, seed=1):
    """Random joint data.  Lower bound of the theorem:  rate >= q min(1-l_k, 1-r_k), q = 1 if beta2 <= 0 at the joints
    of the segment, q = 1/3 otherwise.  Upper bounds: rate_upper_bounds (data-dependent and data-independent)."""
    rng = np.random.default_rng(seed); x = np.linspace(0, 1, 2001); BC = bound_constants()
    nseg = viol = viol_fine = neg = capped = njoint = 0; minrate = np.inf
    worst = {1.0: np.inf, 1/3: np.inf}; count = {1.0: 0, 1/3: 0}
    up_viol = 0; up_ratio = np.zeros(3); cap_ratio = {True: np.zeros(3), False: np.zeros(3)}; n_int = 0
    for _ in range(n_problems):
        N = int(rng.integers(2, 9)); T = np.concatenate([[0], np.cumsum(np.exp(rng.uniform(np.log(0.05), np.log(5), N)))])
        b1 = np.exp(rng.uniform(np.log(0.2), np.log(5), N+1))
        b2 = rng.normal(0, 1, N+1)*np.exp(rng.uniform(np.log(0.1), np.log(30), N+1))*b1       # beta2/beta1 up to a few tens
        if rng.random() < 0.15: b2[rng.integers(0, N+1)] = 0.0
        law = G2TimeLaw(b1, b2, T, theta=[0.0, 0.5, 1.0, float(rng.random()), "ends"][int(rng.integers(0, 5))])
        for k in range(1, N):
            njoint += 1; capped += law.m[k] < min(law.mu[k-1], law.mu[k])*(1 - 1e-12)
        for k in range(N):
            X = law.xi(k, x); d = X[1]; nseg += 1; neg += d.min() <= 0; minrate = min(minrate, d.min())
            viol_fine += d.min() < law.rate_lower_bound(k)*(1 - 1e-9)
            joints = [j for j in (k, k+1) if 1 <= j <= N-1]
            q = 1.0 if all(law.delta[j] <= 0 for j in joints) else 1/3
            lb = q*min(1 - law.l[k], 1 - law.r[k]); count[q] += 1
            viol += d.min() < lb*(1 - 1e-9); worst[q] = min(worst[q], d.min()/lb)
            # upper bounds
            interior = 0 < k < N-1; n_int += interior
            peak = np.array([d.max(), np.abs(X[2]).max(), np.abs(X[3]).max()])
            ub = np.array(rate_upper_bounds(law, k)); ubn = np.array(rate_upper_bounds(law, k, use_cap=False))
            cp = np.array(BC["cap"] if interior else BC["cap_end"])
            up_viol += bool(np.any(peak > ub*(1 + 1e-9)) or np.any(peak > ubn*(1 + 1e-9)) or np.any(peak > cp*(1 + 1e-9)))
            if max(law.l[k], law.r[k], abs(law.a[k]), abs(law.c[k])) > 1e-9:
                excess = peak - np.array([1, 0, 0]); room = ub - np.array([1, 0, 0])
                up_ratio = np.maximum(up_ratio, np.where(room > 1e-12, excess/np.maximum(room, 1e-12), 0))
            cap_ratio[interior] = np.maximum(cap_ratio[interior], peak/cp)
    log(f"monotonicity: {n_problems} random problems, {nseg} segments ({n_int} interior), {njoint} joints ({capped} with reduced knot rate): "
        f"segments with non-positive rate: {neg}; below the bound of the theorem: {viol} (below the finer bound used in its proof: {viol_fine}); "
        f"min rate/bound = {worst[1.0]:.6f} on the {count[1.0]} segments with factor 1 and {worst[1/3]:.4f} on the {count[1/3]} segments with factor 1/3; "
        f"smallest rate = {minrate:.2e}")
    log(f"upper rate bounds on the same segments: violations {up_viol}; largest (peak - offset)/(bound - offset) for derivatives 1, 2, 3 of xi: "
        + ", ".join(f"{v:.4f}" for v in up_ratio) + "; largest peak / data-independent constant, interior: "
        + ", ".join(f"{v:.4f}" for v in cap_ratio[True]) + "; end segments: " + ", ".join(f"{v:.4f}" for v in cap_ratio[False]))
    return dict(problems=n_problems, segments=nseg, interior_segments=int(n_int), joints=njoint, joints_with_reduced_rate=int(capped), nonpositive=int(neg),
                below_bound=int(viol), below_finer_bound=int(viol_fine), min_ratio_factor_1=float(worst[1.0]),
                min_ratio_factor_third=float(worst[1/3]), segments_factor_1=count[1.0], segments_factor_third=count[1/3], min_rate=float(minrate),
                upper_bound_violations=int(up_viol), upper_tightness=up_ratio.tolist(),
                peak_over_cap_interior=cap_ratio[True].tolist(), peak_over_cap_end=cap_ratio[False].tolist())


def in_hull(pts, Y, tol=1e-9):
    """Are all rows of Y inside the convex hull of pts?  None if the hull is degenerate."""
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(pts)
    except Exception:
        return None
    scale = np.max(np.linalg.norm(pts - pts.mean(0), axis=1))
    return bool(np.all(hull.equations[:, :-1] @ Y.T + hull.equations[:, -1:] <= tol*max(scale, 1)))


def check_beta_splines(log, n=2000, seed=3):
    """Random cubic Beta-splines with random joint times: kinematic bounds with the Bezier form of the segments,
    enclosure in the hull of the Bezier points, and the closed forms of velocity and acceleration at the joints."""
    rng = np.random.default_rng(seed); nseg = viol = hull_viol = hull_n = 0; ratios = []; joint_err = 0.0; acc_jump = 0.0
    one, zero = np.array([1.0]), np.array([0.0]); x = np.linspace(0, 1, 201); n_ = np.linalg.norm
    for _ in range(n):
        d = int(rng.integers(2, 4)); npts = int(rng.integers(5, 10))
        V = np.cumsum(rng.normal(size=(npts, d))*np.exp(rng.uniform(-1, 1, (npts, 1))), axis=0)
        b1 = float(np.exp(rng.uniform(np.log(0.4), np.log(2.5)))); b2 = float(rng.uniform(-1.5, 20))
        segs = beta_spline_segments(V, b1, b2); N = len(segs)
        T = np.concatenate([[0], np.cumsum(np.exp(rng.uniform(np.log(0.1), np.log(10), N)))])
        tc = G2TimedCurve(segs, T, theta=[0.0, 0.5, 1.0, float(rng.random()), "ends"][int(rng.integers(0, 5))]); law = tc.law
        _, da = tc.knot_jumps()
        for k in range(N):
            p0, d0 = segs[k](zero, 0)[0], segs[k](zero, 1)[0]; p3, d3 = segs[k](one, 0)[0], segs[k](one, 1)[0]
            bz = np.array([p0, p0 + d0/3, p3 - d3/3, p3])
            Vk = 3*max(n_(bz[i+1] - bz[i]) for i in range(3)); Wk = 6*max(n_(bz[i+2] - 2*bz[i+1] + bz[i]) for i in range(2))
            Uk = 6*n_(bz[3] - 3*bz[2] + 3*bz[1] - bz[0])
            Xi, X2, X3 = rate_upper_bounds(law, k); h = law.h[k]
            bound = np.array([Vk*Xi/h, (Wk*Xi**2 + Vk*X2)/h**2, (Uk*Xi**3 + 3*Wk*Xi*X2 + Vk*X3)/h**3])
            out = tc.eval_seg(k, x); peak = np.array([np.linalg.norm(out[o], axis=1).max() for o in (1, 2, 3)])
            nseg += 1; viol += bool(np.any(peak > bound*(1 + 1e-9))); ratios.append(bound/np.maximum(peak, 1e-300))
            r = in_hull(bz, out[0])
            if r is not None: hull_n += 1; hull_viol += (not r)
            if k >= 1:                                   # closed forms at joint k
                nu = law.m[k]/law.w[k]; Dp = law.theta[k]*tc.beta2[k]/(2*tc.beta1[k])
                R = tc.eval_seg(k, zero); v_cf = nu*d0; a_cf = nu**2*(segs[k](zero, 2)[0] - 2*Dp*d0)
                joint_err = max(joint_err, n_(R[1][0] - v_cf)/max(n_(v_cf), 1e-300), n_(R[2][0] - a_cf)/max(n_(a_cf), 1e-300))
        acc_jump = max(acc_jump, da.max()/profile(tc, 100)[3])
    ratios = np.array(ratios); med = np.median(ratios, axis=0); mx = ratios.max(axis=0); mn = ratios.min(axis=0)
    log(f"random Beta-splines: {n} curves, {nseg} segments | kinematic bound violations {viol} | bound/peak median "
        + ", ".join(f"{v:.2f}" for v in med) + " | min " + ", ".join(f"{v:.3f}" for v in mn) + " | max " + ", ".join(f"{v:.1f}" for v in mx)
        + f" | hull tested {hull_n}, violations {hull_viol} | closed forms at the joints: rel. error {joint_err:.1e} | acc jump/peak {acc_jump:.1e}")
    return dict(curves=n, segments=nseg, kinematic_violations=int(viol), bound_over_peak_median=med.tolist(),
                bound_over_peak_min=mn.tolist(), bound_over_peak_max=mx.tolist(), hull_tested=int(hull_n),
                hull_violations=int(hull_viol), joint_closed_form_rel_err=float(joint_err), acc_jump_rel=float(acc_jump))


def check_random_curves(log, n=1000, seed=2):
    """Random G2 curves (a smooth 3-D curve cut at random joints, every piece with its own parameter)."""
    rng = np.random.default_rng(seed); wv = wa = wn = 0.0; minr = np.inf; res = 0.0
    for _ in range(n):
        N = int(rng.integers(3, 8)); uj = np.concatenate([[0], np.cumsum(rng.uniform(0.3, 1.5, N))])
        segs = []
        for j in range(N):
            c = rng.uniform(-0.6, 0.6); d = rng.uniform(-0.3, 0.3)
            segs.append(reparam_segment(space_curve, uj[j], uj[j+1], c, d))
        T = np.concatenate([[0], np.cumsum(np.exp(rng.uniform(np.log(0.2), np.log(3), N)))])
        tc = G2TimedCurve(segs, T, theta=0.5); nv = G2TimedCurve(segs, T, mode="naive")
        dv, da = tc.knot_jumps(); _, _, vmax, amax = profile(tc, 300)
        _, dan = nv.knot_jumps(); _, _, _, amaxn = profile(nv, 300)
        wv = max(wv, dv.max()/vmax); wa = max(wa, da.max()/amax); wn = max(wn, dan.max()/amaxn)
        x = np.linspace(0, 1, 1001); minr = min(minr, min(np.min(tc.law.xi(k, x)[1]) for k in range(N)))
        res = max(res, max(z["curvature"] for z in tc.residuals))
    log(f"random G2 curves: {n} curves | worst vel jump/peak {wv:.1e} | worst acc jump/peak {wa:.1e} "
        f"(without the correction: {wn:.2f}) | smallest xi' {minr:.3f} | worst curvature residual of the input {res:.1e}")
    return dict(curves=n, vel_jump_rel=float(wv), acc_jump_rel=float(wa), acc_jump_rel_naive=float(wn), min_rate=float(minr))


def fd_knot_test(tc, steps=(2e-3, 1e-3, 5e-4)):
    """Independent of the analytic derivatives: one-sided second differences of position across each joint.
    For a C2 trajectory the difference shrinks in proportion to the step; a real jump does not shrink."""
    f = lambda t: tc(np.array([t]))[0][0]; rows = []
    for d in steps:
        rows.append([float(np.linalg.norm((f(Tk+2*d) - 2*f(Tk+d) + f(Tk))/d**2 - (f(Tk) - 2*f(Tk-d) + f(Tk-2*d))/d**2))
                     for Tk in tc.T[1:-1]])
    return rows


# ------------------------------------------------------------------ main
V_BETA = np.array([[0, 0], [1, 2.2], [3, 2.6], [4.2, 0.6], [6, 0.2], [7, 2.4], [9, 3.0], [10, 1.0]], float)
T_BETA = np.array([0.0, 1.0, 1.5, 3.0, 3.6, 5.0])
BETA = (1.6, 8.0)
T_FIG = np.array([0.0, 0.8, 1.6, 3.2, 5.0, 8.0])        # milder times for the figure, so that the jumps are visible at plot scale


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    lines = []
    def log(sv): print(sv); lines.append(sv)
    R = {}

    x = np.linspace(0, 1, 400001)
    R["kernel_B"] = dict(max=float(B(x).max()), d1_min=float(B(x, 1).min()), d1_max=float(B(x, 1).max()),
                         d2_absmax=float(np.abs(B(x, 2)).max()), d3_absmax=float(np.abs(B(x, 3)).max()))
    log("kernel B: " + ", ".join(f"{k}={v:.4f}" for k, v in R["kernel_B"].items()))

    # 1. consistency with the original method: Yuksel's spline has beta2 = 0, so nothing may change
    Pts = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3], [-2, -3], [-3, -4], [-1, -4]], float)
    Ty = np.array([0.0, 2.0, 2.4, 4.4, 4.8, 6.8, 7.2])
    ts = TimedSpline(Pts, Ty)
    segs = [(lambda v, o, k=k: ts.geom(k, v)[o]) for k in range(ts.N)]
    tc = G2TimedCurve(segs, Ty); t = np.linspace(Ty[0], Ty[-1], 6001)
    ref = ts(t); got = tc(t)
    R["yuksel_consistency"] = dict(max_abs_beta2=float(np.max(np.abs(tc.beta2))),
                                   max_diff=[float(np.max(np.abs(ref[o] - got[o]))) for o in range(4)])
    log(f"Yuksel spline through the generic routine: max |beta2| = {R['yuksel_consistency']['max_abs_beta2']:.1e}; "
        f"difference to the original evaluator (pos, vel, acc, jerk) = " + ", ".join(f"{v:.1e}" for v in R['yuksel_consistency']['max_diff']))

    # 2. G2 curves
    uj = np.array([0.0, 0.5, 1.0, 1.5, 2.0]); cw = [0.6, -0.5, 0.4, -0.3]
    par = [reparam_segment(parabola, uj[j], uj[j+1], cw[j], 0.0) for j in range(4)]
    Tp = np.array([0.0, 1.0, 1.4, 3.0, 3.5])
    cases = {"parabola, inconsistent parameters": (par, Tp),
             "cubic Beta-spline (1.6, 8), 2-D": (beta_spline_segments(V_BETA, *BETA), T_BETA),
             "cubic Beta-spline (0.5, -1.5), 2-D": (beta_spline_segments(V_BETA, 0.5, -1.5), T_BETA),
             "cubic Beta-spline (2, 20), 3-D": (beta_spline_segments(np.c_[V_BETA, [0, 1, 0, 2, 1, 3, 2, 4]], 2.0, 20.0), T_BETA)}
    R["curves"] = {}
    for name, (sg, Tt) in cases.items():
        r = {}
        for mode in ("naive", "general"):
            tcm = G2TimedCurve(sg, Tt, mode=mode)
            r[mode] = report(f"{name} [{mode}]", tcm, log)
            r[mode]["fd_check_vel_acc"] = fd_check(tcm)
            r[mode]["fd_knot_test"] = fd_knot_test(tcm)
        log("    second differences across the joints, steps 2e-3, 1e-3, 5e-4:")
        for mode in ("naive", "general"):
            for row in r[mode]["fd_knot_test"]: log(f"      {mode:8s} " + "  ".join(f"{v:9.4f}" for v in row))
        log(f"    derivative formulas vs finite differences (vel, acc): {r['general']['fd_check_vel_acc'][0]:.1e}, {r['general']['fd_check_vel_acc'][1]:.1e}")
        R["curves"][name] = r

    # 3. control: a curve that is only G1 must keep an acceleration jump (the normal part cannot be removed by timing)
    tcg = G2TimedCurve(arc_segments(), np.array([0.0, 1.0, 1.8, 2.5]))
    R["g1_only_control"] = report("two arcs, radius 1 -> 2 (G1 only)", tcg, log)
    spd = np.linalg.norm(tcg.eval_seg(1, np.array([0.0]))[1][0])
    R["g1_only_control"]["expected_jump_speed2_times_curvature_jump"] = float(spd**2*0.5)
    log(f"    expected jump at the first joint = speed^2 x curvature jump = {spd**2*0.5:.6f}; measured {R['g1_only_control']['acc_jump_abs'][0]:.6f}")

    # 4. choice of the split theta (0.5 everywhere is the default; "ends" keeps the two end segments acceleration-free at their joint)
    R["theta"] = {}
    for bname, bb in (("(1.6, 8)", BETA), ("(0.5, -1.5)", (0.5, -1.5))):
        for tname, Tt in (("irregular times", T_BETA), ("mild times", T_FIG)):
            sg = beta_spline_segments(V_BETA, *bb); row = {}
            row["original law (acc. jumps)"] = profile(G2TimedCurve(sg, Tt, mode="naive"))[3]
            for th in (0.0, 0.5, 1.0, "ends"):
                tcm = G2TimedCurve(sg, Tt, theta=th); row[f"theta={th}"] = profile(tcm)[3]
                assert tcm.knot_jumps()[1].max() < 1e-10*row[f"theta={th}"]
            R["theta"][f"Beta-spline {bname}, {tname}"] = row
            log(f"peak acceleration, Beta-spline {bname}, {tname}: " + "; ".join(f"{k} {v:.2f}" for k, v in row.items()))

    # 5. comparison with the arc-length route on the parabola (arc length known in closed form there)
    Lf = lambda u: 0.5*u*np.sqrt(1 + 4*u*u) + 0.25*np.arcsinh(2*u)
    def arc_seg(s0, s1):
        def seg(v, o):
            s = s0 + (s1 - s0)*v; u = np.sqrt(np.maximum(s, 0))                       # Newton inversion of L(u) = s
            for _ in range(60): u = u - (Lf(u) - s)/np.sqrt(1 + 4*u*u)
            g1 = np.sqrt(1 + 4*u*u); us = 1/g1; uss = -4*u/g1**4
            if o == 0: return parabola(u, 0)
            if o == 1: return (s1 - s0)*parabola(u, 1)*us[:, None]
            if o == 2: return (s1 - s0)**2*(parabola(u, 2)*(us**2)[:, None] + parabola(u, 1)*uss[:, None])
        return seg
    arcl = [arc_seg(Lf(uj[j]), Lf(uj[j+1])) for j in range(4)]
    tca = G2TimedCurve(arcl, Tp, nd=2)
    dv, da = tca.knot_jumps(); _, _, va, aa = profile(tca)
    g = R["curves"]["parabola, inconsistent parameters"]["general"]
    R["arclength_route"] = dict(peak_speed=va, peak_acc=aa, acc_jump_rel=float(da.max()/aa), max_abs_beta2=float(np.max(np.abs(tca.beta2))))
    log(f"parabola: arc-length route peak speed {va:.3f}, peak acc {aa:.3f} (acc jump/peak {da.max()/aa:.1e}); "
        f"direct route peak speed {g['peak_speed']:.3f}, peak acc {g['peak_acc']:.3f}")

    # 6. monotonicity and random curves
    BC = bound_constants(); R["bound_constants"] = BC
    log("bound constants: eps = " + ", ".join(f"{v:.6f}" for v in BC["eps"]) + " (attained at x = " + ", ".join(f"{v:.4f}" for v in BC["eps_arg"])
        + "); data-independent caps, interior: " + ", ".join(f"{v:.6f}" for v in BC["cap"]) + "; end segments: " + ", ".join(f"{v:.4f}" for v in BC["cap_end"]))
    log("   caps attained at " + "; ".join(str(v) for v in BC["cap_arg"]))
    R["monotone"] = check_monotone(log)
    R["random_curves"] = check_random_curves(log)
    R["beta_splines"] = check_beta_splines(log)

    R["figure"] = make_figure()
    log(f"figure: times {R['figure']['times']}; acceleration jumps with the original law: " + ", ".join(f"{v:.2f}" for v in R['figure']['acc_jumps_original_law'])
        + f"; peak acceleration {R['figure']['peak_acc_original_law']:.2f} (original law), {R['figure']['peak_acc_generalized']:.2f} (generalized)")
    json.dump(R, open(os.path.join(HERE, "results", "g2_extension.json"), "w"), indent=1)
    open(os.path.join(HERE, "results", "g2_extension_log.txt"), "w").write("\n".join(lines) + "\n")


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#999999", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    segs = beta_spline_segments(V_BETA, *BETA)
    gen = G2TimedCurve(segs, T_FIG); nai = G2TimedCurve(segs, T_FIG, mode="naive")
    fig = plt.figure(figsize=(6.9, 5.3)); gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1, 1], hspace=0.42)
    a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1]); c = fig.add_subplot(gs[2], sharex=b)

    def pieces(tc, f):
        """(t, values) per segment, so that a jump at a joint is not joined by a line"""
        for k in range(tc.N):
            x = np.linspace(0, 1, 600)
            yield tc.T[k] + tc.law.h[k]*x, f(tc, k, x)

    def panel_label(ax, sv):
        ax.text(0.0, 1.04, sv, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")

    t = np.linspace(T_FIG[0], T_FIG[-1], 3000); C = gen(t)[0]
    a.plot(V_BETA[:, 0], V_BETA[:, 1], color="#bdbdbd", lw=0.6, ls=(0, (3, 2)), marker="s", ms=3, mfc="white", mec="#999999", zorder=1)
    a.plot(C[:, 0], C[:, 1], color=BLUE, zorder=2)
    J = gen(T_FIG)[0]
    a.plot(J[:, 0], J[:, 1], "o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=3)
    off = [(15, -10), (0, 8), (17, 5), (0, -13), (-18, 2), (0, 8)]
    for k, (px, py) in enumerate(J):
        a.annotate(f"$T_{k}$ = {T_FIG[k]:g}", (px, py), xytext=off[k], textcoords="offset points", ha="center", fontsize=7, color=INK2)
    a.set_aspect("equal"); a.set_xlabel("x"); a.set_ylabel("y"); a.set_ylim(-0.5, 3.6); panel_label(a, "(a)")

    tang = lambda tc, k, x: (lambda o: np.sum(o[1]*o[2], axis=1)/np.linalg.norm(o[1], axis=1))(tc.eval_seg(k, x))
    for i, (tt, v) in enumerate(pieces(nai, tang)): b.plot(tt, v, color=ORANGE, lw=1.2, ls=(0, (4, 1.5)), label="original law (zero $\\ddot{s}$ at the joints)" if i == 0 else None)
    for i, (tt, v) in enumerate(pieces(gen, tang)): b.plot(tt, v, color=BLUE, label="generalized law" if i == 0 else None)
    b.set_ylabel("tangential acceleration"); b.legend(loc="lower right", ncol=1, handlelength=1.6); panel_label(b, "(b)")

    sdd = lambda tc, k, x: tc.law.w[k]*tc.law.xi(k, x)[2]/tc.law.h[k]**2
    for tt, v in pieces(nai, sdd): c.plot(tt, v, color=ORANGE, lw=1.2, ls=(0, (4, 1.5)))
    for tt, v in pieces(gen, sdd): c.plot(tt, v, color=BLUE)
    c.set_ylabel(r"parameter acceleration $\ddot{s}$"); c.set_xlabel("time $t$"); panel_label(c, "(c)")
    for ax in (b, c):
        for Tk in T_FIG: ax.axvline(Tk, color="#bdbdbd", lw=0.5, zorder=0.5)
    plt.setp(b.get_xticklabels(), visible=False)
    fig.align_ylabels([b, c])
    os.makedirs(os.path.join(HERE, "preview"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "preview", "fig_g2.png"), dpi=200)
    figs = os.path.join(HERE, "figures")
    if os.path.isfile(os.path.join(HERE, "figures_dir.txt")):
        figs = os.path.join(HERE, open(os.path.join(HERE, "figures_dir.txt")).read().strip())
    os.makedirs(figs, exist_ok=True)
    fig.savefig(os.path.join(figs, "fig_g2.pdf"))
    plt.close(fig)
    dv, da = nai.knot_jumps()
    return dict(times=T_FIG.tolist(), acc_jumps_original_law=da.tolist(), peak_acc_original_law=profile(nai)[3],
                acc_jump_generalized=float(gen.knot_jumps()[1].max()), peak_acc_generalized=profile(gen)[3])


if __name__ == "__main__":
    main()
