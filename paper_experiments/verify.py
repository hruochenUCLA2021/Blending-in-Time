"""Numerical verification of every claim made in the paper.  Run:  python3 verify.py
Writes results/verify.json (numbers quoted in the manuscript)."""
import sys, os, io, json, contextlib
import numpy as np
from scipy.spatial import ConvexHull
import matplotlib; matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reference_code", "line_interpolation"))
import C2_interpolation_spline_v3_good_job_version_v2_old as REF     # the author's reference implementation
from timelaw import TimedSpline, constants, seg_consts, A, PI

R = {}
K = constants(); k1, k2, k3 = K["kappa1"], K["kappa2"], K["kappa3"]
g2, g3 = K["gamma2"], K["gamma3"]
R["constants"] = {k: float(v) for k, v in K.items()}
R["constants"]["kappa1_exact"] = 3*PI/8 - 0.25
R["constants"]["kappa3_exact"] = 6 + 4.5*PI**2
R["constants"]["gamma3_exact"] = 1.5*PI**2

EX2 = (np.array([[1, 0], [0, 1], [-1, 0], [-1, -3], [-2, -3], [-3, -4], [-1, -4]], float),
       np.array([-0.5, 1.0, 2.5, 4.0, 4.5, 6.0, 7.5]))
EX3 = (np.array([[0, 0, 1], [1, 3, 2], [-1, 0, 3], [3, 1, 4], [4, 0, 1.1], [5, 1, 1.213], [6, 1.5, 2.213]], float),
       np.array([-1, 2, 5, 8, 10, 12, 15], float))

# ---- 1. agreement with the reference implementation ---------------------------------
def ref_sample(P, T, dt):
    sp = REF.C2SplineInterpolation(P, circle_join=False)
    with contextlib.redirect_stdout(io.StringIO()):
        Y = sp.get_curve_sample_in_time(T, dt)
    return sp.get_curve_global_parameter_in_time(), Y, np.array(sp.s)

R["agreement"] = {}
for name, (P, T) in (("planar7", EX2), ("spatial7", EX3)):
    tt, Y, s_ref = ref_sample(P, T, 0.01)
    ts = TimedSpline(P, T)
    err = np.abs(ts(tt)[0] - Y).max()
    R["agreement"][name] = dict(max_abs_position_error=float(err), samples=int(len(tt)),
                                max_abs_knot_error=float(np.abs(ts.s - s_ref).max()))
    print(f"[1] {name}: max |closed form - reference code| = {err:.2e}   (s knots diff {np.abs(ts.s - s_ref).max():.1e})")

# ---- 2. analytic derivatives vs finite differences ----------------------------------
P, T = EX2; ts = TimedSpline(P, T)
t = np.linspace(T[0], T[-1], 4001)[1:-1]
t = t[np.min(np.abs(t[:, None] - T[None, :]), axis=1) > 2e-3]
hfd = 1e-4
C0, C1, C2, C3 = ts(t)
fd1 = (ts(t+hfd)[0] - ts(t-hfd)[0])/(2*hfd)
fd2 = (ts(t+hfd)[1] - ts(t-hfd)[1])/(2*hfd)
fd3 = (ts(t+hfd)[2] - ts(t-hfd)[2])/(2*hfd)
R["fd_check"] = dict(vel=float(np.abs(fd1-C1).max()), acc=float(np.abs(fd2-C2).max()), jerk=float(np.abs(fd3-C3).max()))
print("[2] analytic vs finite-difference derivative error:", R["fd_check"])

# ---- 3. one-sided limits at the via-points ------------------------------------------
eps = 1e-9
jump = []
for k in range(1, ts.N):
    L = ts(np.array([T[k]-eps])); Rr = ts(np.array([T[k]+eps]))
    sL = ts.param(np.array([T[k]-eps])); sR = ts.param(np.array([T[k]+eps]))
    jump.append(dict(T=float(T[k]), pos=float(np.linalg.norm(L[0]-Rr[0])), vel=float(np.linalg.norm(L[1]-Rr[1])),
                     acc=float(np.linalg.norm(L[2]-Rr[2])), jerk=float(np.linalg.norm(L[3]-Rr[3])),
                     jerk_left=float(np.linalg.norm(L[3])), jerk_right=float(np.linalg.norm(Rr[3])),
                     sdot=float(sR[1][0]), sdot_pred=float(min(ts.mu[k-1], ts.mu[k])), sddot=float(max(abs(sL[2][0]), abs(sR[2][0]))),
                     interp_err=float(np.linalg.norm(ts(np.array([T[k]]))[0][0]-P[k]))))
R["knot_limits"] = jump
for j in jump: print("[3] T=%.2f  jumps: pos %.1e vel %.1e acc %.1e jerk %.3g | sdot %.6f (pred %.6f) |sddot| %.1e" %
                     (j["T"], j["pos"], j["vel"], j["acc"], j["jerk"], j["sdot"], j["sdot_pred"], j["sddot"]))

# ---- 3b. ablation: sampled jump of velocity / acceleration vs dt (reference code and mismatched pairings)
def fd_jumps(sampler, T, dts):
    out = []
    for dt in dts:
        tt, Y = sampler(dt)
        v = np.diff(Y, axis=0)/dt; a = np.diff(Y, 2, axis=0)/dt**2
        jv = max(np.linalg.norm(v[np.argmin(abs(tt[:-1]-Tk))+3] - v[np.argmin(abs(tt[:-1]-Tk))-3]) for Tk in T[1:-1])
        ja = max(np.linalg.norm(a[np.argmin(abs(tt[1:-1]-Tk))+3] - a[np.argmin(abs(tt[1:-1]-Tk))-3]) for Tk in T[1:-1])
        out.append((dt, float(jv), float(ja)))
    return out
def sampler_ref(dt):
    tt, Y, _ = ref_sample(P, T, dt); return tt, Y
def sampler_uniform_s(dt):     # Yuksel's remap but with uniform knots s_k = k  (inconsistent pairing)
    sp = REF.C2SplineInterpolation(P, circle_join=False); sp.s = [float(i) for i in range(len(P))]
    with contextlib.redirect_stdout(io.StringIO()): Y = sp.get_curve_sample_in_time(T, dt)
    return sp.get_curve_global_parameter_in_time(), Y
dts = (4e-3, 2e-3, 1e-3, 5e-4)
R["ablation"] = dict(reference=fd_jumps(sampler_ref, T, dts), uniform_knots=fd_jumps(sampler_uniform_s, T, dts))
for nm, rows in R["ablation"].items():
    print("[3b] %-14s" % nm, "  ".join("dt=%g: dv=%.4f da=%.3f" % r for r in rows))

# ---- 4. randomised test of the theorems ---------------------------------------------
def in_hull(pts4, Y, tol=1e-9):
    span = pts4 - pts4.mean(0)
    scale = np.abs(span).max()
    try:
        hull = ConvexHull(pts4)
    except Exception:
        return None                                   # degenerate (flat) hull: skip
    return bool(np.all(hull.equations[:, :-1] @ Y.T + hull.equations[:, -1:] <= tol*max(scale, 1)))

rng = np.random.default_rng(2026)
ntrial = 10000; x = np.linspace(0, 1, 201)
stat = dict(min_xi_x=np.inf, max_xi_x_over_bound=0.0, min_margin_lower=np.inf, viol=0, hull_viol=0, hull_tested=0,
            interp=0.0, segs=0, max_gap_ratio=0.0)
ratio = {"vel": [], "acc": [], "jerk": []}; sratio = {"k1": [], "k2": [], "k3": []}
slab_viol = 0; chord8_viol = 0; max_chord_ratio = 0.0; progress_viol = 0
ratio_int = {"vel": [], "acc": [], "jerk": []}
for trial in range(ntrial):
    dim = int(rng.integers(2, 4)); n = int(rng.integers(3, 9))
    Pts = np.cumsum(rng.normal(size=(n, dim))*np.exp(rng.uniform(-1.5, 1.5, (n, 1))), axis=0)
    gaps = np.exp(rng.uniform(np.log(0.1), np.log(10), n-1)); T = np.concatenate([[0], np.cumsum(gaps)])
    try:
        ts = TimedSpline(Pts, T)
    except ValueError:
        continue
    stat["max_gap_ratio"] = max(stat["max_gap_ratio"], gaps.max()/gaps.min())
    stat["interp"] = max(stat["interp"], float(np.abs(ts(T)[0] - Pts).max()))
    for k in range(ts.N):
        h = ts.h[k]; al, be = ts.al[k], ts.be[k]; rho = max(al, be); interior = 0 < k < ts.N-1
        X = ts.xi(k, x)
        c1, c2, c3 = (k1, k2, k3) if interior else (2.0, 6.0, 6.0)
        lo, hi = 1 - rho, 1 + c1*rho
        stat["min_xi_x"] = min(stat["min_xi_x"], X[1].min())
        stat["min_margin_lower"] = min(stat["min_margin_lower"], (X[1].min() - lo))
        ok = X[1].min() >= lo - 1e-12 and X[1].max() <= hi + 1e-12 and np.abs(X[2]).max() <= c2*rho + 1e-10 \
             and np.abs(X[3]).max() <= c3*rho + 1e-9 and X[0].min() >= -1e-12 and X[0].max() <= 1 + 1e-12
        if rho > 1e-3 and interior:
            sratio["k1"].append((X[1].max()-1)/(c1*rho)); sratio["k2"].append(np.abs(X[2]).max()/(c2*rho)); sratio["k3"].append(np.abs(X[3]).max()/(c3*rho))
        V, W, U = seg_consts(ts, k)
        bv = V*hi/h; ba = (W*hi**2 + V*c2*rho)/h**2; bj = (U*hi**3 + 3*W*hi*c2*rho + V*c3*rho)/h**3
        C = ts(T[k] + h*x[1:-1])
        mv, ma, mj = (np.linalg.norm(C[o], axis=1).max() for o in (1, 2, 3))
        ok = ok and mv <= bv*(1+1e-9) and ma <= ba*(1+1e-9) and mj <= bj*(1+1e-9) + 1e-12
        ratio["vel"].append(bv/mv); ratio["acc"].append(ba/ma)
        if mj > 1e-12: ratio["jerk"].append(bj/mj)
        if interior:
            ratio_int["vel"].append(bv/mv); ratio_int["acc"].append(ba/ma); ratio_int["jerk"].append(bj/mj)
        stat["viol"] += (not ok); stat["segs"] += 1
        # geometric containment: hull of {p_k, p_{k+1}, q+, q-}
        Y = ts.geom(k, x)[0]
        pk, pk1 = Pts[k], Pts[k+1]
        corners = [pk, pk1]
        if k >= 1:       corners.append((1-ts.ti[k])*ts.b[k] + ts.ti[k]*pk1)
        if k <= ts.N-2:  corners.append((1-ts.ti[k+1])*pk + ts.ti[k+1]*ts.b[k+1])
        corners = np.array(corners)
        if len(corners) == 4 and dim == len(corners)-2 or (len(corners) == 4 and dim == 3):
            r = in_hull(corners, Y)
            if r is not None:
                stat["hull_tested"] += 1; stat["hull_viol"] += (not r)
        # Yuksel's slab and chord-distance properties (Theorems A.1/A.2 of his paper)
        dvec = pk1 - pk; L = np.linalg.norm(dvec); prog = (Y - pk) @ dvec/L**2
        slab_viol += (prog.min() < -1e-9 or prog.max() > 1 + 1e-9)
        progress_viol += ((C[1] @ dvec).min() <= 0)          # velocity component along the chord stays positive
        dist = np.linalg.norm((Y - pk) - prog[:, None]*dvec, axis=1).max()/L
        max_chord_ratio = max(max_chord_ratio, dist); chord8_viol += (dist > 0.125 + 1e-9)
R["random"] = dict(trials=ntrial, segments=stat["segs"], violations=int(stat["viol"]), max_gap_ratio=float(stat["max_gap_ratio"]),
                   min_xi_x=float(stat["min_xi_x"]), min_margin_over_lower_bound=float(stat["min_margin_lower"]),
                   max_interp_err=stat["interp"], hull_tested=int(stat["hull_tested"]), hull_violations=int(stat["hull_viol"]),
                   slab_violations=int(slab_viol), chord_progress_violations=int(progress_viol),
                   bound_over_actual_interior={k: dict(n=len(v), median=float(np.median(v)), p95=float(np.percentile(v, 95)), min=float(np.min(v)), max=float(np.max(v))) for k, v in ratio_int.items()}, chord_over_8_violations=int(chord8_viol), max_chord_distance_ratio=float(max_chord_ratio),
                   bound_over_actual={k: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), min=float(np.min(v)), max=float(np.max(v))) for k, v in ratio.items()},
                   timelaw_actual_over_bound={k: dict(median=float(np.median(v)), max=float(np.max(v))) for k, v in sratio.items()})
print("[4]", json.dumps(R["random"], indent=1))

# ---- 5. rest-to-rest end conditions ---------------------------------------------------
P, T = EX2
tr = TimedSpline(P, T, rest_to_rest=True)
ends = tr(np.array([T[0], T[-1]])); mid = tr(np.array([T[1]-1e-9, T[1]+1e-9, T[-2]-1e-9, T[-2]+1e-9]))
tt = np.linspace(T[0], T[-1], 20001)
sd = tr.param(tt)[1]
R["rest_to_rest"] = dict(end_speed=float(np.linalg.norm(ends[1], axis=1).max()), end_acc=float(np.linalg.norm(ends[2], axis=1).max()),
                         interp_err=float(np.abs(tr(T)[0]-P).max()),
                         jump_vel=float(max(np.linalg.norm(mid[1][0]-mid[1][1]), np.linalg.norm(mid[1][2]-mid[1][3]))),
                         jump_acc=float(max(np.linalg.norm(mid[2][0]-mid[2][1]), np.linalg.norm(mid[2][2]-mid[2][3]))))
print("[5]", R["rest_to_rest"])

# ---- 6. uniform time scaling -----------------------------------------------------------
c = 2.5; t0 = np.linspace(T[0]+0.01, T[-1]-0.01, 500)
a_, b_ = TimedSpline(P, T)(t0), TimedSpline(P, c*T)(c*t0)
R["time_scaling"] = dict(vel=float(np.abs(a_[1] - c*b_[1]).max()), acc=float(np.abs(a_[2] - c**2*b_[2]).max()), jerk=float(np.abs(a_[3] - c**3*b_[3]).max()))
print("[6]", R["time_scaling"])


# ---- 7. closed-form identities quoted in the paper -------------------------------------
worst = dict(via_vel=0.0, via_acc=0.0, e_identity=0.0, jerk_right=0.0, jerk_left=0.0)
for (P, T) in (EX2, EX3):
    ts = TimedSpline(P, T); N = ts.N
    for k in range(1, N):
        tk = ts.ti[k]; rate = min(tk/ts.h[k-1], (1-tk)/ts.h[k])
        Fp = 2*((1-tk)*(ts.b[k]-P[k-1]) + tk*(P[k+1]-ts.b[k]))
        C = ts(np.array([T[k]]))
        worst["via_vel"] = max(worst["via_vel"], float(np.abs(C[1][0] - Fp*rate).max()))
        worst["via_acc"] = max(worst["via_acc"], float(np.abs(C[2][0] - 2*ts.d[k]*rate**2).max()))
    for k in range(1, N-1):
        tk, tk1 = ts.ti[k], ts.ti[k+1]
        qp = (1-tk)*ts.b[k] + tk*P[k+1]; qm = (1-tk1)*P[k] + tk1*ts.b[k+1]
        e = tk1**2*ts.d[k+1] - (1-tk)**2*ts.d[k]
        worst["e_identity"] = max(worst["e_identity"], float(np.abs(e - 2*(qp-qm)).max()))
        X = ts.xi(k, np.array([0.0, 1.0]))[3]
        worst["jerk_right"] = max(worst["jerk_right"], abs(X[0] - ((6+1.5*PI**2)*ts.al[k] + 3*PI**2*ts.be[k])))
        worst["jerk_left"] = max(worst["jerk_left"], abs(X[1] - (3*PI**2*ts.al[k] + (6+1.5*PI**2)*ts.be[k])))
R["identities_max_abs_error"] = worst
print("[7]", worst)

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
np.savez(os.path.join(HERE, "results", "tightness.npz"), **{k: np.array(v) for k, v in ratio_int.items()})
json.dump(R, open(os.path.join(HERE, "results", "verify.json"), "w"), indent=1)
