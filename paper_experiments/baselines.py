"""Alternative time-laws s(t) through the same knots (T_k, s_k): C2 cubic splines (global, not monotone) and
PCHIP / Fritsch-Carlson (local, monotone, only C1).  Writes results/baselines.json."""
import os, json, numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from timelaw import TimedSpline
HERE = os.path.dirname(os.path.abspath(__file__))
EX_P = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3], [-2, -3], [-3, -4], [-1, -4]], float)
EX_T = np.array([-0.5, 1.0, 2.5, 4.0, 4.5, 6.0, 7.5])

def laws(ts):
    T, s = ts.T, ts.s
    return dict(natural=CubicSpline(T, s, bc_type="natural"), notaknot=CubicSpline(T, s, bc_type="not-a-knot"),
                pchip=PchipInterpolator(T, s))

def analyse(ts, n=400):
    T = ts.T; out = {}
    tt = np.concatenate([np.linspace(T[k], T[k+1], n, endpoint=False) for k in range(ts.N)] + [[T[-1]]])
    sd = ts.param(tt)[1]
    out["ours"] = dict(min_sdot=float(sd.min()), acc_jump=0.0)
    for nm, f in laws(ts).items():
        sd = f(tt, 1)
        e = 1e-9*(T[-1]-T[0])
        jump = max(abs(f(Tk+e, 2) - f(Tk-e, 2)) for Tk in T[1:-1])
        scale = np.max(np.abs(f(tt, 2))) + 1e-300
        out[nm] = dict(min_sdot=float(sd.min()), acc_jump=float(jump), acc_jump_rel=float(jump/scale))
    return out

EX_T2 = np.array([0.0, 2.0, 2.4, 4.4, 4.8, 6.8, 7.2])          # stress timing: alternating long / short gaps
R = {"example": analyse(TimedSpline(EX_P, EX_T)), "stress_example": analyse(TimedSpline(EX_P, EX_T2))}
print(json.dumps(R, indent=1))
def campaign(lo, hi, seed, ntrial=10000):
    rng = np.random.default_rng(seed)
    rev = dict(natural=0, notaknot=0, pchip=0, ours=0); stall = dict(rev); tot = 0; rel = []
    for trial in range(ntrial):
        dim = int(rng.integers(2, 4)); n = int(rng.integers(3, 9))
        Pts = np.cumsum(rng.normal(size=(n, dim))*np.exp(rng.uniform(-1.5, 1.5, (n, 1))), axis=0)
        gaps = np.exp(rng.uniform(np.log(lo), np.log(hi), n-1)); T = np.concatenate([[0], np.cumsum(gaps)])
        try: ts = TimedSpline(Pts, T)
        except ValueError: continue
        a = analyse(ts, 100); tot += 1; tol = 1e-12*ts.mu.max()
        for k in rev:
            rev[k] += a[k]["min_sdot"] < -tol; stall[k] += abs(a[k]["min_sdot"]) <= tol
        rel.append(a["pchip"]["acc_jump_rel"])
    return dict(trials=tot, gap_range=[lo, hi], reversing_fraction={k: v/tot for k, v in rev.items()},
                stalling_fraction={k: v/tot for k, v in stall.items()},
                pchip_rel_acc_jump=dict(median=float(np.median(rel)), p10=float(np.percentile(rel, 10))))
R["random_wide"] = campaign(0.1, 10, 2026)
R["random_mild"] = campaign(0.5, 2, 2027)
print(json.dumps({k: R[k] for k in ("random_wide", "random_mild")}, indent=1))
json.dump(R, open(os.path.join(HERE, "results", "baselines.json"), "w"), indent=1)
