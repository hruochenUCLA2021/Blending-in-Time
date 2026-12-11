"""Generate the figures of the paper (all except the G2 figure, which g2_extension.py writes).
Run:  python3 make_figures.py
PDFs go to ./figures/, PNG previews to ./preview/.  If the optional local file figures_dir.txt exists, the
PDFs go to the folder named in it instead (a path relative to this folder, e.g. the figure folder of the manuscript)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.interpolate import CubicSpline, PchipInterpolator
from timelaw import TimedSpline, kinematic_bounds, A, KAPPA1

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
if os.path.isfile(os.path.join(HERE, "figures_dir.txt")):
    OUT = os.path.join(HERE, open(os.path.join(HERE, "figures_dir.txt")).read().strip())
PRE = os.path.join(HERE, "preview")
os.makedirs(OUT, exist_ok=True); os.makedirs(PRE, exist_ok=True)

# palette (validated: categorical slots 1-3, all-pairs CVD-safe; blues ramp for ordered levels)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUES = ["#84b9f3", "#257de0", "#0f4a96"]
INK, INK2, GRID, FILL = "#191919", "#666666", "#e4e4e4", "#cce3fd"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#999999", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

P = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3], [-2, -3], [-3, -4], [-1, -4]], float)
T = np.array([-0.5, 1.0, 2.5, 4.0, 4.5, 6.0, 7.5])
T_STRESS = np.array([0.0, 2.0, 2.4, 4.4, 4.8, 6.8, 7.2])
ts = TimedSpline(P, T)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(PRE, name + ".png"), dpi=200)
    plt.close(fig)


def panel_label(ax, s):
    ax.text(0.0, 1.03, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")


def knot_lines(ax, T):
    for Tk in T:
        ax.axvline(Tk, color="#bdbdbd", lw=0.5, zorder=0.5)


# ------------------------------------------------------------------ Fig. 1: overview
def fig_overview():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.0), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.22})
    tt = np.linspace(T[0], T[-1], 3000)
    C = ts(tt)[0]
    a.plot(P[:, 0], P[:, 1], color="#bdbdbd", lw=0.6, ls=(0, (3, 2)), zorder=1)
    a.plot(C[:, 0], C[:, 1], color=BLUE, lw=1.6, zorder=2)
    tick = np.arange(T[0], T[-1] + 1e-9, 0.125)
    Ct = ts(tick)[0]
    a.plot(Ct[:, 0], Ct[:, 1], ls="none", marker="o", ms=2.2, mfc="white", mec=BLUE, mew=0.7, zorder=3)
    a.plot(P[:, 0], P[:, 1], ls="none", marker="o", ms=4.2, mfc=INK, mec="white", mew=0.8, zorder=4)
    off = [(8, 2), (2, 8), (-9, 2), (9, 3), (-3, 8), (-9, -1), (9, -1)]
    for k, (p, o) in enumerate(zip(P, off)):
        a.annotate(rf"$p_{k}$" + "\n" + rf"$T_{k}={T[k]:g}$", p, xytext=(o[0]*1.6, o[1]*1.6), textcoords="offset points",
                   ha="center" if abs(o[0]) < 5 else ("left" if o[0] > 0 else "right"), va="center", fontsize=7, linespacing=1.1)
    a.set_aspect("equal"); a.set_xlabel("x"); a.set_ylabel("y")
    a.set_xlim(-4.9, 2.9); a.set_ylim(-4.9, 1.9)
    panel_label(a, "(a) path and timed samples")

    # time-law
    for k in range(1, ts.N):
        tl = np.linspace(T[k-1], T[k+1], 200)
        m_lo, m_hi = ts.mu[k-1], ts.mu[k]
        x = tl - T[k]
        if m_lo <= m_hi:
            sig = ts.s[k] + m_lo*x + np.where(x > 0, (m_hi - m_lo)*x**3/ts.h[k]**2, 0)
        else:
            sig = ts.s[k] + m_hi*x + np.where(x < 0, (m_lo - m_hi)*x**3/ts.h[k-1]**2, 0)
        b.plot(tl, sig, color=ORANGE, lw=0.9, ls=(0, (4, 2)), zorder=2)
    b.plot(tt, ts.param(tt)[0], color=BLUE, lw=1.7, zorder=3)
    b.plot(T, ts.s, ls="none", marker="o", ms=4.2, mfc=INK, mec="white", mew=0.8, zorder=4)
    for k in range(ts.N + 1):
        b.annotate(rf"$(T_{k},s_{k})$", (T[k], ts.s[k]), xytext=(4, -9), textcoords="offset points", fontsize=7)
    b.annotate(r"time-law $s(t)$", (5.35, ts.param(np.array([5.35]))[0][0]), xytext=(-62, 16), textcoords="offset points",
               fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    b.annotate(r"three-point laws $\sigma_k$", (3.05, 1.42), xytext=(-74, 30), textcoords="offset points", fontsize=7.5, color=INK,
               arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7))
    knot_lines(b, T)
    b.set_xlabel("time t"); b.set_ylabel("global parameter s")
    b.set_xlim(T[0] - 0.2, T[-1] + 0.9); b.set_ylim(-0.35, 4.1)
    panel_label(b, "(b) time-law through the knots")
    save(fig, "fig_overview")


# ------------------------------------------------------------------ Fig. 2: the local time-law family
def fig_kernel():
    x = np.linspace(0, 1, 600)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.5), sharey=True, gridspec_kw={"wspace": 0.08})
    rhos = [0.3, 0.6, 0.9]
    for rho, col in zip(rhos, BLUES):
        y = 1 - rho*A(x, 1) - rho*A(1 - x, 1)
        a.plot(x, y, color=col)
        a.text(0.025, y[0] + 0.04, rf"$\rho={rho}$", ha="left", va="bottom", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.6))
        y2 = 1 - rho*A(x, 1)
        b.plot(x, y2, color=col)
        b.text(0.025, y2[0] + 0.04, rf"$\rho={rho}$", ha="left", va="bottom", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.6))
    a.axhline(1 + KAPPA1*0.9, color=INK2, lw=0.7, ls=(0, (2, 2)))
    a.text(0.98, 1 + KAPPA1*0.9 + 0.03, r"upper bound $1+\kappa_1\rho$ for $\rho=0.9$", fontsize=7, color=INK2, ha="right")
    for ax in (a, b):
        ax.axhline(1, color="#999999", lw=0.6)
        ax.axhline(0.1, color=INK2, lw=0.7, ls=(0, (2, 2)))
        ax.set_xlabel(r"local time $x=(t-T_k)/h_k$"); ax.set_xlim(0, 1); ax.set_ylim(0, 2.05)
    a.text(0.5, 0.125, r"lower bound $1-\rho$ for $\rho=0.9$", fontsize=7, color=INK2, ha="center")
    b.text(0.98, 0.125, r"lower bound $1-\rho$ for $\rho=0.9$", fontsize=7, color=INK2, ha="right")
    a.set_ylabel(r"normalised parameter speed $\xi'(x)$")
    panel_label(a, r"(a) both neighbours slower, $\ell_k=r_k=\rho$")
    panel_label(b, r"(b) previous segment slower, $\ell_k=\rho$, $r_k=0$")
    save(fig, "fig_kernel")


# ------------------------------------------------------------------ Fig. 3: kinematics of the example with bounds
def fig_kinematics():
    fig, axs = plt.subplots(3, 1, figsize=(6.9, 4.6), sharex=True, gridspec_kw={"hspace": 0.16})
    names = [r"speed $\Vert\dot C\Vert$", r"acceleration $\Vert\ddot C\Vert$", r"jerk $\Vert\dddot C\Vert$"]
    for k in range(ts.N):
        tt = np.linspace(T[k], T[k+1], 600)[1:-1] if 0 < k < ts.N-1 else np.linspace(T[k], T[k+1], 600)
        tt = np.linspace(T[k] + 1e-9, T[k+1] - 1e-9, 600)
        C = ts(tt); bnd = kinematic_bounds(ts, k)
        for o, ax in enumerate(axs):
            ax.plot(tt, np.linalg.norm(C[o+1], axis=1), color=BLUE, lw=1.5, zorder=3)
            ax.plot([T[k], T[k+1]], [bnd[o], bnd[o]], color=INK2, lw=0.9, ls=(0, (4, 2)), zorder=2)
    for o, ax in enumerate(axs):
        knot_lines(ax, T); ax.set_ylabel(names[o]); ax.set_yscale("log" if o > 0 else "linear")
    axs[1].set_ylim(0.05, 120); axs[2].set_ylim(0.05, 4000); axs[0].set_ylim(0, 7.2)
    from matplotlib.lines import Line2D
    axs[0].legend([Line2D([], [], color=BLUE, lw=1.5), Line2D([], [], color=INK2, lw=0.9, ls=(0, (4, 2)))],
                  ["exact value", "per-segment bound"], loc="upper left", handlelength=2.4, borderaxespad=0.6)
    axs[2].set_xlabel("time t"); axs[2].set_xlim(T[0], T[-1])
    sec = axs[0].secondary_xaxis("top"); sec.set_xticks(T); sec.set_xticklabels([rf"$T_{k}$" for k in range(len(T))])
    sec.tick_params(length=0, pad=1); sec.spines["top"].set_visible(False)
    save(fig, "fig_kinematics")


# ------------------------------------------------------------------ Fig. 4: alternative time-laws on the same knots
def fig_baselines():
    t2 = TimedSpline(P, T_STRESS)
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.9, 3.9), sharex=True, gridspec_kw={"hspace": 0.14})
    tt = np.concatenate([np.linspace(T_STRESS[k] + 1e-9, T_STRESS[k+1] - 1e-9, 400) for k in range(t2.N)])
    nat = CubicSpline(T_STRESS, t2.s, bc_type="natural"); pch = PchipInterpolator(T_STRESS, t2.s)
    ours = t2.param(tt)

    def seg_plot(ax, y, **kw):
        y = y.copy().reshape(t2.N, 400); x = tt.reshape(t2.N, 400)
        for k in range(t2.N):
            ax.plot(x[k], y[k], **({**kw, "label": kw.get("label") if k == 0 else None}))
    seg_plot(a, nat(tt, 1), color=ORANGE, lw=1.3, ls=(0, (5, 2)), label=r"$C^2$ cubic spline (natural)")
    seg_plot(a, pch(tt, 1), color=AQUA, lw=1.3, ls=(0, (1, 1.2)), label="monotone cubic (PCHIP)")
    seg_plot(a, ours[1], color=BLUE, lw=1.7, label="proposed time-law")
    seg_plot(b, nat(tt, 2), color=ORANGE, lw=1.3, ls=(0, (5, 2)))
    seg_plot(b, pch(tt, 2), color=AQUA, lw=1.3, ls=(0, (1, 1.2)))
    seg_plot(b, ours[2], color=BLUE, lw=1.7)
    for ax in (a, b):
        knot_lines(ax, T_STRESS); ax.axhline(0, color="#777777", lw=0.7)
    a.set_ylabel(r"parameter speed $\dot s$"); b.set_ylabel(r"parameter acceleration $\ddot s$"); b.set_xlabel("time t")
    a.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.2), columnspacing=1.4, handlelength=2.6, borderaxespad=0)
    msk = (tt > 5) & (tt < 6.5); i = np.flatnonzero(msk)[np.argmin(nat(tt[msk], 1))]
    a.annotate(r"reversal ($\dot s<0$)", (tt[i], nat(tt, 1)[i]), xytext=(0, 34), textcoords="offset points", fontsize=7.5,
               arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7), va="bottom", ha="center")
    a.set_ylim(-0.6, 5.4)
    b.annotate("jump at the via-points", (T_STRESS[3] + 0.004, float(pch(T_STRESS[3] + 1e-6, 2))), xytext=(3.4, 17), textcoords="data",
               fontsize=7.5, arrowprops=dict(arrowstyle="-", color=AQUA, lw=0.7), ha="center", va="center")
    a.set_xlim(T_STRESS[0], T_STRESS[-1])
    save(fig, "fig_baselines")


# ------------------------------------------------------------------ Fig. 5: local containment
def fig_hull():
    fig, ax = plt.subplots(figsize=(3.6, 3.5))
    xi = np.linspace(0, 1, 200)
    for k in range(ts.N):
        pk, pk1 = P[k], P[k+1]; corners = [pk]
        qp = (1 - ts.ti[k])*ts.b[k] + ts.ti[k]*pk1 if k >= 1 else None
        qm = (1 - ts.ti[k+1])*pk + ts.ti[k+1]*ts.b[k+1] if k <= ts.N-2 else None
        pts = [q for q in (qp, qm) if q is not None]
        # order the polygon: p_k, one control point per side of the chord, p_{k+1}
        d = pk1 - pk; nrm = np.array([-d[1], d[0]])
        side = [np.dot(q - pk, nrm) for q in pts]
        left = [q for q, s_ in zip(pts, side) if s_ >= 0]; right = [q for q, s_ in zip(pts, side) if s_ < 0]
        key = lambda q: np.dot(q - pk, d)
        poly = [pk] + sorted(left, key=key) + [pk1] + sorted(right, key=key, reverse=True)
        from scipy.spatial import ConvexHull
        arr = np.array(poly)
        if len(arr) >= 3:
            hull = ConvexHull(arr); arr = arr[hull.vertices]
            ax.add_patch(Polygon(arr, closed=True, fc=FILL, ec=BLUES[0], lw=0.7, zorder=1))
        for q in pts:
            ax.plot(*q, marker="s", ms=3.0, mfc="white", mec=INK2, mew=0.7, zorder=4)
        Y = ts.geom(k, xi)[0]
        ax.plot(Y[:, 0], Y[:, 1], color=BLUE, lw=1.6, zorder=3)
    ax.plot(P[:, 0], P[:, 1], ls="none", marker="o", ms=4.2, mfc=INK, mec="white", mew=0.8, zorder=5)
    for k, p in enumerate(P):
        o = [(6, 4), (2, 7), (-12, 2), (7, 4), (-2, 7), (-14, -3), (7, -2)][k]
        ax.annotate(rf"$p_{k}$", p, xytext=o, textcoords="offset points", fontsize=7.5)
    ax.annotate(r"hull $Q_k$", (-0.62, -1.3), xytext=(22, 6), textcoords="offset points", fontsize=7.5,
                arrowprops=dict(arrowstyle="-", color=BLUES[0], lw=0.7), va="center")
    q = (1 - ts.ti[3])*P[2] + ts.ti[3]*ts.b[3]
    ax.annotate("control points\n" + r"$q_k^{+},\ q_{k+1}^{-}$", (q[0] + 0.05, q[1] - 0.03), xytext=(0.95, -3.55), textcoords="data", fontsize=7.5,
                ha="center", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_xlim(-4.2, 2.0); ax.set_ylim(-4.8, 1.9)
    save(fig, "fig_hull")


# ------------------------------------------------------------------ Fig. 6: tightness of the kinematic bounds
def fig_tightness():
    D = np.load(os.path.join(HERE, "results", "tightness.npz"))
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.1), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, key, name in zip(axs, ("vel", "acc", "jerk"), ("speed", "acceleration", "jerk")):
        v = D[key]; bins = np.linspace(1, 4.5, 36)
        w = np.ones_like(v)/len(v)*100
        ax.hist(np.clip(v, 1, 4.5), bins=bins, weights=w, color=BLUE, ec="white", lw=0.5)
        med = np.median(v)
        ax.axvline(med, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.text(med + 0.08, 0.93, f"median {med:.2f}", transform=ax.get_xaxis_transform(), fontsize=7.5, va="top")
        ax.set_xlabel(f"bound / exact peak ({name})"); ax.set_xlim(1, 4.5); ax.set_xticks([1, 2, 3, 4])
    axs[0].set_ylabel("share of segments (%)")
    save(fig, "fig_tightness")


if __name__ == "__main__":
    fig_overview(); fig_kernel(); fig_kinematics(); fig_baselines(); fig_hull(); fig_tightness()
    print("figures written to", os.path.abspath(OUT))
