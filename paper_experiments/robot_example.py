"""Robot example of the paper: a 7-joint arm moves through joint-space via-points at prescribed times.

Robot: AgileX NERO, 7 revolute joints.  The kinematic parameters below are those of the manufacturer's model
(the forward kinematics of this file agrees with a MuJoCo model of the arm to 6e-8 m).  The joint ranges and the
speed and acceleration limits are the values stored in the controller of the arm of the authors' laboratory.
This is a kinematic simulation: no dynamics and no hardware are involved.

What the script does
  1. A Cartesian task (the flange visits hover and approach positions over a table) is converted to seven
     joint-space via-points by inverse kinematics.
  2. The time-law of the paper (toolbox c2timelaw, rest-to-rest ends) gives the trajectory for a prescribed
     pattern of arrival times.  The closed-form bounds per joint give a uniform time-scale factor that guarantees
     the joint speed and acceleration limits without sampling the trajectory.
  3. The same via-points and times are interpolated with a clamped C2 cubic spline in joint space (baseline).
  4. The arrival times are changed (timing B).  The path of the proposed method does not change; the path of the
     cubic spline does.

Run:  python3 robot_example.py     (writes results/robot_example.json, results/robot_example_log.txt,
      preview/fig_robot.png and figures/fig_robot.pdf, or the folder named in the optional file figures_dir.txt)
"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "c2timelaw", "src"))
from c2timelaw import YukselTrajectory          # noqa: E402

DEG = np.pi / 180.0

# ---------------------------------------------------------------- robot data
# parent-relative frames of the 7 joints: position [m], quaternion (w, x, y, z); every joint turns about its local z axis
MOUNT = ([0.02, 0.0, 0.502], [0.0, 0.70710678, 0.0, 0.70710678])        # arm base in the frame of the table (z up)
JOINTS = [([0, 0, 0.138],    [1, 0, 0, 0]),
          ([0, 0, 0],        [0, 0, 0.70710678, -0.70710678]),
          ([0, -0.31, 0],    [0, 0, -0.70710678, 0.70710678]),
          ([0, 0, 0],        [0, 0, -0.70710678, 0.70710678]),
          ([0, -0.27001, 0], [0.5, 0.5, -0.5, 0.5]),
          ([0, 0, 0],        [0.5, 0.5, -0.5, 0.5]),
          ([0, -0.0235, 0],  [0.70710678, 0.70710678, 0, 0])]
FLANGE = ([0.031, 0, -0.0235], [0.5, -0.5, 0.5, -0.5])
Q_MIN = np.array([-155, -100, -158, -58, -158, -42, -90]) * DEG          # joint ranges stored in the controller
Q_MAX = np.array([155, 100, 158, 123, 158, 55, 90]) * DEG
V_MAX = np.full(7, 30.0) * DEG                                           # planning speed limit used in the laboratory
V_HARD = np.array([180, 180, 180, 180, 225, 225, 225]) * DEG             # speed limit stored in the controller
A_MAX = np.array([115, 115, 143, 143, 143, 143, 143]) * DEG              # acceleration limit stored in the controller
Q_START = np.array([0, 90, 90, 90, 0, 0, 0]) * DEG                       # flange over the table, pointing forward (+y)
MARGIN = 5.0 * DEG                                                       # distance kept from the joint ranges


def quat_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fk(q):
    """Flange position and rotation, and origin and axis of every joint, in the table frame.  q in rad, shape (7,)."""
    R = quat_R(MOUNT[1]); p = np.array(MOUNT[0], float); frames = []
    for (pos, quat), a in zip(JOINTS, q):
        p = p + R @ np.array(pos, float); R = R @ quat_R(quat)
        frames.append((p.copy(), R[:, 2].copy())); R = R @ Rz(a)
    p = p + R @ np.array(FLANGE[0], float); R = R @ quat_R(FLANGE[1])
    return p, R, frames


def flange_path(Q):
    return np.array([fk(q)[0] for q in Q])


def inverse_kinematics(p_des, d_des, q0, q_ref, iters=400):
    """Joint angles that put the flange at p_des with its axis along d_des (damped least squares, 5 task
    coordinates, 2 redundant joints pulled toward q_ref)."""
    q = q0.copy()
    for _ in range(iters):
        p, R, fr = fk(q)
        e = np.concatenate([p_des - p, np.cross(R[:, 2], d_des)])
        if np.linalg.norm(e) < 1e-12:
            break
        J = np.vstack([np.array([np.cross(ax, p - o) for o, ax in fr]).T, np.array([ax for _, ax in fr]).T])
        Jp = J.T @ np.linalg.inv(J @ J.T + 1e-8 * np.eye(6))
        q = q + Jp @ e + (np.eye(7) - Jp @ J) @ (0.2 * (q_ref - q))
    p, R, _ = fk(q)
    return q, float(np.linalg.norm(p_des - p)), float(np.degrees(np.arccos(np.clip(R[:, 2] @ d_des, -1, 1))))


# ---------------------------------------------------------------- task
def task_via_points():
    """Seven via-points: start, hover and approach on the left, transit, hover and approach on the right, start."""
    fwd = np.array([0.0, 1.0, 0.0])
    tilt = np.array([0.0, np.cos(25 * DEG), -np.sin(25 * DEG)])          # flange axis tilted 25 deg toward the table
    p_start = fk(Q_START)[0]
    targets = [(p_start, fwd), ((0.13, 0.32, 0.26), fwd), ((0.13, 0.36, 0.15), tilt), ((0.23, 0.30, 0.28), fwd),
               ((0.34, 0.32, 0.25), fwd), ((0.34, 0.36, 0.15), tilt), (p_start, fwd)]
    Q, q, err_p, err_a = [Q_START.copy()], Q_START.copy(), 0.0, 0.0
    for p_des, d_des in targets[1:-1]:
        q, ep, ea = inverse_kinematics(np.array(p_des, float), d_des, q, Q_START)
        Q.append(q.copy()); err_p = max(err_p, ep); err_a = max(err_a, ea)
    Q.append(Q_START.copy())
    return np.array(Q), np.array([np.array(p, float) for p, _ in targets]), err_p, err_a


DUR_A = np.array([2.0, 3.0, 2.0, 2.0, 3.0, 2.5])        # pattern of durations, timing A (approach segments slower)
DUR_B = np.array([2.0, 6.0, 2.0, 2.0, 6.0, 2.5])        # timing B: the two approach segments take twice as long


def times_from(durations, scale=1.0):
    return np.concatenate([[0.0], np.cumsum(durations)]) * scale


def cubic(Q, T):
    return CubicSpline(T, Q, axis=0, bc_type="clamped")


def sampled_peaks(pos_fun, vel_fun, acc_fun, T, n=20001):
    t = np.linspace(T[0], T[-1], n)
    return t, pos_fun(t), vel_fun(t), acc_fun(t)


def path_deviation(PA, PB):
    """Largest distance from a point of path A to path B (both given as dense point sequences)."""
    out = 0.0
    for i in range(0, len(PA), 4):
        out = max(out, float(np.min(np.linalg.norm(PB - PA[i], axis=1))))
    return out


def shape_statistics(Q, T, t, q):
    """Shape of a joint-space path relative to the chords between consecutive via-points: largest distance to the
    chord divided by the chord length, largest overshoot beyond the two ends of the chord (same unit), and path length."""
    dist, over = 0.0, 0.0
    for k in range(len(Q) - 1):
        m = (t >= T[k]) & (t <= T[k + 1])
        c = Q[k + 1] - Q[k]; L = float(np.linalg.norm(c))
        u = (q[m] - Q[k]) @ c / L**2
        dist = max(dist, float(np.linalg.norm(q[m] - Q[k] - np.outer(u, c), axis=1).max()) / L)
        over = max(over, float(max(-u.min(), u.max() - 1.0, 0.0)))
    return dict(distance_to_chord=dist, overshoot_along_chord=over,
                length_deg=float(np.degrees(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())))


def main():
    R, log = {}, []

    def say(s):
        print(s); log.append(s)

    Q, targets, err_p, err_a = task_via_points()
    N = len(Q) - 1
    assert np.all(Q > Q_MIN + MARGIN) and np.all(Q < Q_MAX - MARGIN), "a via-point is too close to a joint limit"
    R["via_points_deg"] = np.degrees(Q).round(3).tolist()
    R["ik_error"] = dict(position_m=err_p, axis_deg=err_a)
    say(f"[1] {N + 1} via-points from inverse kinematics; largest position error {err_p:.1e} m, axis error {err_a:.1e} deg")
    say("    via-points (deg):\n" + "\n".join("      " + " ".join(f"{x:8.2f}" for x in row) for row in np.degrees(Q)))

    # ---- proposed method, timing A, scaled with the closed-form bounds per joint
    raw = YukselTrajectory(Q, times_from(DUR_A), ends="rest")
    c = raw.time_scale_for(v_max=V_MAX, a_max=A_MAX)
    TA = times_from(DUR_A, c)
    tr = YukselTrajectory(Q, TA, ends="rest")
    kb = tr.kinematic_bounds(per_axis=True)
    t, q, qd, qdd = tr.sample(20001, order=2)
    peak_v, peak_a = np.abs(qd).max(axis=0), np.abs(qdd).max(axis=0)
    # smallest uniform factor found by sampling (for comparison with the guaranteed factor)
    c_star = c * max((peak_v / V_MAX).max(), np.sqrt((peak_a / A_MAX).max()))
    via_err = float(np.abs(tr.position(TA) - Q).max())
    jumps = tr.joint_jumps(2)
    ends = tr.evaluate(np.array([TA[0], TA[-1]]), order=2)
    seg = np.clip(np.searchsorted(TA, t, side="right") - 1, 0, N - 1)
    tight_v = max(float((np.abs(qd[seg == k]).max(axis=0) / kb.speed[k]).max()) for k in range(N))
    tight_a = max(float((np.abs(qdd[seg == k]).max(axis=0) / kb.acceleration[k]).max()) for k in range(N))
    R["proposed"] = dict(
        scale_factor_from_bounds=c, scale_factor_by_sampling=c_star, conservatism=c / c_star,
        times=TA.tolist(), total_time=float(TA[-1]), via_point_error_rad=via_err,
        velocity_jump=float(jumps["velocity"].max()), acceleration_jump=float(jumps["acceleration"].max()),
        end_speed=float(np.abs(ends[1]).max()), end_acceleration=float(np.abs(ends[2]).max()),
        peak_speed_deg=np.degrees(peak_v).tolist(), peak_acc_deg=np.degrees(peak_a).tolist(),
        bound_speed_deg=np.degrees(kb.speed.max(axis=0)).tolist(), bound_acc_deg=np.degrees(kb.acceleration.max(axis=0)).tolist(),
        speed_over_limit=float((peak_v / V_MAX).max()), acc_over_limit=float((peak_a / A_MAX).max()),
        bound_speed_over_limit=float((kb.speed.max(axis=0) / V_MAX).max()),
        bound_acc_over_limit=float((kb.acceleration.max(axis=0) / A_MAX).max()),
        largest_peak_to_bound_speed=tight_v, largest_peak_to_bound_acc=tight_a)
    assert np.all(peak_v <= V_MAX) and np.all(peak_a <= A_MAX)
    assert np.all(kb.speed.max(axis=0) <= V_MAX * (1 + 1e-12)) and np.all(kb.acceleration.max(axis=0) <= A_MAX * (1 + 1e-12))
    say(f"[2] proposed method, timing A: scale factor from the bounds c = {c:.4f} (total time {TA[-1]:.2f} s); "
        f"smallest factor by sampling {c_star:.4f}; ratio {c / c_star:.3f}")
    say(f"    via-point error {via_err:.1e} rad; jumps at the via-points: velocity {jumps['velocity'].max():.1e}, "
        f"acceleration {jumps['acceleration'].max():.1e}; speed and acceleration at the ends {np.abs(ends[1]).max():.1e}, {np.abs(ends[2]).max():.1e}")
    say("    peak joint speed (deg/s):        " + " ".join(f"{x:7.2f}" for x in np.degrees(peak_v)) + f"   limit {np.degrees(V_MAX[0]):.0f}")
    say("    closed-form bound (deg/s):       " + " ".join(f"{x:7.2f}" for x in np.degrees(kb.speed.max(axis=0))))
    say("    peak joint acceleration (deg/s2):" + " ".join(f"{x:7.2f}" for x in np.degrees(peak_a)) + "   limits " + " ".join(f"{x:.0f}" for x in np.degrees(A_MAX)))
    say("    closed-form bound (deg/s2):      " + " ".join(f"{x:7.2f}" for x in np.degrees(kb.acceleration.max(axis=0))))
    say(f"    largest ratio peak / bound over joints and segments: speed {tight_v:.3f}, acceleration {tight_a:.3f}")

    # ---- joint ranges guaranteed by the timing-independent enclosure
    lo = np.min([tr.enclosure(k).min(axis=0) for k in range(N)], axis=0)
    hi = np.max([tr.enclosure(k).max(axis=0) for k in range(N)], axis=0)
    margin = float(np.degrees(min((lo - Q_MIN).min(), (Q_MAX - hi).min())))
    R["joint_range"] = dict(enclosure_min_deg=np.degrees(lo).tolist(), enclosure_max_deg=np.degrees(hi).tolist(),
                            smallest_margin_deg=margin, sampled_min_deg=np.degrees(q.min(axis=0)).tolist(),
                            sampled_max_deg=np.degrees(q.max(axis=0)).tolist())
    assert np.all(q >= lo - 1e-12) and np.all(q <= hi + 1e-12)
    say(f"[3] joint ranges: the enclosure of the path stays {margin:.1f} deg inside the ranges of all joints, for every timing")

    # ---- baseline: clamped cubic spline in joint space, same via-points and times
    cs = cubic(Q, TA)
    cq, cqd, cqdd = cs(t), cs(t, 1), cs(t, 2)
    cpv, cpa = np.abs(cqd).max(axis=0), np.abs(cqdd).max(axis=0)
    R["cubic_spline"] = dict(peak_speed_deg=np.degrees(cpv).tolist(), peak_acc_deg=np.degrees(cpa).tolist(),
                             speed_over_limit=float((cpv / V_MAX).max()), acc_over_limit=float((cpa / A_MAX).max()),
                             inside_joint_ranges=bool(np.all(cq > Q_MIN) and np.all(cq < Q_MAX)))
    say(f"[4] cubic spline, same times: peak speed / limit {(cpv / V_MAX).max():.3f}, peak acceleration / limit {(cpa / A_MAX).max():.3f}"
        f"   (proposed: {(peak_v / V_MAX).max():.3f}, {(peak_a / A_MAX).max():.3f})")

    # ---- timing B: same via-points, other arrival times, again scaled with the bounds
    rawB = YukselTrajectory(Q, times_from(DUR_B), ends="rest")
    cB = rawB.time_scale_for(v_max=V_MAX, a_max=A_MAX)
    TB = times_from(DUR_B, cB)
    trB = YukselTrajectory(Q, TB, ends="rest")
    tB, qB, qdB, qddB = trB.sample(20001, order=2)
    kbB = trB.kinematic_bounds(per_axis=True)
    pvB, paB = np.abs(qdB).max(axis=0), np.abs(qddB).max(axis=0)
    cB_star = cB * max((pvB / V_MAX).max(), np.sqrt((paB / A_MAX).max()))
    assert np.all(kbB.speed.max(axis=0) <= V_MAX * (1 + 1e-12)) and np.all(kbB.acceleration.max(axis=0) <= A_MAX * (1 + 1e-12))
    csB = cubic(Q, TB)
    cqB = csB(tB)
    # the proposed trajectory runs on the same curve for both timings: the two path functions are identical
    xi = np.linspace(0.0, 1.0, 501)
    same_curve = max(float(np.abs(tr.path(k, xi) - trB.path(k, xi)).max()) for k in range(N))
    PA, PB = flange_path(q[::10]), flange_path(qB[::10])
    CA, CB = flange_path(cq[::10]), flange_path(cqB[::10])
    dev_cub = max(path_deviation(CA, CB), path_deviation(CB, CA))
    dj = np.abs(cq[::10][:, None, :] - cqB[None, ::10, :]).max(axis=2)
    dev_cub_joint = float(np.degrees(max(dj.min(axis=1).max(), dj.min(axis=0).max())))
    R["retiming"] = dict(
        scale_factor_from_bounds=cB, scale_factor_by_sampling=cB_star, conservatism=cB / cB_star,
        times_B=TB.tolist(), total_time=float(TB[-1]),
        path_difference_proposed=same_curve, flange_path_deviation_cubic_mm=1e3 * dev_cub,
        joint_path_deviation_cubic_deg=dev_cub_joint,
        proposed_speed_over_limit=float((pvB / V_MAX).max()), proposed_acc_over_limit=float((paB / A_MAX).max()),
        cubic_speed_over_limit=float((np.abs(csB(tB, 1)).max(axis=0) / V_MAX).max()),
        cubic_acc_over_limit=float((np.abs(csB(tB, 2)).max(axis=0) / A_MAX).max()),
        lowest_flange_height_proposed_m=[float(PA[:, 2].min()), float(PB[:, 2].min())],
        lowest_flange_height_cubic_m=[float(CA[:, 2].min()), float(CB[:, 2].min())])
    say(f"[5] timing B (approach segments twice as long): scale factor from the bounds {cB:.4f} (total time {TB[-1]:.2f} s); "
        f"by sampling {cB_star:.4f}; ratio {cB / cB_star:.3f}")
    say(f"    path of timing A and path of timing B: proposed, largest difference of the two path functions {same_curve:.1e} rad; "
        f"cubic spline, flange paths differ by up to {1e3 * dev_cub:.1f} mm ({dev_cub_joint:.1f} deg in joint space)")
    say(f"    proposed: peak speed / limit {(pvB / V_MAX).max():.3f}, peak acceleration / limit {(paB / A_MAX).max():.3f};  "
        f"cubic spline: {R['retiming']['cubic_speed_over_limit']:.3f}, {R['retiming']['cubic_acc_over_limit']:.3f}")
    say(f"    lowest flange height, timing A / B (m): proposed {PA[:, 2].min():.4f} / {PB[:, 2].min():.4f}, "
        f"cubic spline {CA[:, 2].min():.4f} / {CB[:, 2].min():.4f}")

    # ---- shape of the joint-space paths relative to the polygon of the via-points
    polygon = float(np.degrees(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()))
    R["shape"] = dict(polygon_length_deg=polygon,
                      proposed_A=shape_statistics(Q, TA, t, q), proposed_B=shape_statistics(Q, TB, tB, qB),
                      cubic_A=shape_statistics(Q, TA, t, cq), cubic_B=shape_statistics(Q, TB, tB, cqB),
                      flange_length_mm=dict(
                          proposed=float(1e3 * np.linalg.norm(np.diff(PA, axis=0), axis=1).sum()),
                          cubic_A=float(1e3 * np.linalg.norm(np.diff(CA, axis=0), axis=1).sum()),
                          cubic_B=float(1e3 * np.linalg.norm(np.diff(CB, axis=0), axis=1).sum())))
    assert R["shape"]["proposed_A"]["distance_to_chord"] <= 0.125 and R["shape"]["proposed_A"]["overshoot_along_chord"] <= 1e-12
    say(f"[6] shape of the joint-space path (polygon of the via-points: {polygon:.1f} deg):")
    for name in ("proposed_A", "proposed_B", "cubic_A", "cubic_B"):
        S = R["shape"][name]
        say(f"    {name:11s} length {S['length_deg']:6.1f} deg; largest distance to the chord {S['distance_to_chord']:.3f} chord lengths; "
            f"largest overshoot beyond the ends of the chord {S['overshoot_along_chord']:.3f} chord lengths")
    F = R["shape"]["flange_length_mm"]
    say(f"    length of the flange path (mm): proposed {F['proposed']:.0f}, cubic spline {F['cubic_A']:.0f} (timing A), {F['cubic_B']:.0f} (timing B)")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(R, open(os.path.join(HERE, "results", "robot_example.json"), "w"), indent=1)
    open(os.path.join(HERE, "results", "robot_example_log.txt"), "w").write("\n".join(log) + "\n")
    figure(dict(Q=Q, targets=targets, TA=TA, TB=TB, t=t, qd=qd, qdd=qdd, kb=kb, PA=PA, PB=PB, CA=CA, CB=CB, N=N))


def figure(D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE = "#257de0", "#f47230"
    INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "axes.edgecolor": "#999999", "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.5, "legend.frameon": False, "legend.fontsize": 7.5,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    fig = plt.figure(figsize=(7.2, 5.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.9], hspace=0.50, wspace=0.24)
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])

    # (a) flange path seen from the front (x to the right, z up), two timings per method
    mm = 1e3
    a.plot(D["CA"][:, 0]*mm, D["CA"][:, 2]*mm, color=ORANGE, lw=1.3, label="cubic spline, timing A")
    a.plot(D["CB"][:, 0]*mm, D["CB"][:, 2]*mm, color=ORANGE, lw=1.3, ls=(0, (4, 2)), label="cubic spline, timing B")
    a.plot(D["PA"][:, 0]*mm, D["PA"][:, 2]*mm, color=BLUE, lw=1.9, label="proposed, timings A and B (same path)")
    a.plot(D["PB"][:, 0]*mm, D["PB"][:, 2]*mm, color=BLUE, lw=1.9)
    P = D["targets"]
    a.plot(P[:, 0]*mm, P[:, 2]*mm, "o", ms=4.5, mfc="white", mec=INK, mew=1.0, zorder=5)
    for i, (dx, dy) in enumerate([(-15, 5), (9, 6), (9, -6), (0, 9), (9, 5), (9, -5)]):
        a.annotate(f"{i}" if i else "0, 6", (P[i, 0]*mm, P[i, 2]*mm), xytext=(dx, dy), textcoords="offset points",
                   ha="center", va="center", fontsize=7.5, color=INK)
    a.set_aspect("equal"); a.set_xlim(45, 485); a.set_ylim(120, 300)
    a.set_xlabel("flange position $x$ (mm)"); a.set_ylabel("flange height $z$ (mm)")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.2, columnspacing=1.4, borderaxespad=0.2)
    a.text(0.008, 0.97, "(a)", transform=a.transAxes, ha="left", va="top", fontweight="bold")

    # (b), (c) joint speed and acceleration relative to their limits, with the closed-form bounds per segment
    t, TA, N, kb = D["t"], D["TA"], D["N"], D["kb"]
    rv, ra = np.abs(D["qd"]) / V_MAX, np.abs(D["qdd"]) / A_MAX
    bv = (kb.speed / V_MAX).max(axis=1); ba = (kb.acceleration / A_MAX).max(axis=1)
    for ax, r, bnd, lab, tag, top in ((b, rv, bv, "joint speed / limit", "(b)", 1.12),
                                      (c, ra, ba, "joint acceleration / limit", "(c)", 0.30)):
        for j in range(7):
            ax.plot(t, r[:, j], color="#84b9f3", lw=0.9, label="each of the seven joints" if j == 0 else None)
        ax.plot(t, r.max(axis=1), color=BLUE, lw=1.6, label="largest of the joints")
        ax.step(np.append(TA[:-1], TA[-1]), np.append(bnd, bnd[-1]), where="post", color=INK2, lw=1.0, ls=(0, (4, 2)),
                label="closed-form bound of the segment")
        for Tk in TA: ax.axvline(Tk, color="#bdbdbd", lw=0.5, zorder=0.5)
        ax.set_ylim(0, top); ax.set_ylabel(lab); ax.set_xlabel("time $t$ (s)")
        ax.text(0.015, 0.86 if ax is b else 0.97, tag, transform=ax.transAxes, ha="left", va="top", fontweight="bold")
    b.axhline(1.0, color=INK, lw=0.8)
    b.text(TA[2] - 0.4, 1.0, "limit", ha="right", va="bottom", fontsize=7.5, color=INK)
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, loc="center", bbox_to_anchor=(0.5, 0.40), ncol=3, handlelength=2.2, columnspacing=1.6)

    os.makedirs(os.path.join(HERE, "preview"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "preview", "fig_robot.png"), dpi=200)
    figs = os.path.join(HERE, "figures")
    if os.path.isfile(os.path.join(HERE, "figures_dir.txt")):
        figs = os.path.join(HERE, open(os.path.join(HERE, "figures_dir.txt")).read().strip())
    os.makedirs(figs, exist_ok=True)
    fig.savefig(os.path.join(figs, "fig_robot.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
