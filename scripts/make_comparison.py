"""Build comparison table + figure for baseline PI-D vs MPCC on the same moving-to-moving mission."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
MET = json.loads((RES / "mission_metrics.json").read_text())

# matched perception setting: per-frame YOLO (same for both controllers)
GROUPS = {
    "Original": [r for r in ["orig_y1_1", "orig_y1_2"] if r in MET and MET[r].get("success")],
    "MPCC": [r for r in ["mpcc5", "mpcc6"] if r in MET and MET[r].get("success")],
}
if not GROUPS["MPCC"] and "mpcc5" in MET:
    GROUPS["MPCC"] = ["mpcc5"]
COLS = [
    ("t_lock_sim_s", "Lock time (s)"), ("time_to_error_0p25_s", "Time to <0.25 m (s)"),
    ("steady_track_desc_mean_m", "Steady mean err (m)"), ("steady_track_desc_rmse_m", "Steady RMSE (m)"),
    ("steady_track_desc_max_m", "Steady max err (m)"),
    ("descent_gt_hdist_mean_m", "Descent mean err (m)"), ("descent_gt_hdist_rmse_m", "Descent RMSE (m)"),
    ("descent_gt_hdist_max_m", "Descent max err (m)"),
    ("terminal_gt_hdist_mean_m", "Terminal mean err (m)"), ("terminal_gt_hdist_max_m", "Terminal max err (m)"),
    ("tilt_max_deg", "Max tilt (deg)"), ("tilt_rms_deg", "RMS tilt (deg)"),
    ("mpc_solve_mean_ms", "MPCC solve mean (ms)"), ("mpc_solve_p95_ms", "MPCC solve P95 (ms)"),
    ("t_touchdown_sim_s", "Touchdown t (s)"), ("descent_duration_s", "Descent duration (s)"),
    ("final_gt_hdist_m", "Final landing offset (m)"), ("final_h_true_m", "Final height (m)"),
    ("ride_duration_s", "Ride check duration (s)"), ("ride_hdist_mean_m", "Ride mean offset (m)"),
    ("ride_hdist_max_m", "Ride max offset (m)"), ("target_travel_during_ride_m", "Target travel during ride (m)"),
    ("capture_to_control_ms_mean", "Capture->control mean (ms)"),
    ("visual_offset_rmse_m", "Visual offset RMSE (m)"),
    ("cal_range_descent_alt_mae_m", "Range-est MAE descent (m)"),
]
rows = []
for method, runs in GROUPS.items():
    for r in runs:
        x = MET[r]
        row = {"method": method, "run": r, "success": x.get("success")}
        for k, _ in COLS:
            row[k] = x.get(k)
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(RES / "comparison.csv", index=False, encoding="utf-8-sig")
print(df[["method", "run", "success"] + [k for k, _ in COLS[:12]]].to_string(index=False))

# mean +- std summary per method
summary_rows = []
for method, runs in GROUPS.items():
    if not runs:
        continue
    s = {"method": method, "n_success": len(runs)}
    for k, label in COLS:
        vals = [MET[r].get(k) for r in runs]
        vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
        if vals:
            s[k + "_mean"] = float(np.mean(vals)); s[k + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    summary_rows.append(s)
pd.DataFrame(summary_rows).to_csv(RES / "comparison_summary.csv", index=False, encoding="utf-8-sig")

# ---------------- figure ----------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})
ORIG_C = "#1f6feb"; MPCC_C = "#e67e22"
reps = (GROUPS["Original"][0] if GROUPS["Original"] else None, GROUPS["MPCC"][0] if GROUPS["MPCC"] else None)
fig = plt.figure(figsize=(13.2, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.42, wspace=0.25)
ax1 = fig.add_subplot(gs[0, :])

for run, col, lab in [(reps[0], ORIG_C, "Original: PI-D + vision FF"), (reps[1], MPCC_C, "MPCC (N=20, contour+lag cost)")]:
    if run is None:
        continue
    d = pd.read_csv(RES / "runs" / run / "log.csv")
    for c in d.columns:
        if c not in ("phase", "src", "controller", "mpc_status"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
    s = json.loads((RES / "runs" / run / "summary_raw.json").read_text())
    tlock = s["t_lock_sim_s"]
    x = d[(d.t >= tlock - 0.4) & (d.t <= s["t_kill_sim_s"] + 2.6)].copy()
    ax1.plot(x.t - tlock, x.gt_hdist.clip(lower=0.01), color=col, lw=1.7, label=lab)
    td = s["t_touchdown_sim_s"] - tlock
    tterm = d[d.phase == "terminal"].t.min() - tlock
    ax1.axvline(tterm, color=col, ls=":", lw=1.2, alpha=0.8)
    ax1.axvline(td, color=col, ls="--", lw=1.1, alpha=0.8)
ax1.set_yscale("log"); ax1.set_ylim(0.02, 4.0)
ax1.set_xlabel("Time since target lock (s, simulation time)")
ax1.set_ylabel("Horizontal position error (m, truth)")
ax1.set_title("(a) Horizontal tracking error after acquisition — solid: error; dotted: terminal blind descent starts; dashed: touchdown", fontsize=10.5, loc="left")
ax1.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=9)

ax2 = fig.add_subplot(gs[1, 0])
for run, col, lab in [(reps[0], ORIG_C, "Original"), (reps[1], MPCC_C, "MPCC")]:
    if run is None:
        continue
    d = pd.read_csv(RES / "runs" / run / "log.csv")
    d = d[d.phase.isin(["descent", "terminal"])]
    ax2.plot(d.h_true, d.gt_hdist.clip(lower=0.01), color=col, lw=1.6, label=lab)
ax2.axvspan(0, 2.0, color="grey", alpha=0.12)
ax2.text(1.96, 0.55, "blind terminal\n h < 2 m", fontsize=8, ha="right", color="#555")
ax2.set_xlim(4.25, 0)
ax2.set_yscale("log"); ax2.set_ylim(0.02, 1.0)
ax2.set_xlabel("Height above roof contact point (m, truth)")
ax2.set_ylabel("Horizontal error (m, truth)")
ax2.set_title("(b) Error vs. altitude during visual-guided descent and terminal landing", fontsize=10.5, loc="left")
ax2.legend(loc="upper left", frameon=True, fontsize=9)

ax3 = fig.add_subplot(gs[1, 1])
metrics = [("descent_gt_hdist_rmse_m", "Descent\nRMSE"), ("terminal_gt_hdist_max_m", "Terminal\nmax error"), ("final_gt_hdist_m", "Final landing\noffset")]
runs_all = GROUPS["Original"] + GROUPS["MPCC"]
xx = np.arange(len(metrics)); width = 0.8 / max(1, len(runs_all))
for i, run in enumerate(runs_all):
    method = "Original" if run in GROUPS["Original"] else "MPCC"
    col = ORIG_C if method == "Original" else MPCC_C
    vals = [MET[run].get(k, np.nan) for k, _ in metrics]
    bars = ax3.bar(xx + (i - (len(runs_all) - 1) / 2) * width, vals, width * 0.92, color=col,
                   alpha=0.55 + 0.15 * (i % 2), label=f"{method} {run}", edgecolor="white", linewidth=0.6)
    for b, v in zip(bars, vals):
        if np.isfinite(v):
            ax3.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=col)
ax3.set_xticks(xx); ax3.set_xticklabels([m[1] for m in metrics])
ax3.set_ylabel("Error (m)")
ax3.set_ylim(0, max(0.45, max([MET[r].get("terminal_gt_hdist_max_m", 0) for r in runs_all] + [0.25]) + 0.12))
ax3.set_title("(c) Visual-guided descent accuracy, terminal max error and final landing offset", fontsize=10.5, loc="left")
ax3.legend(fontsize=7.5, loc="upper left", ncol=2, frameon=True, framealpha=0.9)

fig.suptitle("Moving-carrier take-off  ->  multi-vehicle target search  ->  landing on moving target (0.25 m/s)",
             fontsize=13, fontweight="bold", y=0.985)
fig.savefig(RES / "comparison_original_vs_mpcc.png", dpi=170, bbox_inches="tight")
print("saved", RES / "comparison_original_vs_mpcc.png")

# ---------------- landing top-down trajectory figure ----------------
fig2, axes = plt.subplots(1, len([r for r in reps if r]), figsize=(6.2 * len([r for r in reps if r]), 4.6), squeeze=False)
for ax, run, col, title in zip(axes[0], [r for r in reps if r], [ORIG_C, MPCC_C], ["Original: PI-D + vision feed-forward", "MPCC (N=20, contouring/lag cost)"]):
    d = pd.read_csv(RES / "runs" / run / "log.csv")
    s = json.loads((RES / "runs" / run / "summary_raw.json").read_text())
    tlock = s["t_lock_sim_s"]
    x = d[(d.t >= tlock - 1.5) & (d.t <= s["t_kill_sim_s"] + 0.2)]
    ax.plot(x.drone_gx, x.drone_gy, color=col, lw=2.0, label="UAV trajectory (E,N)")
    ax.plot(x.target_x, x.target_y, color="#333333", lw=1.6, ls="--", label="Target B path (0.25 m/s east)")
    # phase color markers
    for ph, mk in [("track", "o"), ("descent", "s"), ("terminal", "D"), ("ride", "*")]:
        z = x[x.phase == ph]
        if len(z):
            ax.scatter(z.drone_gx.iloc[::max(1, len(z) // 4)], z.drone_gy.iloc[::max(1, len(z) // 4)], s=18, marker=mk, color=col, edgecolor="white", linewidth=0.4, zorder=4, label=ph)
    td = x.iloc[(x.t - s["t_touchdown_sim_s"]).abs().argmin()]
    ax.scatter([td.drone_gx], [td.drone_gy], s=90, marker="*", color="#e74c3c", edgecolor="white", zorder=6, label="touchdown")
    ax.set_xlabel("East x (m)"); ax.set_ylabel("North y (m)")
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.set_xlim(tlock and x.drone_gx.min() - 0.6, x.drone_gx.max() + 0.8)
    ax.set_ylim(-0.2, 2.7)
    ax.legend(fontsize=7.2, loc="upper left", frameon=True)
fig2.suptitle("Landing phase top-down trajectories: UAV converges onto moving target B's lane (y=2.2 m) and lands", fontsize=11.5, fontweight="bold", y=1.02)
fig2.savefig(RES / "landing_trajectories.png", dpi=170, bbox_inches="tight")
print("saved", RES / "landing_trajectories.png")
