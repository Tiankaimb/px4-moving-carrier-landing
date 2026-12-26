"""Create 4-controller × 25-trial comparison figures from results/trials_100_metrics.csv."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
df = pd.read_csv(RES / "trials_100_metrics.csv")
S = json.loads((RES / "trials_100_summary.json").read_text())["groups"]
METHODS = [("original", "Original PI-D", "#1f6feb"), ("mpcc", "MPCC", "#e67e22"), ("drl", "DRL-SAC", "#2e9d6f"), ("acmpc", "DRL v2 AC-MPC", "#8e44ad")]
REF_C = "#8e44ad"
plt.rcParams.update({"font.size": 9.8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})
rng = np.random.default_rng(11)


def strip_box(ax, col, title, ylabel, ref=None, ref_label=None, ylim=None, unit="m", nd=3):
    data = [df[(df.method == m) & (df.success == True)][col].dropna().values.astype(float) for m, _, _ in METHODS]
    colors = [c for _, _, c in METHODS]
    pos = list(range(1, len(METHODS) + 1))
    bp = ax.boxplot(data, positions=pos, widths=0.46, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=2), whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.30); patch.set_edgecolor(c); patch.set_linewidth(1.6)
    for i, (d, c) in enumerate(zip(data, colors), start=1):
        jit = rng.uniform(-0.16, 0.16, size=len(d))
        ax.scatter(np.full(len(d), i) + jit, d, s=18, color=c, alpha=0.82, edgecolor="white", linewidth=0.35, zorder=3)
        if len(d):
            ax.scatter([i], [np.mean(d)], marker="D", s=36, color="white", edgecolor=c, linewidth=1.4, zorder=4)
    if ref is not None:
        if isinstance(ref, tuple):
            ax.axhspan(ref[0], ref[1], color=REF_C, alpha=0.10)
            ax.axhline(ref[1], color=REF_C, ls=":", lw=1.1)
        else:
            ax.axhline(ref, color=REF_C, ls=":", lw=1.1)
        if ref_label:
            ax.text(0.02, 0.74, ref_label, transform=ax.transAxes, fontsize=7.2, color=REF_C, va="top", ha="left")
    ax.set_xticks(pos); ax.set_xticklabels([f"{lab}\nn={len(data[i])}" for i, (_, lab, _) in enumerate(METHODS)])
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10.2, loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    top = ax.get_ylim()[1]
    for i, d in enumerate(data, start=1):
        if len(d):
            ax.text(i, top * 0.98, f"{np.mean(d):.{nd}f} ± {np.std(d, ddof=1):.{nd}f} {unit}", ha="center", va="top", fontsize=6.8,
                    color=colors[i - 1], bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.8))


fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.6))
strip_box(axes[0, 0], "final_gt_hdist_m", "(a) Final horizontal landing offset after unpowered co-ride", "Final offset (m)",
          ref=(0.116, 0.176), ref_label="Colleague Plan A ref. band: 11.6–17.6 cm (UGV circle 0.5 m/s)\ndifferent scenario/speed; order-of-magnitude reference only",
          ylim=(0, max(0.36, np.nanmax(df[df.success == True].final_gt_hdist_m) * 1.22)), nd=3)
strip_box(axes[0, 1], "descent_gt_hdist_rmse_m", "(b) Horizontal tracking error during descent (4.1 → 2.0 m)", "RMSE (m)",
          ylim=(0, max(0.34, np.nanmax(df[df.success == True].descent_gt_hdist_rmse_m) * 1.25)), nd=3)
strip_box(axes[0, 2], "time_to_error_0p25_s", "(c) Time from target lock to horizontal error < 0.25 m", "Time since lock (s)",
          ylim=(0, max(9, np.nanmax(df[df.success == True].time_to_error_0p25_s) * 1.18)), unit="s", nd=2)
strip_box(axes[1, 0], "terminal_gt_hdist_max_m", "(d) Terminal max horizontal error (2.0 m → touchdown)", "Max error (m)",
          ylim=(0, max(0.55, np.nanmax(df[df.success == True].terminal_gt_hdist_max_m) * 1.16)), nd=3)
strip_box(axes[1, 1], "tilt_max_deg", "(e) Maximum tilt angle", "Max tilt (°)",
          ylim=(0, max(16, np.nanmax(df[df.success == True].tilt_max_deg) * 1.15)), unit="°", nd=2)
# (f) empirical CDF of final offset
ax = axes[1, 2]
for m, lab, c in METHODS:
    v = np.sort(df[(df.method == m) & (df.success == True)].final_gt_hdist_m.dropna().values.astype(float))
    if len(v) == 0:
        continue
    y = np.arange(1, len(v) + 1) / len(v)
    ax.step(v, y, where="post", color=c, lw=2.0, label=f"{lab} (n={len(v)}, med {np.median(v):.3f} m)")
ax.axvline(0.116, color=REF_C, ls=":", lw=1.1); ax.axvline(0.176, color=REF_C, ls=":", lw=1.1)
ax.axvspan(0.116, 0.176, color=REF_C, alpha=0.07)
ax.set_xlabel("Final horizontal offset (m)"); ax.set_ylabel("Empirical CDF"); ax.set_title("(f) Final-offset distribution (CDF)", fontsize=10.2, loc="left")
ax.set_xlim(0, max(0.33, np.nanmax(df[df.success == True].final_gt_hdist_m) * 1.05)); ax.set_ylim(-0.02, 1.03)
ax.legend(fontsize=7.7, loc="lower right", frameon=True)
fig.suptitle("Repeated closed-loop evaluation on identical moving-carrier → multi-vehicle → moving-target landing task (25 trials per controller)",
             fontsize=12.6, fontweight="bold", y=0.995)
fig.text(0.5, 0.007, "All runs: fresh PX4 SITL + Gazebo instance; same per-frame YOLO, capture-time attitude sync, latency propagation, height profile and shared terminal coarse-to-fine guidance; horizontal/vertical track+descent controller is the only variable. Truth from Gazebo poses for evaluation only.",
         ha="center", fontsize=7.9, color="#555")
fig.tight_layout(rect=[0, 0.022, 1, 0.965])
fig.savefig(RES / "trials_100_comparison.png", dpi=170, bbox_inches="tight")
print("saved", RES / "trials_100_comparison.png")

# per-trial scatter final offset
fig2, ax = plt.subplots(figsize=(11.0, 3.9))
for m, lab, c, mk in [("original", "Original PI-D", "#1f6feb", "o"), ("mpcc", "MPCC", "#e67e22", "s"), ("drl", "DRL-SAC", "#2e9d6f", "^"), ("acmpc", "DRL v2 AC-MPC", "#8e44ad", "D")]:
    x = df[df.method == m].copy()
    idx = np.array([int(str(r).split("_")[-1]) for r in x.run])
    ok = x.success == True
    ax.scatter(idx[ok], x.final_gt_hdist_m[ok], color=c, marker=mk, s=34, alpha=0.9, label=f"{lab} success ({int(ok.sum())}/{len(x)})", zorder=3)
    if (~ok).any():
        ax.scatter(idx[~ok], np.zeros((~ok).sum()), color="red", marker="x", s=55, label=f"{lab} failure ({int((~ok).sum())})")
ax.axhspan(0.116, 0.176, color=REF_C, alpha=0.08)
ax.set_xlabel("Trial index (1..25)"); ax.set_ylabel("Final horizontal landing offset (m)")
ax.set_title("Per-trial final landing offset: 25 trials per controller (4 controllers, same condition)", fontsize=11, loc="left")
ax.set_xticks(range(1, 26)); ax.set_xlim(0.4, 25.6); ax.grid(axis="x", alpha=0.15)
ax.legend(fontsize=8.0, ncol=4, loc="upper right")
fig2.tight_layout(); fig2.savefig(RES / "trials_100_per_trial.png", dpi=170, bbox_inches="tight")
print("saved", RES / "trials_100_per_trial.png")
