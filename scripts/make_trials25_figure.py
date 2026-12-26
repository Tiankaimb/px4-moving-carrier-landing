"""Create 25-trial comparison figure from results/trials_25_metrics.csv + trials_25_summary.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
df = pd.read_csv(RES / "trials_25_metrics.csv")
S = json.loads((RES / "trials_25_summary.json").read_text())["groups"]
ORIG_C = "#1f6feb"; MPCC_C = "#e67e22"; ref_c = "#2e9d6f"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})

fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
rng = np.random.default_rng(7)


def strip_box(ax, col, title, ylabel, ref=None, ref_label=None, ylim=None, logy=False, unit="m"):
    data = [df[(df.method == "original") & (df.success == True)][col].dropna().values.astype(float),
            df[(df.method == "mpcc") & (df.success == True)][col].dropna().values.astype(float)]
    colors = [ORIG_C, MPCC_C]
    bp = ax.boxplot(data, positions=[1, 2], widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=2), whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.32); patch.set_edgecolor(c); patch.set_linewidth(1.6)
    for i, (d, c) in enumerate(zip(data, colors), start=1):
        jit = rng.uniform(-0.16, 0.16, size=len(d))
        ax.scatter(np.full(len(d), i) + jit, d, s=24, color=c, alpha=0.85, edgecolor="white", linewidth=0.4, zorder=3)
        if len(d):
            ax.scatter([i], [np.mean(d)], marker="D", s=42, color="white", edgecolor=c, linewidth=1.5, zorder=4)
    if ref is not None:
        if isinstance(ref, tuple):
            ax.axhspan(ref[0], ref[1], color=ref_c, alpha=0.10)
            ax.axhline(ref[1], color=ref_c, ls=":", lw=1.2)
        else:
            ax.axhline(ref, color=ref_c, ls=":", lw=1.2)
        if ref_label:
            ax.text(0.02, 0.79, ref_label, transform=ax.transAxes, fontsize=7.6, color=ref_c, va="top", ha="left")
    ax.set_xticks([1, 2]); ax.set_xticklabels([f"Original\nn={len(data[0])}", f"MPCC\nn={len(data[1])}"])
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10.5, loc="left")
    if logy:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    # annotate mean +- std
    for i, d in enumerate(data, start=1):
        if len(d):
            ax.text(i, ax.get_ylim()[1] * (0.97 if not logy else 0.8),
                    f"{np.mean(d):.3f} ± {np.std(d, ddof=1):.3f} {unit}", ha="center", va="top", fontsize=8.5,
                    color=colors[i - 1], bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))


# (a) final landing offset
strip_box(axes[0, 0], "final_gt_hdist_m", "(a) Final horizontal landing offset after unpowered co-ride (25 trials/controller)",
          "Final offset (m)", ref=(0.116, 0.176),
          ref_label="Colleague Plan A reference band: moving UGV circle 0.5 m/s (0.116–0.176 m)\ndifferent scenario/speed; shown only as order-of-magnitude reference",
          ylim=(0, max(0.35, np.nanmax(df[df.success == True].final_gt_hdist_m) * 1.25)))

# (b) descent RMSE
strip_box(axes[0, 1], "descent_gt_hdist_rmse_m", "(b) Horizontal tracking error during visual-guided descent (4.1 m -> 2.0 m)",
          "RMSE (m)", ylim=(0, max(0.3, np.nanmax(df[df.success == True].descent_gt_hdist_rmse_m) * 1.3)))

# (c) approach time to <0.25 m
strip_box(axes[1, 0], "time_to_error_0p25_s", "(c) Time from target lock to horizontal error < 0.25 m",
          "Time since lock (s)", ylim=(0, max(8, np.nanmax(df[df.success == True].time_to_error_0p25_s) * 1.2)), unit="s")

# (d) terminal max error
strip_box(axes[1, 1], "terminal_gt_hdist_max_m", "(d) Maximum horizontal error during terminal descent (2.0 m -> touchdown)",
          "Max error (m)", ylim=(0, max(0.25, np.nanmax(df[df.success == True].terminal_gt_hdist_max_m) * 1.3)))

fig.suptitle("Repeated closed-loop evaluation: 25 trials per controller on identical moving-carrier -> multi-vehicle -> moving-target landing task",
             fontsize=12.8, fontweight="bold", y=0.995)
fig.text(0.5, 0.008, "All runs: fresh PX4 SITL + Gazebo instance; per-frame YOLO; same capture-time attitude sync, latency propagation, height profile and terminal guidance; truth from Gazebo poses, not used by horizontal feedback.",
         ha="center", fontsize=8.2, color="#555")
fig.tight_layout(rect=[0, 0.025, 1, 0.965])
fig.savefig(RES / "trials25_comparison.png", dpi=170, bbox_inches="tight")
print("saved", RES / "trials25_comparison.png")

# per-trial scatter for landing offset (stability plot)
fig2, ax = plt.subplots(figsize=(10.5, 3.9))
for method, c, mk in [("original", ORIG_C, "o"), ("mpcc", MPCC_C, "s")]:
    x = df[df.method == method].copy()
    idx = np.array([int(r.split("_")[-1]) for r in x.run])
    ok = x.success == True
    ax.scatter(idx[ok], x.final_gt_hdist_m[ok], color=c, marker=mk, s=38, label=f"{method} success ({ok.sum()}/{len(x)})", zorder=3)
    if (~ok).any():
        ax.scatter(idx[~ok], np.full((~ok).sum(), ax.get_ylim()[1] if False else 0.0), color="red", marker="x", s=55, label=f"{method} failure ({int((~ok).sum())})")
        for i in idx[~ok]:
            ax.text(i, 0.008, f"trial {i:02d} invalid/fail", color="red", fontsize=7.5, ha="center", va="bottom", rotation=90)
ax.set_xlabel("Trial index (1..25)"); ax.set_ylabel("Final horizontal landing offset (m)")
ax.set_title("Per-trial final landing offset stability (25 trials per method)", fontsize=11, loc="left")
ax.set_xticks(range(1, 26)); ax.set_xlim(0.4, 25.6); ax.grid(axis="x", alpha=0.15)
ax.legend(fontsize=8.5, ncol=2, loc="upper right")
fig2.tight_layout()
fig2.savefig(RES / "trials25_per_trial.png", dpi=170, bbox_inches="tight")
print("saved", RES / "trials25_per_trial.png")
