"""Deep cross-method analysis for 25 trials x 4 controllers (PI-D, MPCC, DRL-SAC, AC-MPC):
  - derived per-run control smoothness, saturation, terminal hand-off errors, blind drift
  - bootstrap CIs, Welch t-test, Mann-Whitney U, Cliff's delta
  - error-budget scatter/bar, phase error-vs-height profile, smoothness plots
Outputs under results/analysis/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
OUT = RES / "analysis_100"
OUT.mkdir(exist_ok=True)
df = pd.read_csv(RES / "trials_100_metrics.csv")
MET = json.loads((RES / "mission_metrics.json").read_text())
METHODS = [("original", "Original PI-D", "#1f6feb"), ("mpcc", "MPCC", "#e67e22"), ("drl", "DRL-SAC", "#2e9d6f"), ("acmpc", "DRL v2 AC-MPC", "#8e44ad")]
REFS = {"original": "trials_original_", "mpcc": "trials_mpcc_", "drl": "trials_drl_", "acmpc": "trials_acmpc_"}

# ------------------------------------------------------------------ derived log metrics
rows = []
for _, r in df.iterrows():
    run = str(r["run"]); method = str(r["method"])
    d = {"method": method, "run": run, "success": bool(r["success"])}
    p = RES / "runs" / run / "log.csv"
    if p.exists():
        log = pd.read_csv(p)
        td = log[log.phase.isin(["track", "descent"])].copy()
        if len(td) > 2:
            dt = td.t.diff().replace(0, np.nan)
            dcmd = np.sqrt(td.cmd_vn.diff() ** 2 + td.cmd_ve.diff() ** 2 + td.cmd_vd.diff() ** 2)
            d["cmd_jitter_per_step"] = float(dcmd.mean())
            d["cmd_jerk_mps2"] = float((dcmd / dt).replace([np.inf, -np.inf], np.nan).mean())
            d["cmd_horiz_norm_mean"] = float(np.hypot(td.cmd_vn, td.cmd_ve).mean())
            d["cmd_sat_frac"] = float((np.hypot(td.cmd_vn, td.cmd_ve) >= 1.24).mean())
            dv = np.sqrt(td.vn_actual.diff() ** 2 + td.ve_actual.diff() ** 2 + td.vd_actual.diff() ** 2)
            d["actual_accel_mean_mps2"] = float((dv / dt).replace([np.inf, -np.inf], np.nan).mean())
            d["alt_rmse_td_m"] = float(np.sqrt(((td.h_true - td.h_des) ** 2).mean()))
            d["alt_err_mean_td_m"] = float((td.h_true - td.h_des).abs().mean())
        des = log[log.phase == "descent"]
        if len(des) > 2:
            d["descent_lat_std_m"] = float(np.sqrt(des.gt_en.var() + des.gt_ee.var()))
            d["descent_cmd_jitter"] = float(np.sqrt(des.cmd_vn.diff() ** 2 + des.cmd_ve.diff() ** 2).mean())
        term = log[log.phase == "terminal"]
        if len(term):
            d["terminal_entry_err_m"] = float(term.gt_hdist.iloc[0])
            d["terminal_entry_h_m"] = float(term.h_true.iloc[0])
            blind = term[term.blind_active == 1]
            d["blind_entry_err_m"] = float(blind.gt_hdist.iloc[0]) if len(blind) else float("nan")
            d["terminal_min_err_m"] = float(term.gt_hdist.min())
            d["terminal_final_err_m"] = float(term.gt_hdist.iloc[-1])
        ride = log[log.phase == "ride"]
        d["touchdown_err_m"] = float(ride.gt_hdist.iloc[0]) if len(ride) else float(r.get("final_gt_hdist_m", np.nan))
        d["final_err_m"] = float(log.gt_hdist.iloc[-1])
        if len(term):
            # Coarse-to-fine terminal guidance error reduction: entry at h~2.06 m -> blind entry at h~0.80 m
            d["terminal_reduction_m"] = d["terminal_entry_err_m"] - d.get("blind_entry_err_m", np.nan)
            d["terminal_reduction_pct"] = 100.0 * d["terminal_reduction_m"] / max(d["terminal_entry_err_m"], 1e-6)
        d["ride_drift_m"] = d["final_err_m"] - d.get("touchdown_err_m", np.nan)
        d["blind_drift_m"] = d["final_err_m"] - d.get("blind_entry_err_m", np.nan)
        d["n_rows"] = int(len(log))
        if method == "drl":
            d["drl_infer_mean_ms"] = float(r.get("mpc_solve_mean_ms", np.nan))
            d["drl_infer_p95_ms"] = float(r.get("mpc_solve_p95_ms", np.nan))
    rows.append(d)
RD = pd.DataFrame(rows)
_extra = df.drop(columns=[c for c in df.columns if c in RD.columns and c not in ("method", "run", "success")])
RD = _extra.merge(RD, on=["method", "run", "success"], how="left")
RD.to_csv(OUT / "run_details.csv", index=False, encoding="utf-8-sig")


def boot_ci(a, n=8000, seed=0, stat=np.mean):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    bs = [stat(rng.choice(a, size=len(a), replace=True)) for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cliffs_delta(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    gt = sum((x > y) for x in a for y in b); lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


METRIC_SPECS = [
    ("final_gt_hdist_m", "final_err_m", "Final landing offset (m)", "m"),
    ("descent_gt_hdist_rmse_m", None, "Descent horizontal RMSE (4.1→2.0 m) (m)", "m"),
    ("steady_track_desc_rmse_m", None, "Track+descent horizontal RMSE (m)", "m"),
    ("terminal_gt_hdist_max_m", None, "Terminal max horizontal error (m)", "m"),
    ("terminal_gt_hdist_mean_m", None, "Terminal mean horizontal error (m)", "m"),
    ("time_to_error_0p25_s", None, "Time from lock to <0.25 m (s)", "s"),
    ("tilt_max_deg", None, "Max tilt (deg)", "deg"),
    ("alt_track_rmse_m", "alt_rmse_td_m", "Altitude tracking RMSE during track+descent (m)", "m"),
    ("track_hdist_rmse_m", None, "Track-phase horizontal RMSE (m)", "m"),
    ("ride_hdist_max_m", None, "Max offset during powered+unpowered ride (m)", "m"),
    ("cmd_jitter_per_step", None, "Command jitter: mean |Δcmd| per control step (m/s)", "m/s"),
    ("cmd_jerk_mps2", None, "Command rate: mean |Δcmd|/dt (m/s²)", "m/s²"),
    ("actual_accel_mean_mps2", None, "Measured acceleration during track+descent (m/s²)", "m/s²"),
    ("cmd_sat_frac", None, "Fraction of track+descent steps at horizontal saturation", "frac"),
    ("descent_lat_std_m", None, "Lateral position std during descent (m)", "m"),
    ("terminal_entry_err_m", None, "Horizontal error at terminal hand-off h≈2.06 m (m)", "m"),
    ("blind_entry_err_m", None, "Horizontal error when entering blind descent h≈0.80 m (m)", "m"),
    ("terminal_reduction_pct", None, "Coarse-to-fine error reduction: terminal entry→blind entry (%)", "%"),
    ("mpc_solve_mean_ms", None, "Onboard per-step compute: MPCC QP / DRL inference (ms)", "ms"),
]

# ------------------------------------------------------------------ summary stats
stat_rows = []
for key_raw, key_alt, label, unit in METRIC_SPECS:
    key = key_raw if key_raw in RD.columns and RD[key_raw].notna().any() else key_alt
    if key is None or key not in RD.columns or not RD[key].notna().any():
        continue
    for m, mlab, _ in METHODS:
        a = RD[(RD.method == m) & (RD.success == True)][key].astype(float).dropna().values
        if len(a) == 0:
            continue
        lo, hi = boot_ci(a, seed=17)
        stat_rows.append({"metric": label, "unit": unit, "method": m, "n": len(a), "mean": a.mean(), "std": a.std(ddof=1) if len(a) > 1 else 0,
                          "median": np.median(a), "q25": np.quantile(a, .25), "q75": np.quantile(a, .75), "p95": np.quantile(a, .95),
                          "min": a.min(), "max": a.max(), "mean_ci_low": lo, "mean_ci_high": hi})
ST = pd.DataFrame(stat_rows)
ST.to_csv(OUT / "stats_summary.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ pairwise tests
pair_rows = []
for key_raw, key_alt, label, unit in METRIC_SPECS:
    key = key_raw if key_raw in RD.columns and RD[key_raw].notna().any() else key_alt
    if key is None or key not in RD.columns or not RD[key].notna().any():
        continue
    vals = {m: RD[(RD.method == m) & (RD.success == True)][key].astype(float).dropna().values for m, _, _ in METHODS}
    for a_m, b_m in [("original", "mpcc"), ("original", "drl"), ("mpcc", "drl"), ("original", "acmpc"), ("mpcc", "acmpc"), ("drl", "acmpc")]:
        a, b = vals[a_m], vals[b_m]
        if len(a) < 3 or len(b) < 3:
            continue
        diff = float(a.mean() - b.mean())
        rng = np.random.default_rng(23)
        bs = [rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean() for _ in range(6000)]
        try:
            mw = stats.mannwhitneyu(a, b, alternative="two-sided"); mw_p = float(mw.pvalue)
        except Exception:
            mw_p = float("nan")
        try:
            wt = stats.ttest_ind(a, b, equal_var=False); welch_p = float(wt.pvalue)
        except Exception:
            welch_p = float("nan")
        pair_rows.append({"metric": label, "comparison": f"{a_m} vs {b_m}", "mean_a": a.mean(), "mean_b": b.mean(),
                          "mean_diff_a_minus_b": diff, "diff_ci_low": float(np.percentile(bs, 2.5)), "diff_ci_high": float(np.percentile(bs, 97.5)),
                          "mannwhitney_p": mw_p, "welch_p": welch_p, "cliffs_delta": cliffs_delta(a, b),
                          "n_a": len(a), "n_b": len(b)})
PW = pd.DataFrame(pair_rows)
PW.to_csv(OUT / "pairwise_tests.csv", index=False, encoding="utf-8-sig")

# Wilson 95% CI for success rate 25/25
def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - half), min(1.0, c + half)

summary = {"success_wilson95": {m: {"k": int((RD[(RD.method == m) & (RD.success == True)]).shape[0]), "n": 25, "lo": wilson(int(RD[(RD.method == m) & (RD.success == True)].shape[0]), 25)[0], "hi": wilson(int(RD[(RD.method == m) & (RD.success == True)].shape[0]), 25)[1]} for m, _, _ in METHODS},
           "reach_success": {}}
(OUT / "stats_meta.json").write_text(json.dumps(summary, indent=2))

# ------------------------------------------------------------------ plots
plt.rcParams.update({"font.size": 9.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "grid.linestyle": "--"})

# 1) error profile vs height (track/descent/terminal)
bins = np.arange(0.0, 4.3, 0.15)
fig, axs = plt.subplots(1, 2, figsize=(13.2, 4.6))
for m, lab, c in METHODS:
    runs = [f"{REFS[m]}{i:02d}" for i in range(1, 26)]
    frames = []
    for run in runs:
        p = RES / "runs" / run / "log.csv"
        if p.exists():
            lg = pd.read_csv(p)
            frames.append(lg[lg.phase.isin(["track", "descent", "terminal"])][["h_true", "gt_hdist", "phase"]])
    if not frames:
        continue
    allg = pd.concat(frames)
    allg = allg[(allg.h_true >= 0) & (allg.h_true <= 4.25)]
    allg["hb"] = pd.cut(allg.h_true, bins)
    g = allg.groupby("hb", observed=True).gt_hdist.agg(["mean", "count", lambda s: s.quantile(.25), lambda s: s.quantile(.75)])
    g.columns = ["mean", "count", "q25", "q75"]; g = g[g["count"] >= 8]
    centers = np.array([iv.mid for iv in g.index])
    axs[0].plot(centers, g["mean"], color=c, lw=2.0, label=f"{lab} (mean)")
    axs[0].fill_between(centers, g["q25"], g["q75"], color=c, alpha=.13)
axs[0].set_xlim(4.25, 0.0); axs[0].set_xlabel("Height above roof (m) — decreasing left→right = time progression"); axs[0].set_ylabel("Horizontal error |target−UAV| (m)")
axs[0].set_title("(a) Error profile vs height: track → descent → terminal", fontsize=10.5, loc="left"); axs[0].legend(fontsize=8.2)
axs[0].set_ylim(0, max(0.9, np.nanpercentile(RD["descent_lat_std_m"].dropna(), 99) if "descent_lat_std_m" in RD else 0.9))
# 1b) terminal hand-off -> final scatter
for m, lab, c in METHODS:
    x = RD[(RD.method == m) & (RD.success == True)]
    axs[1].scatter(x["terminal_entry_err_m"], x["final_err_m"], color=c, s=28, alpha=.85, label=lab)
axs[1].set_xlabel("Horizontal error at terminal hand-off h≈2.06 m (m)"); axs[1].set_ylabel("Final landing offset (m)")
axs[1].set_title("(b) Error budget: terminal hand-off error vs final offset", fontsize=10.5, loc="left"); axs[1].legend(fontsize=8.2); axs[1].grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT / "phase_error_profile.png", dpi=170, bbox_inches="tight")

# 2) control smoothness
fig, axs = plt.subplots(1, 4, figsize=(15.5, 3.7))
for ax, (key, title, ylab) in zip(axs, [
    ("cmd_jitter_per_step", "(a) Command jitter per control step", "mean |Δcmd| (m/s)"),
    ("actual_accel_mean_mps2", "(b) Measured acceleration (track+descent)", "mean |Δv|/dt (m/s²)"),
    ("alt_rmse_td_m", "(c) Altitude tracking RMSE (track+descent)", "RMSE (m)"),
    ("cmd_sat_frac", "(d) Horizontal command saturation fraction", "fraction of steps"),
]):
    data = []; cols = []
    for m, lab, c in METHODS:
        a = RD[(RD.method == m) & (RD.success == True)][key].astype(float).dropna().values
        data.append(a); cols.append(c)
    pos = list(range(1, len(METHODS) + 1))
    bp = ax.boxplot(data, positions=pos, widths=.46, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=2), whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(.3); patch.set_edgecolor(c); patch.set_linewidth(1.5)
    for i, (a, c) in enumerate(zip(data, cols), 1):
        jit = np.random.default_rng(5 + i).uniform(-.15, .15, size=len(a))
        ax.scatter(np.full(len(a), i) + jit, a, s=14, color=c, alpha=.8, edgecolor="white", linewidth=.3, zorder=3)
    ax.set_xticks(pos); ax.set_xticklabels(["Original", "MPCC", "DRL-SAC", "AC-MPC"], fontsize=8); ax.set_title(title, fontsize=9.8, loc="left"); ax.set_ylabel(ylab)
fig.suptitle("Control effort & smoothness during visual track+descent (25 trials/controller)", fontsize=11.8, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, .94]); fig.savefig(OUT / "control_smoothness.png", dpi=170, bbox_inches="tight")

# 3) error budget bars: descent RMSE / terminal entry / terminal mean / terminal max / final
keys = [("descent_gt_hdist_rmse_m", "Descent RMSE"), ("terminal_entry_err_m", "Terminal entry"), ("terminal_gt_hdist_mean_m", "Terminal mean"), ("terminal_gt_hdist_max_m", "Terminal max"), ("final_err_m", "Final offset")]
fig, ax = plt.subplots(figsize=(10.2, 4.2))
x = np.arange(len(keys)); w = 0.26
for j, (m, lab, c) in enumerate(METHODS):
    sub = RD[(RD.method == m) & (RD.success == True)]
    means = [sub[k].astype(float).mean() for k, _ in keys]
    stds = [sub[k].astype(float).std(ddof=1) for k, _ in keys]
    off = (j - (len(METHODS) - 1) / 2.0) * w
    ax.bar(x + off, means, width=w, color=c, alpha=.82, label=lab)
    ax.errorbar(x + off, means, yerr=stds, fmt="none", ecolor="#333", elinewidth=1, capsize=2.5)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys]); ax.set_ylabel("Horizontal error (m)"); ax.grid(axis="x", alpha=0)
ax.set_title("Error budget across mission phases (mean ± std, 25 trials each)", fontsize=11, loc="left"); ax.legend(fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "error_budget.png", dpi=170, bbox_inches="tight")

print("=== stats summary (selected) ===")
for key in ["Final landing offset (m)", "Descent horizontal RMSE (4.1→2.0 m) (m)", "Terminal max horizontal error (m)", "Final landing offset", "Descent horizontal RMSE"]:
    s = ST[ST.metric == key]
    if len(s):
        for _, r in s.iterrows():
            print(f"{r['metric']:48s} {r['method']:8s} mean {r['mean']:.4f} std {r['std']:.4f} med {r['median']:.4f} p95 {r['p95']:.4f} CI[{r['mean_ci_low']:.4f},{r['mean_ci_high']:.4f}]")
print("\n=== pairwise (selected) ===")
for key in ["Final landing offset (m)", "Descent horizontal RMSE (4.1→2.0 m) (m)", "Terminal max horizontal error (m)"]:
    s = PW[PW.metric == key]
    for _, r in s.iterrows():
        print(f"{key:44s} {r['comparison']:18s} diff {r['mean_diff_a_minus_b']:+.4f} CI[{r['diff_ci_low']:+.4f},{r['diff_ci_high']:+.4f}] MWp={r['mannwhitney_p']:.4f} delta={r['cliffs_delta']:+.2f}")
print("saved under", OUT)
