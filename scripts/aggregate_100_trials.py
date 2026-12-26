"""Aggregate 25 trials per controller (PI-D, MPCC, DRL-SAC, AC-MPC) into CSV/JSON stats."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
MET = json.loads((RES / "mission_metrics.json").read_text())

GROUPS = {
    "original": {"prefix": "trials_original_", "n": 25, "label": "Original PI-D + vision feed-forward + fine terminal"},
    "mpcc": {"prefix": "trials_mpcc_", "n": 25, "label": "MPCC (N=20, contouring/lag cost, OSQP) + shared fine terminal"},
    "drl": {"prefix": "trials_drl_", "n": 25, "label": "DRL-SAC (visual-to-3D-velocity actor-critic, demo-seeded) + shared fine terminal"},
    "acmpc": {"prefix": "trials_acmpc_", "n": 25, "label": "DRL v2: AC-MPC (neural cost map + differentiable MPC, PPO + MPVE) + shared fine terminal"},
}
KEYS = [
    "final_gt_hdist_m", "final_h_true_m", "descent_gt_hdist_rmse_m", "descent_gt_hdist_mean_m",
    "descent_gt_hdist_max_m", "steady_track_desc_rmse_m", "steady_track_desc_mean_m",
    "time_to_error_0p25_s", "terminal_gt_hdist_mean_m", "terminal_gt_hdist_max_m",
    "terminal_gt_hdist_p95_m", "t_lock_sim_s", "t_touchdown_sim_s", "tilt_max_deg", "tilt_rms_deg",
    "ride_hdist_mean_m", "ride_hdist_max_m", "ride_duration_s", "target_travel_during_ride_m",
    "mpc_solve_mean_ms", "mpc_solve_p95_ms", "perc_mean_ms", "capture_to_control_ms_mean",
    "visual_offset_rmse_m", "cal_range_descent_alt_mae_m", "target_speed_during_ride_mps",
    "track_gt_hdist_mean_m", "track_gt_hdist_max_m", "descent_duration_s", "terminal_duration_s",
    "track_hdist_rmse_m", "track_hdist_mean_m", "alt_track_rmse_m", "center_err_mean_px",
]


def summarize(vals):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(a) == 0:
        return {}
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "median": float(np.median(a)), "min": float(a.min()), "max": float(a.max()),
            "p95": float(np.quantile(a, 0.95)), "n": int(len(a))}


def main():
    rows = []
    summary = {"groups": {}, "protocol": {
        "world": "traffic_mission (3 lanes, 5 vehicles, target B at 0.25 m/s east)",
        "task": "moving carrier A roof takeoff -> multi-vehicle search -> landing on moving target B -> powered co-ride 3 s + motor-kill co-ride 2 s",
        "perception": "per-frame YOLO11n domain-adapted detector + KCF fallback; capture-time attitude sync; latency propagation",
        "terminal": "shared: upper-descent visual-regression target-velocity feedforward + red-mask fine guidance (2.0 m -> 0.8 m) + proportional blind-handoff correction (0.8 m -> touchdown)",
        "success_criterion": "touchdown + powered ride 3 s + unpowered ride 2 s with |drone-target| < 0.55 m and height < 0.10 m",
        "controller_only_variable": "horizontal/vertical track+descent controller: PI-D vs MPCC vs DRL-SAC vs AC-MPC; same perception, height schedule and terminal guidance (DRL/AC-MPC altitude reference extends to 1.80 m to cross the 2.06 m hand-off trigger; shared terminal unchanged)",
        "n_per_controller": 25,
    }}
    for method, g in GROUPS.items():
        runs = [f"{g['prefix']}{i:02d}" for i in range(1, g["n"] + 1)]
        succ_runs = []
        for run in runs:
            m = MET.get(run)
            if m is None:
                rows.append({"method": method, "run": run, "outcome": "missing", "success": False})
                continue
            ok = bool(m.get("success"))
            row = {"method": method, "run": run, "outcome": m.get("outcome"), "success": ok}
            for k in KEYS:
                row[k] = m.get(k)
            rows.append(row)
            if ok:
                succ_runs.append(m)
        s = {"label": g["label"], "n_total": g["n"], "n_success": len(succ_runs),
             "success_rate_pct": 100.0 * len(succ_runs) / g["n"],
             "failures": [r["run"] for r in rows if r["method"] == method and not r["success"]]}
        for k in KEYS:
            s[k] = summarize([m.get(k) for m in succ_runs])
        summary["groups"][method] = s
    df = pd.DataFrame(rows)
    df.to_csv(RES / "trials_100_metrics.csv", index=False, encoding="utf-8-sig")
    (RES / "trials_100_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    for method, s in summary["groups"].items():
        print(f"\n== {method} n_success={s['n_success']}/{s['n_total']} ({s['success_rate_pct']:.1f}%) failures={s['failures']}")
        for k in ["final_gt_hdist_m", "descent_gt_hdist_rmse_m", "steady_track_desc_rmse_m", "terminal_gt_hdist_max_m",
                  "time_to_error_0p25_s", "tilt_max_deg", "mpc_solve_mean_ms", "ride_hdist_max_m"]:
            if k in s and s[k]:
                v = s[k]; print(f"  {k}: mean {v['mean']:.4f} std {v['std']:.4f} median {v['median']:.4f} min {v['min']:.4f} max {v['max']:.4f} p95 {v['p95']:.4f} n{v['n']}")


if __name__ == "__main__":
    main()
