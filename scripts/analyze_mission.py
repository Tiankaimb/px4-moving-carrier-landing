"""Compute mission-1 metrics from a run directory (log.csv + summary_raw.json)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]


def rmse(x):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x * x))) if len(x) else float("nan")


def analyze(run_name):
    d = PROJ / "results" / "runs" / run_name
    df = pd.read_csv(d / "log.csv")
    for c in df.columns:
        if c not in ("phase", "src", "controller", "mpc_status"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    raw = json.loads((d / "summary_raw.json").read_text())
    m = {"run": run_name, "outcome": raw["outcome"], "success": raw["success"]}
    m["controller"] = raw.get("config", {}).get("controller", "original")
    m["t_lock_sim_s"] = raw.get("t_lock_sim_s")
    m["t_touchdown_sim_s"] = raw.get("t_touchdown_sim_s")
    m["t_kill_sim_s"] = raw.get("t_kill_sim_s")
    # phase durations
    for ph in ["on_carrier", "takeoff", "search", "track", "descent", "terminal", "ride", "landed_ride"]:
        r = df[df.phase == ph]
        m[f"dur_{ph}_s"] = float(r.t.max() - r.t.min()) if len(r) else 0.0
    oc = df[df.phase == "on_carrier"]
    if len(oc) > 2:
        m["carrier_speed_onboard_mps"] = float(np.polyfit(oc.t, oc.carrier_x, 1)[0])
        m["onboard_rel_x_max_m"] = float(np.max(np.abs(oc.drone_gx - oc.carrier_x)))
        m["onboard_rel_y_max_m"] = float(np.max(np.abs(oc.drone_gy - oc.carrier_y)))
    take = df[df.phase == "takeoff"]
    if len(take):
        first = take.iloc[0]
        m["takeoff_cmd_t_s"] = float(first.t)
        m["carrier_x_at_takeoff_cmd_m"] = float(first.carrier_x)
        m["carrier_speed_at_takeoff_mps"] = float(raw["config"]["v_car"])
        m["drone_height_after_takeoff_m"] = float(take.h_true.max())
    search = df[df.phase == "search"]
    sf = search[search.new_frame == 1]
    m["search_frames"] = int(len(sf))
    if len(sf):
        # detections obtained on target B during search but deliberately not locked yet (safe-FOV criterion)
        m["search_detect_frames_before_lock"] = int(sf.src.isin(["yolo", "kcf"]).sum())
    sr = df[df.phase.isin(["track", "descent"])]
    if len(sr):
        m["track_desc_duration_s"] = float(sr.t.max() - sr.t.min())
        m["track_hdist_rmse_m"] = rmse(sr.gt_hdist)
        m["track_hdist_mean_m"] = float(sr.gt_hdist.mean())
        m["track_hdist_max_m"] = float(sr.gt_hdist.max())
        m["track_hdist_p95_m"] = float(sr.gt_hdist.quantile(0.95))
        m["alt_track_rmse_m"] = rmse(sr.h_true - sr.h_des)
        m["alt_track_mean_abs_m"] = float(np.mean(np.abs(sr.h_true - sr.h_des)))
        m["tilt_rms_deg"] = rmse(np.hypot(sr.roll, sr.pitch))
        m["tilt_max_deg"] = float(np.nanmax(np.hypot(sr.roll, sr.pitch)))
        # separate initial acquisition/approach transient from settled tracking
        trk = df[df.phase == "track"]
        if len(trk):
            close = trk[trk.gt_hdist < 0.25]
            if len(close):
                m["t_first_close_m_s"] = float(close.t.min())
                m["approach_time_from_lock_s"] = float(close.t.min() - raw["t_lock_sim_s"])
                m["lock_track_rmse_m"] = rmse(close.gt_hdist)
                m["lock_track_mean_m"] = float(close.gt_hdist.mean())
                m["lock_track_max_m"] = float(close.gt_hdist.max())
        dsc = df[df.phase == "descent"]
        if len(dsc):
            m["descent_gt_hdist_rmse_m"] = rmse(dsc.gt_hdist)
            m["descent_gt_hdist_mean_m"] = float(dsc.gt_hdist.mean())
            m["descent_gt_hdist_max_m"] = float(dsc.gt_hdist.max())
        # unified approach/settled metrics: first time horizontal error < 0.25 m after lock,
        # then stable tracking error until terminal descent starts
        pre_term = df[df.phase.isin(["track", "descent"])].sort_values("t")
        close_all = pre_term[pre_term.gt_hdist < 0.25]
        if len(close_all) and raw.get("t_lock_sim_s") is not None:
            t_close = float(close_all.t.min())
            m["time_to_error_0p25_s"] = t_close - float(raw["t_lock_sim_s"])
            steady = pre_term[pre_term.t >= t_close]
            if len(steady):
                m["steady_track_desc_mean_m"] = float(steady.gt_hdist.mean())
                m["steady_track_desc_rmse_m"] = rmse(steady.gt_hdist)
                m["steady_track_desc_max_m"] = float(steady.gt_hdist.max())
        term = df[df.phase == "terminal"]
        if len(term):
            m["terminal_gt_hdist_mean_m"] = float(term.gt_hdist.mean())
            m["terminal_gt_hdist_max_m"] = float(term.gt_hdist.max())
        sf2 = sr[sr.new_frame == 1]
        m["perception_frames"] = int(len(sf2))
        if len(sf2):
            m["perception_success_pct"] = float(100.0 * (sf2.ok == 1).mean())
            vc = sf2.src.value_counts()
            m["src_yolo_frames"] = int(vc.get("yolo", 0)); m["src_kcf_frames"] = int(vc.get("kcf", 0)); m["src_lost_frames"] = int(vc.get("lost", 0))
            m["latency_mean_ms"] = float(sf2.frame_age_ms.mean()); m["latency_p95_ms"] = float(sf2.frame_age_ms.quantile(0.95))
            if "cap_latency_ms" in sf2.columns and sf2.cap_latency_ms.notna().any():
                m["capture_to_control_ms_mean"] = float(sf2.cap_latency_ms.mean())
                m["capture_to_control_ms_p95"] = float(sf2.cap_latency_ms.quantile(0.95))
            m["perc_mean_ms"] = float(sf2.perc_ms.mean()); m["perc_p95_ms"] = float(sf2.perc_ms.quantile(0.95))
            m["yolo_ms_mean"] = float(sf2.t_yolo_ms[sf2.yolo_ran == 1].mean()) if (sf2.yolo_ran == 1).any() else float("nan")
            m["kcf_ms_mean"] = float(sf2.t_kcf_ms[sf2.t_kcf_ms > 0].mean()) if (sf2.t_kcf_ms > 0).any() else float("nan")
            m["yolo_conf_mean"] = float(sf2.conf[sf2.src == "yolo"].mean())
            dd = sf2.dropna(subset=["dist_est", "gt_range"])
            if len(dd):
                e = dd.dist_est - dd.gt_range
                m["range_est_mae_m"] = float(np.mean(np.abs(e))); m["range_est_rmse_m"] = rmse(e)
                m["range_est_rel_err_pct"] = float(100.0 * np.mean(np.abs(e) / dd.gt_range))
            ee = sf2.dropna(subset=["e_n_est", "e_e_est"])
            if len(ee):
                m["visual_offset_rmse_m"] = rmse(np.hypot(ee.e_n_est - ee.gt_en, ee.e_e_est - ee.gt_ee))
                m["center_err_mean_px"] = float(np.hypot(ee.u_px - 159.5, ee.v_px - 119.5).mean())
            # calibrated monocular relative-distance (vertical height) & slant range estimate
            ww = sf2.dropna(subset=["w_px", "h_true", "gt_range"])
            if len(ww):
                w_eff = 1.11238151 * ww.w_px - 10.81810827
                d_cal = 135.0 * 1.4 / w_eff
                ev = d_cal - ww.h_true
                es = np.sqrt(d_cal ** 2 + ww.e_n_est.fillna(0) ** 2 + ww.e_e_est.fillna(0) ** 2) - ww.gt_range
                m["cal_range_alt_mae_m"] = float(np.mean(np.abs(ev)))
                m["cal_range_alt_rel_err_pct"] = float(100.0 * np.mean(np.abs(ev) / ww.h_true))
                m["cal_range_slant_mae_m"] = float(np.mean(np.abs(es)))
                m["cal_range_slant_rel_err_pct"] = float(100.0 * np.mean(np.abs(es) / ww.gt_range))
                ds2 = ww[ww.phase == "descent"]
                if len(ds2):
                    ww2 = ds2
                    w_eff2 = 1.11238151 * ww2.w_px - 10.81810827
                    d_cal2 = 135.0 * 1.4 / w_eff2
                    ev2 = d_cal2 - ww2.h_true
                    es2 = np.sqrt(d_cal2 ** 2 + ww2.e_n_est.fillna(0) ** 2 + ww2.e_e_est.fillna(0) ** 2) - ww2.gt_range
                    m["cal_range_descent_alt_mae_m"] = float(np.mean(np.abs(ev2)))
                    m["cal_range_descent_alt_rel_err_pct"] = float(100.0 * np.mean(np.abs(ev2) / ww2.h_true))
                    m["cal_range_descent_slant_mae_m"] = float(np.mean(np.abs(es2)))
                    m["cal_range_descent_slant_rel_err_pct"] = float(100.0 * np.mean(np.abs(es2) / ww2.gt_range))
        # target speed while tracking/landing
        m["target_speed_track_mps"] = float(np.polyfit(sr.t, sr.target_x, 1)[0])
        if "mpc_solve_ms" in sr.columns and sr.mpc_solve_ms.notna().any():
            ms = sr.mpc_solve_ms.dropna()
            m["mpc_solve_mean_ms"] = float(ms.mean()); m["mpc_solve_p95_ms"] = float(ms.quantile(0.95)); m["mpc_solve_max_ms"] = float(ms.max())
            if "mpc_status" in sr.columns:
                m["mpc_solved_pct"] = float(100.0 * (sr.mpc_status.astype(str) == "solved").mean())
        if "vt_n_est" in sr.columns and sr.vt_n_est.notna().any():
            vv = sr.dropna(subset=["vt_n_est", "vt_e_est"])
            if len(vv):
                m["vt_est_n_mean_mps"] = float(vv.vt_n_est.mean()); m["vt_est_e_mean_mps"] = float(vv.vt_e_est.mean())
    # touchdown / ride
    ride = df[df.phase.isin(["ride", "landed_ride"])]
    if len(ride):
        m["ride_duration_s"] = float(ride.t.max() - ride.t.min())
        m["ride_hdist_mean_m"] = float(ride.gt_hdist.mean())
        m["ride_hdist_max_m"] = float(ride.gt_hdist.max())
        m["ride_alt_mean_m"] = float(ride.h_true.mean())
        m["target_travel_during_ride_m"] = float(ride.target_x.max() - ride.target_x.min())
        m["target_speed_during_ride_mps"] = float(np.polyfit(ride.t, ride.target_x, 1)[0])
    # moving landing: target displacement between descent start and ride end
    if raw.get("t_touchdown_sim_s") is not None:
        m["touchdown_t_s"] = raw["t_touchdown_sim_s"]
        desc0 = df[df.phase == "descent"].t.min()
        m["descent_duration_s"] = float(raw["t_touchdown_sim_s"] - desc0)
        tride = df[df.phase == "ride"].target_x
        if len(tride):
            m["target_travel_during_landing_m"] = float(tride.max() - tride.min())
        m["touchdown_target_x_m"] = raw["final_target_x_m"]
    m["final_gt_hdist_m"] = raw["final_gt_hdist_m"]
    m["final_h_true_m"] = raw["final_h_true_m"]
    m["final_drone_x_m"] = raw["final_drone_x_m"]
    m["final_target_x_m"] = raw["final_target_x_m"]
    m["raw_frames"] = raw["raw_frames_saved"]
    return m, df


if __name__ == "__main__":
    names = sys.argv[1:] or ["m1"]
    out = {}
    for n in names:
        try:
            m, df = analyze(n)
            out[n] = m
            print("\n==", n, "==")
            for k, v in m.items():
                print(f"  {k}: {v}")
        except Exception as e:
            print("skip", n, e)
    if out:
        mpath = PROJ / "results" / "mission_metrics.json"
        merged = {}
        if mpath.exists():
            try:
                merged = json.loads(mpath.read_text())
            except Exception:
                merged = {}
        merged.update(out)
        mpath.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
