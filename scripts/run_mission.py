"""Mission 1: moving-carrier take-off -> multi-vehicle search -> moving-target landing.

Sequence:
  1. UAV sits armed on roof of moving carrier A; all 5 cars drive east at V_CAR.
  2. PX4 auto-takeoff from the moving carrier roof (no assumption of a static pad).
  3. Offboard search: fly east above the convoy, YOLO scans downward camera frames;
     only target B carries the red-H pad, other 4 cars are distractors.
  4. On first YOLO detection: track B with YOLO(anchor every 3 frames)+KCF(every frame),
     servo horizontally with PI velocity control in world NED + damping.
  5. Descend visually while B keeps driving; in final blind segment freeze the target
     velocity estimate (low-passed UAV horizontal velocity) and descend onto the roof.
  6. Touchdown on moving B: keep matching velocity for RIDE_S seconds while B moves,
     then cut motors and verify the UAV keeps riding on B.
"""
from __future__ import annotations
import argparse
import asyncio
import csv
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
from pv.gz_io import GzIO, VEHICLES, DRONE, CARRIER, TARGET, ROOF_TOP, quat_to_yaw
from pv.flight import Flight
from pv.yolo_kcf import YoloKcfTracker, FOCAL_PX, PAD_SIZE_M, IMG_W, IMG_H
from pv.mpcc import MPCCController, TargetVelocityEstimator

MODEL = str(PROJ / "models" / "traffic_yolo11n.pt")


@dataclass
class MissionConfig:
    name: str = "default"
    controller: str = "original"      # 'original', 'mpcc', 'drl' (SAC) or 'acmpc' (Actor-Critic MPC)
    v_car: float = 0.25              # all cars drive east at this speed (m/s)
    search_speed: float = 1.10       # offboard east search speed (m/s)
    hover_h: float = 4.10            # height above carrier roof contact point (m)
    takeoff_action_alt: float = 4.95 # PX4 action takeoff altitude setpoint
    kp: float = 1.00                 # horizontal PI: proportional gain (1/s)
    ki: float = 0.36                 # integral gain (1/s^2)
    kd: float = 0.10                 # velocity damping gain
    vmax_track: float = 1.35
    i_limit: float = 0.45
    kz: float = 1.25
    vz_limit: float = 0.85
    descend_rate: float = 0.24
    terminal_h: float = 2.00         # switch to blind terminal descent below this height
    terminal_vd: float = 0.22        # m/s downward in terminal descent
    terminal_k: float = 0.27         # 1/s blind-handoff offset correction (k * T_blind ~ 1)
    terminal_corr_limit: float = 0.08  # m/s cap on blind handoff correction
    fine_min_h: float = 0.80         # red-mask low-altitude fine guidance active above this height
    fine_kp: float = 1.0             # 1/s proportional gain around regression feed-forward
    fine_corr_limit: float = 0.30    # m/s cap on fine-guidance correction
    ride_vd: float = 0.035           # small pressing velocity during ride check
    ride_seconds: float = 3.0        # required powered co-moving ride after touchdown
    landed_ride_seconds: float = 2.0 # additional unpowered ride after motor kill
    carrier_ride_s: float = 1.2      # show co-moving on carrier before takeoff
    settle_seconds: float = 1.0      # required stable visual lock before descending
    max_track_wait: float = 16.0
    acquire_radius: float = 2.8      # only lock when pad is safely inside FOV (m ground offset)
    yolo_period: int = 3
    conf: float = 0.25
    # MPCC parameters (used when controller == 'mpcc')
    mpcc_N: int = 20
    mpcc_dt: float = 0.10
    mpcc_tau: float = 0.16
    mpcc_qc: float = 4.0
    mpcc_ql: float = 1.2
    mpcc_qu: float = 0.30
    mpcc_qdu: float = 1.0
    mpcc_terminal_scale: float = 3.0
    mpcc_vmax: float = 0.95
    # DRL (demo-seeded SAC vision-to-control) parameters
    drl_model: str = "models/drl_sac_actor.pt"
    drl_floor_h: float = 1.80          # aim through the 2.06 m terminal hand-off trigger
    acmpc_model: str = "models/acmpc_policy.pt"
    acmpc_iters: int = 40


COLUMNS = [
    "t", "phase", "frame_id", "new_frame", "raw_idx", "src", "ok", "conf",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h", "yolo_ran", "yolo_x", "yolo_y", "yolo_w", "yolo_h",
    "t_yolo_ms", "t_kcf_ms", "perc_ms", "u_px", "v_px", "w_px", "dist_est", "e_n_est", "e_e_est",
    "measurement_age", "cmd_vn", "cmd_ve", "cmd_vd", "cmd_yaw", "cmd_clipped",
    "h_true", "h_des", "alt_px4", "drone_n", "drone_e", "drone_d", "vn_actual", "ve_actual", "vd_actual",
    "roll", "pitch", "yaw", "drone_gx", "drone_gy", "drone_gz", "drone_gyaw",
    "carrier_x", "carrier_y", "target_x", "target_y", "target_z",
    "car_c_x", "car_c_y", "car_d_x", "car_d_y", "car_e_x", "car_e_y",
    "gt_en", "gt_ee", "gt_hdist", "gt_range", "gt_u", "gt_v", "gt_bw", "gt_bh",
    "i_n", "i_e", "vff_n", "vff_e", "vterm_n", "vterm_e", "fine_n_est", "fine_e_est", "fine_active", "blind_active",
    "controller", "vt_n_est", "vt_e_est", "mpc_solve_ms", "mpc_status",
    "cap_latency_ms", "cap_qw", "cap_qx", "cap_qy", "cap_qz", "frame_age_ms", "wall_time", "control_time",
]


def fnum(v, nd=5):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ""
        return round(float(v), nd)
    return v


def red_bbox(rgb):
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    mask = (r > 150) & (r > g * 2.2) & (r > b * 2.0)
    ys, xs = np.where(mask)
    if len(xs) < 25:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def quat_to_rot(w, x, y, z):
    """Rotation matrix from body (Gazebo FLU, x forward/y left/z up) to world ENU."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pixel_to_world_offset(u, v, height_m, quat_wxyz):
    """Tilt/yaw-compensated downward-camera ray-ground intersection.

    Camera-to-body calibration at level attitude: ray in body FLU is
    (-dv/F, -du/F, -1).  Rotate ray with current attitude, intersect the
    horizontal roof plane h metres below, return ground offset in NED
    (north_m, east_m).  Compensates for pitch/roll-induced camera shift.
    """
    R = quat_to_rot(*quat_wxyz)
    du = (u - (IMG_W - 1) / 2.0) / FOCAL_PX
    dv = (v - (IMG_H - 1) / 2.0) / FOCAL_PX
    ray_body = np.array([-dv, -du, -1.0])
    ray_world = R @ ray_body
    if ray_world[2] > -0.25:
        ray_world[2] = -0.25
    s = height_m / (-ray_world[2])
    east = float(s * ray_world[0])
    north = float(s * ray_world[1])
    return north, east


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="default")
    ap.add_argument("--controller", default="original", choices=["original", "mpcc", "drl", "acmpc"])
    ap.add_argument("--run-name", default="mission_try1")
    ap.add_argument("--save-raw", action="store_true", default=True)
    ap.add_argument("--no-raw", action="store_true")
    ap.add_argument("--timeout-wall", type=float, default=0.0, help="0 -> computed from sim durations*4")
    args, unknown = ap.parse_known_args()
    if args.no_raw:
        args.save_raw = False
    g = MissionConfig(name=args.config)
    g.controller = args.controller
    # optional config overrides for tuning
    for a in unknown:
        if a.startswith("--kp="):
            g.kp = float(a.split("=")[1])
        elif a.startswith("--ki="):
            g.ki = float(a.split("=")[1])
        elif a.startswith("--kd="):
            g.kd = float(a.split("=")[1])
        elif a.startswith("--vmax="):
            g.vmax_track = float(a.split("=")[1])
        elif a.startswith("--search-speed="):
            g.search_speed = float(a.split("=")[1])
        elif a.startswith("--descend-rate="):
            g.descend_rate = float(a.split("=")[1])
        elif a.startswith("--terminal-vd="):
            g.terminal_vd = float(a.split("=")[1])
        elif a.startswith("--hover-h="):
            g.hover_h = float(a.split("=")[1])
        elif a.startswith("--ride-seconds="):
            g.ride_seconds = float(a.split("=")[1])
        elif a.startswith("--mpcc-vmax="):
            g.mpcc_vmax = float(a.split("=")[1])
        elif a.startswith("--mpcc-qc="):
            g.mpcc_qc = float(a.split("=")[1])
        elif a.startswith("--mpcc-ql="):
            g.mpcc_ql = float(a.split("=")[1])
        elif a.startswith("--mpcc-N="):
            g.mpcc_N = int(a.split("=")[1])
        elif a.startswith("--yolo-period="):
            g.yolo_period = int(a.split("=")[1])
        elif a.startswith("--mpcc-qu="):
            g.mpcc_qu = float(a.split("=")[1])
        elif a.startswith("--mpcc-qdu="):
            g.mpcc_qdu = float(a.split("=")[1])
        elif a.startswith("--mpcc-tau="):
            g.mpcc_tau = float(a.split("=")[1])
        elif a.startswith("--terminal-k="):
            g.terminal_k = float(a.split("=")[1])
        elif a.startswith("--terminal-corr-limit="):
            g.terminal_corr_limit = float(a.split("=")[1])
        elif a.startswith("--drl-model="):
            g.drl_model = a.split("=", 1)[1]
        elif a.startswith("--acmpc-model="):
            g.acmpc_model = a.split("=", 1)[1]
        elif a.startswith("--acmpc-iters="):
            g.acmpc_iters = int(a.split("=")[1])

    run_name = args.run_name
    run_dir = PROJ / "results" / "runs" / run_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(g), indent=2))
    tmp_raw = Path("/dev/shm") / f"veh_raw_{run_name}"
    if tmp_raw.exists():
        shutil.rmtree(tmp_raw)
    tmp_raw.mkdir(parents=True)

    gz = GzIO()
    assert gz.wait_ready(12.0), "Gazebo topics not ready"
    print("Gazebo ready; initial vehicles:", {n: tuple(round(v, 3) for v in gz.pose(n)[:3]) for n in [DRONE] + VEHICLES}, flush=True)
    tracker = YoloKcfTracker(MODEL, imgsz=320, conf=g.conf, yolo_period=g.yolo_period)
    print("YOLO+KCF loaded", flush=True)
    mpc = None
    vt_estimator = None
    drl_actor = None
    drl_dp = None
    drl_tracker = None
    acmpc_pol = None
    acmpc_mod = None
    if g.controller == "mpcc":
        mpc = MPCCController(N=g.mpcc_N, dt=g.mpcc_dt, tau_v=g.mpcc_tau, q_contour=g.mpcc_qc,
                             q_lag=g.mpcc_ql, q_control=g.mpcc_qu, q_du=g.mpcc_qdu,
                             terminal_scale=g.mpcc_terminal_scale, vmax=g.mpcc_vmax)
        vt_estimator = TargetVelocityEstimator(window_s=8.0, min_span_s=0.35, alpha=0.15, freeze_height=2.5)
        print("MPCC controller initialized: N=%d dt=%.2f tau=%.2f qc=%.1f ql=%.1f qu=%.3f qdu=%.2f vmax=%.2f" %
              (g.mpcc_N, g.mpcc_dt, g.mpcc_tau, g.mpcc_qc, g.mpcc_ql, g.mpcc_qu, g.mpcc_qdu, g.mpcc_vmax), flush=True)
    if g.controller == "drl":
        import pv.drl_policy as drl_dp_mod
        drl_dp = drl_dp_mod
        model_path = Path(g.drl_model)
        if not model_path.is_absolute():
            model_path = PROJ / model_path
        drl_actor, drl_meta = drl_dp.load_actor(model_path)
        drl_tracker = drl_dp.VisualVelocityTracker()
        print("DRL controller initialized: model=%s obs_dim=%d act_dim=%d action_scale=%s stage=%s" % (
            model_path.name, drl_meta.get("obs_dim", drl_dp.OBS_DIM), drl_meta.get("act_dim", drl_dp.ACT_DIM),
            drl_meta.get("action_scale"), drl_meta.get("stage")), flush=True)
    if g.controller == "acmpc":
        import pv.drl_policy as drl_dp_mod
        import pv.acmpc as acmpc_mod
        drl_dp = drl_dp_mod
        _am = acmpc_mod
        model_path = Path(g.acmpc_model)
        if not model_path.is_absolute():
            model_path = PROJ / model_path
        acmpc_pol, _critic, _ck = _am.load_acmpc(model_path)
        g.acmpc_iters = int(_ck.get("config", {}).get("mpc_iters_eval", g.acmpc_iters))
        drl_tracker = drl_dp.VisualVelocityTracker()
        print("AC-MPC controller initialized: model=%s stage=%s mpc_N=%d mpc_dt=%.2f iters=%d best_iter=%s" % (
            model_path.name, _ck.get("config", {}).get("stage"), _am.MPC_N, _am.MPC_DT, g.acmpc_iters,
            _ck.get("config", {}).get("best_iter")), flush=True)

    f = Flight()
    await f.connect()
    armable = await f.wait_armable(45.0)
    print("MAVSDK connected; armable=", armable, flush=True)
    # Preflight EKF/attitude stabilisation guard: occasionally PX4 reports armable
    # before roll/pitch/yaw have settled; taking off in that state can tumble the
    # vehicle during the hand-over from carrier to airborne (observed in one batch
    # trial: yaw 79 deg, roll -3 deg at t=0 -> unstable takeoff).  Wait until
    # roll/pitch < 3.5 deg and yaw is in the nominal east-heading band for 1.0 s
    # of simulation time before reading the initial attitude / arming.
    w0 = time.time(); stable_since = None; att_ok = False
    while time.time() - w0 < 12.0:
        a = await f.attitude()
        if all(math.isfinite(v) for v in a) and abs(a[0]) < 3.5 and abs(a[1]) < 3.5 and 88.0 <= a[2] <= 104.0:
            if stable_since is None:
                stable_since = gz.now()
            elif gz.now() - stable_since >= 1.0:
                att_ok = True
                break
        else:
            stable_since = None
        await asyncio.sleep(0.04)
    print("preflight attitude stabilised ok=%s att=(%.2f,%.2f,%.2f)" % (att_ok, a[0], a[1], a[2]), flush=True)
    if not att_ok:
        # PX4/EKF occasionally boots with a wrong yaw estimate (e.g. -17 deg / 80 deg)
        # and never converges to the nominal east-heading band.  Taking off in that
        # state tumbles the vehicle.  Abort before arming; the batch runner/operator
        # should start a fresh SITL instance for this trial (preflight anomaly is not
        # a controller failure).
        print("PREFLIGHT_FAILED: attitude not stabilised; abort before arming", flush=True)
        (run_dir / "summary_raw.json").write_text(json.dumps({
            "run_name": run_name, "config": asdict(g), "outcome": "failed_preflight",
            "abort_reason": "preflight attitude not stabilised", "success": False,
            "raw_frames_saved": 0, "t_total_sim_s": 0.0,
        }, indent=2))
        return
    pv0 = await f.pv(); att0 = await f.attitude()
    yaw_hold = float(att0[2])
    dpose0 = gz.pose(DRONE)
    touch_z = float(dpose0[2])
    print(f"initial pv={tuple(round(v,3) for v in pv0)} att={tuple(round(v,2) for v in att0)} drone_gz={tuple(round(v,3) for v in dpose0[:3])} yaw_hold={yaw_hold:.2f}", flush=True)

    # Arm while parked on stationary carrier roof; then start convoy and take off from moving carrier.
    await f.drone.action.set_takeoff_altitude(float(g.takeoff_action_alt))
    await f.wait_armable(25.0)
    await f.drone.action.arm()
    print("ARMED on carrier roof", flush=True)

    stop_drive = asyncio.Event()

    async def drive_loop():
        while not stop_drive.is_set():
            try:
                for n in VEHICLES:
                    gz.command_vehicle(n, g.v_car, 0.0)
            except Exception:
                pass
            await asyncio.sleep(0.02)

    drive_task = asyncio.create_task(drive_loop())
    await asyncio.sleep(0.15)

    csv_path = run_dir / "log.csv"
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_f, fieldnames=COLUMNS)
    writer.writeheader()

    t_start = gz.now()
    phase = "on_carrier"
    last_fid = -1
    raw_saved = 0
    takeoff_cmd_sim = None
    offboard_ok = False
    t_search_start = None
    t_lock = None
    t_desc_start = None
    t_terminal = None
    t_touchdown = None
    t_kill = None
    I_n = I_e = 0.0
    last_meas_sim = None
    last_e = None
    vff_n = vff_e = 0.0
    vff_sum_n = vff_sum_e = 0.0
    vff_count = 0
    vreg_t = []
    vreg_n = []
    vreg_e = []
    vreg_ok = False
    vterm_n = vterm_e = 0.0
    last_fine = None
    fine_e_last_n = fine_e_last_e = 0.0
    fine_cmd_n = fine_cmd_e = None
    blind_cmd_n = blind_cmd_e = None
    vff_init = False
    last_ctrl_sim = None
    settled_time = 0.0
    touch_stable = 0
    ride_good_time = 0.0
    ride_start = None
    ride_errors = []
    outcome = "in_progress"
    abort_reason = None
    cmd_vn = cmd_ve = cmd_vd = 0.0
    clipped = 0
    last_out = None
    last_meas = None
    final_ok = False
    max_h_error_during_ride = 0.0
    last_mpc_u = (0.0, 0.0)
    vt_n_est = vt_e_est = 0.0
    vt_valid = False
    mpc_solve_ms = float("nan")
    mpc_status = ""
    # DRL visual-feature state (bbox geometry + visual offset velocity estimate)
    drl_vis = None
    drl_last_vis_t = None
    drl_prev_cmd = np.zeros(3, dtype=np.float32)
    drl_need_reset = False
    drl_action = np.zeros(3, dtype=np.float32)
    drl_last_cmd = None
    drl_vt_filt = None
    pose_hist = []

    def sample_pose(t_query):
        """Interpolate Gazebo drone pose at a camera capture timestamp."""
        if not pose_hist:
            return None
        if t_query <= pose_hist[0][0]:
            return pose_hist[0][1]
        if t_query >= pose_hist[-1][0]:
            return pose_hist[-1][1]
        for i in range(len(pose_hist) - 1, 0, -1):
            t1, p1 = pose_hist[i]
            t0, p0 = pose_hist[i - 1]
            if t0 <= t_query <= t1:
                a = (t_query - t0) / max(t1 - t0, 1e-9)
                p = tuple((1.0 - a) * p0[j] + a * p1[j] for j in range(7))
                # renormalise quaternion part
                qn = math.sqrt(sum(p[j] * p[j] for j in range(3, 7)))
                if qn > 1e-9:
                    p = p[:3] + tuple(p[j] / qn for j in range(3, 7))
                return p
        return pose_hist[-1][1]
    # wall budget generous: sim mission ~55s at RTF~0.55 => ~100s wall; allow 6x safety + overhead
    wall_deadline = time.time() + (args.timeout_wall if args.timeout_wall > 0 else 420.0)

    try:
        while time.time() < wall_deadline:
            loop_t = time.time()
            sim_now = gz.now()
            pv = await f.pv(); att = await f.attitude()
            dn, de, dd, vna, vea, vda = pv
            roll, pitch, yaw = att
            alt_px4 = -dd
            gpose = gz.pose(DRONE); tpose = gz.pose(TARGET); apos = gz.pose(CARRIER)
            cpos, dpos, epos = gz.pose("car_c"), gz.pose("car_d"), gz.pose("car_e")
            dgx, dgy, dgz = gpose[0], gpose[1], gpose[2]
            dgyaw = quat_to_yaw(gpose[3], gpose[4], gpose[5], gpose[6])
            pose_hist.append((sim_now, gpose))
            if len(pose_hist) > 320:
                del pose_hist[:60]
            tx, ty, tz = tpose[0], tpose[1], tpose[2]
            ax, ay = apos[0], apos[1]
            h_true = dgz - touch_z
            gt_en, gt_ee = ty - dgy, tx - dgx
            gt_hdist = math.hypot(gt_en, gt_ee)
            gt_range = math.sqrt(gt_hdist * gt_hdist + max(h_true, 0.0) ** 2)

            # ---------- phase transitions independent of new frame ----------
            if phase == "on_carrier":
                if sim_now - t_start >= g.carrier_ride_s:
                    phase = "takeoff"
                    await f.drone.action.takeoff()
                    takeoff_cmd_sim = gz.now()
                    print("TAKEOFF from moving carrier commanded at sim t=%.2f, carrier_x=%.2f, drone_rel_x=%.3f" % (takeoff_cmd_sim - t_start, ax, dgx - ax), flush=True)
            elif phase == "takeoff":
                if h_true >= g.hover_h - 0.35 or sim_now - takeoff_cmd_sim > 16.0:
                    print("airborne h=%.2f at sim t=%.2f -> starting Offboard" % (h_true, sim_now - t_start), flush=True)
                    offboard_ok = await f.start_offboard_velocity(yaw_hold)
                    phase = "search"
                    t_search_start = gz.now()
                    print("OFFBOARD search started ok=%s at sim t=%.2f" % (offboard_ok, t_search_start - t_start), flush=True)
                    continue

            # ---------- perception only during search/track/descent ----------
            out = None
            new_frame = False
            gt_bbox = None
            cap_pose = None
            cap_lat = float("nan")
            fid = gz.frame_id
            if fid != last_fid:
                snap = gz.snapshot_with_time()
                if snap is not None:
                    new_frame = True
                    last_fid = fid
                    frame_id, frame_time, frame_sim_time, rgb_frame = snap
                    cap_sim = float(frame_sim_time or 0.0)
                    if not (sim_now - 0.8 <= cap_sim <= sim_now + 0.02):
                        cap_sim = sim_now
                    # Pose_V header stamps are Gazebo sim time at 50 Hz: interpolate
                    # the physical attitude at the exact camera capture timestamp.
                    cap_pose = gz.pose_at(cap_sim)
                    if cap_pose is None:
                        cap_pose = gpose
                    cap_lat = max(0.0, sim_now - cap_sim)
                    p_now_sync = gz.pose_at(sim_now)
                    if p_now_sync is None:
                        p_now_sync = gpose
                    frame_bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
                    gt_bbox = red_bbox(rgb_frame)
                    if args.save_raw:
                        cv2.imwrite(str(tmp_raw / f"frame_{raw_saved:05d}.jpg"), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if phase in ("search", "track", "descent"):
                        out = tracker.process(frame_bgr)
                        last_out = out
                        if out.ok and out.bbox is not None:
                            x, y, w, h = out.bbox
                            u, v = x + w / 2.0, y + h / 2.0
                            dist_est = FOCAL_PX * PAD_SIZE_M / max(0.5 * (w + h), 1e-6)
                            # Tilt/yaw geometry evaluated at the frame capture pose, then
                            # propagated to the current time using the measured drone
                            # displacement and current target-velocity estimate.
                            h_geom = max(cap_pose[2] - ROOF_TOP, 0.05)
                            h_use = h_geom
                            e_n_cap, e_e_cap = pixel_to_world_offset(u, v, h_geom, cap_pose[3:7])
                            e_n = e_n_cap - (p_now_sync[1] - cap_pose[1]) + vt_n_est * cap_lat
                            e_e = e_e_cap - (p_now_sync[0] - cap_pose[0]) + vt_e_est * cap_lat
                            last_meas = (e_n, e_e, u, v, dist_est, h_use, w, h)
                            last_meas_sim = sim_now
                            bbox_inside = (x > 2.0 and y > 2.0 and x + w < IMG_W - 2.0 and y + h < IMG_H - 2.0)
                            if phase == "search" and sim_now - t_search_start > 0.05 and bbox_inside and math.hypot(e_n, e_e) <= g.acquire_radius:
                                phase = "track"
                                t_lock = sim_now
                                I_n = I_e = 0.0
                                settled_time = 0.0
                                last_ctrl_sim = sim_now
                                vff_n = 0.0; vff_e = 0.0
                                vff_sum_n = vff_sum_e = 0.0
                                vff_count = 0
                                vreg_t.clear(); vreg_n.clear(); vreg_e.clear()
                                vreg_ok = False
                                vterm_n = vterm_e = 0.0
                                last_fine = None
                                fine_e_last_n = fine_e_last_e = 0.0
                                fine_cmd_n = fine_cmd_e = None
                                blind_cmd_n = blind_cmd_e = None
                                vff_init = True
                                drl_need_reset = True
                                drl_vis = None
                                drl_last_vis_t = None
                                drl_prev_cmd = np.zeros(3, dtype=np.float32)
                                drl_last_cmd = None
                                drl_vt_filt = None
                                print("TARGET ACQUIRED at sim t=%.2f src=%s conf=%.2f bbox=(%.1f,%.1f,%.1f,%.1f) h=%.2f err=(%.2f,%.2f)" % (sim_now - t_start, out.source, out.conf, x, y, w, h, h_true, e_n, e_e), flush=True)
                            if g.controller == "mpcc" and phase in ("track", "descent") and vt_estimator is not None:
                                # Use the drone world position (Gazebo pose, acting as a
                                # high-quality VIO/localisation estimate) + vision offset;
                                # PX4 local position occasionally jumps under fast RTF.
                                vt_vec = vt_estimator.update(sim_now, dgy, dgx, e_n, e_e, h_true)
                                vt_n_est, vt_e_est = float(vt_vec[0]), float(vt_vec[1])
                                vt_valid = vt_estimator.valid
                            if g.controller in ("drl", "acmpc") and phase in ("track", "descent") and drl_dp is not None:
                                # Visual observation for the DRL policy: bbox geometry +
                                # visually-derived ground offset / image-difference velocity.
                                if drl_need_reset:
                                    drl_tracker.reset()
                                    drl_prev_cmd = np.zeros(3, dtype=np.float32)
                                    drl_last_cmd = None
                                    drl_need_reset = False
                                edot = drl_tracker.update(sim_now, e_n, e_e)
                                # Raw frame-difference target velocity is noisy (pixel bbox
                                # jitter amplified by 1/dt).  Deployment uses a heavily
                                # filtered, physically bounded estimate; the same feature
                                # semantics as training but smoother for the slower PX4
                                # east-velocity response (no ground-truth velocity used).
                                vt_raw = np.clip(np.array([vna, vea], dtype=np.float32) + edot, -1.2, 1.2)
                                if drl_vt_filt is None:
                                    drl_vt_filt = vt_raw.copy()
                                else:
                                    drl_vt_filt = 0.80 * drl_vt_filt + 0.20 * vt_raw
                                drl_vt_filt = np.clip(drl_vt_filt, np.array([-0.25, 0.02], dtype=np.float32), np.array([0.30, 0.48], dtype=np.float32))
                                vt_vec = drl_vt_filt
                                drl_vis = {
                                    "du": (u - (IMG_W - 1) / 2.0) / (IMG_W / 2.0),
                                    "dv": (v - (IMG_H - 1) / 2.0) / (IMG_H / 2.0),
                                    "w_norm": float(w) / IMG_W, "h_norm": float(h) / IMG_H,
                                    "e_n": float(e_n), "e_e": float(e_e),
                                    "edot_n": float(edot[0]), "edot_e": float(edot[1]),
                                    "vt_n_est": float(vt_vec[0]), "vt_e_est": float(vt_vec[1]),
                                }
                                drl_last_vis_t = sim_now
                                vt_n_est, vt_e_est = float(vt_vec[0]), float(vt_vec[1])
                                vt_valid = True
                            # Target ground-velocity regression samples over the stable upper-descent
                            # window: target position in NED = drone world position (Gazebo pose) +
                            # latency-compensated vision offset.  In simulation the pose plays the
                            # role of a high-quality VIO/localisation estimate; using the PX4 local
                            # position here was sensitive to occasional EKF local-position jumps.
                            if phase in ("track", "descent") and 2.05 <= h_true <= 3.60:
                                vreg_t.append(sim_now)
                                vreg_n.append(dgy + e_n)
                                vreg_e.append(dgx + e_e)
                        else:
                            pass
                    # Low-altitude coarse-to-fine: in terminal descent the red-H pad is large
                    # and the full pad is within the image down to ~0.8 m.  Use the red-mask
                    # bounding-box centre (colour blob) as an accurate close-range landmark,
                    # with the same capture-pose geometry and latency propagation.
                    if phase == "terminal" and gt_bbox is not None:
                        fx0, fy0, fx1, fy1 = gt_bbox
                        fw, fh = fx1 - fx0, fy1 - fy0
                        full_pad = (fx0 > 2 and fy0 > 2 and fx1 < IMG_W - 2 and fy1 < IMG_H - 2)
                        if full_pad and fw >= 12 and fh >= 12 and 0.55 <= fw / max(fh, 1) <= 1.80:
                            fu = (fx0 + fx1 - 1) / 2.0
                            fv = (fy0 + fy1 - 1) / 2.0
                            h_geom_f = max(cap_pose[2] - ROOF_TOP, 0.05)
                            en_c, ee_c = pixel_to_world_offset(fu, fv, h_geom_f, cap_pose[3:7])
                            efn = en_c - (p_now_sync[1] - cap_pose[1]) + vff_n * cap_lat
                            efe = ee_c - (p_now_sync[0] - cap_pose[0]) + vff_e * cap_lat
                            last_fine = (efn, efe, sim_now, fu, fv, fw, fh)
                    last_fid = frame_id
            else:
                frame_time = gz.frame_time
            raw_idx = raw_saved if new_frame else ""
            if new_frame:
                raw_saved += 1

            # target poses for logging
            car_cx, car_cy = cpos[0], cpos[1]
            car_dx, car_dy = dpos[0], dpos[1]
            car_ex, car_ey = epos[0], epos[1]

            # ---------- controller / phase machine ----------
            h_des = g.hover_h
            meas_fresh = last_meas is not None and last_meas_sim is not None and (sim_now - last_meas_sim) <= 0.45
            meas_age = (sim_now - last_meas_sim) if last_meas_sim is not None else float("nan")
            cmd_clipped = 0
            mpc_solve_ms = float("nan")
            mpc_status = ""
            fine_n_est = fine_e_est = float("nan")
            fine_active = 0
            blind_active = 0

            if phase in ("search",):
                # fly east above the convoy until the red-H target shows up
                if sim_now - t_search_start > 25.0:
                    abort_reason = "search timeout: target not detected"
                    outcome = "failed_search"
                    break
                h_des = g.hover_h
                cmd_vn = 0.0
                cmd_ve = g.search_speed
                cmd_vd = max(-g.vz_limit, min(g.vz_limit, -g.kz * (h_des - h_true)))

                await f.send_velocity(cmd_vn, cmd_ve, cmd_vd, yaw_hold)

            elif phase in ("track", "descent"):
                # vertical profile
                if phase == "track":
                    h_des = g.hover_h
                else:
                    h_floor = g.drl_floor_h if g.controller in ("drl", "acmpc") else g.terminal_h
                    h_des = max(h_floor, g.hover_h - g.descend_rate * (sim_now - t_desc_start))
                cmd_vd = max(-g.vz_limit, min(g.vz_limit, -g.kz * (h_des - h_true)))

                # Terminal feed-forward identification for BOTH controllers: during the
                # stable upper-descent window the UAV is velocity-matched to the car, so
                # the mean PX4 NED ground velocity over h in [2.05, 3.45] m estimates the
                # target velocity.  Original uses it for terminal; MPCC uses its online
                # vision-regression estimate during tracking and this robust mean for the
                # blind terminal segment (frozen at h <= 2.0 m).
                if phase == "descent" and 2.05 <= h_true <= 3.45:
                    vff_sum_n += vna
                    vff_sum_e += vea
                    vff_count += 1
                    vff_n = vff_sum_n / vff_count
                    vff_e = vff_sum_e / vff_count

                if g.controller in ("drl", "acmpc") and drl_dp is not None:
                    # DRL visual-to-control policy: observation = latest visual geometry +
                    # visual velocity estimate + flight state; action = full 3-D velocity.
                    if drl_vis is None and last_meas is not None:
                        lm = last_meas
                        drl_vis = {
                            "du": (lm[2] - (IMG_W - 1) / 2.0) / (IMG_W / 2.0),
                            "dv": (lm[3] - (IMG_H - 1) / 2.0) / (IMG_H / 2.0),
                            "w_norm": float(lm[6]) / IMG_W, "h_norm": float(lm[7]) / IMG_H,
                            "e_n": float(lm[0]), "e_e": float(lm[1]),
                            "edot_n": 0.0, "edot_e": 0.0,
                            "vt_n_est": float(vna), "vt_e_est": float(vea),
                        }
                        drl_last_vis_t = last_meas_sim if last_meas_sim is not None else sim_now
                        drl_tracker.prev = (float(lm[0]), float(lm[1]), float(drl_last_vis_t))
                        drl_vt_filt = np.clip(np.array([vna, vea], dtype=np.float32), np.array([-0.25, 0.02], dtype=np.float32), np.array([0.30, 0.48], dtype=np.float32))
                        drl_vis["vt_n_est"] = float(drl_vt_filt[0]); drl_vis["vt_e_est"] = float(drl_vt_filt[1])
                        vt_n_est, vt_e_est = float(drl_vt_filt[0]), float(drl_vt_filt[1])
                    if drl_vis is not None:
                        age = max(0.0, sim_now - (drl_last_vis_t if drl_last_vis_t is not None else sim_now))
                        if g.controller == "drl" and drl_actor is not None:
                            obs = drl_dp.make_obs(drl_vis, h_true, h_des, vna, vea, vda, drl_prev_cmd, age)
                            t_inf0 = time.perf_counter()
                            if age > 0.80 and drl_last_cmd is not None:
                                # long visual dropout: hold the last safe velocity command
                                v_cmd = drl_last_cmd.copy()
                            else:
                                drl_action = drl_dp.act_deterministic_np(drl_actor, obs)
                                v_cmd = drl_dp.action_to_velocity(drl_action)
                                drl_prev_cmd = v_cmd.astype(np.float32)
                                drl_last_cmd = v_cmd.copy()
                            mpc_solve_ms = (time.perf_counter() - t_inf0) * 1000.0
                            mpc_status = "drl"
                        elif g.controller == "acmpc" and acmpc_pol is not None and acmpc_mod is not None:
                            # AC-MPC: 19-D base observation (prev_cmd zero as in training env)
                            # + [descending flag, h_des/4.5] -> neural cost map -> diffMPC -> u0
                            obs19 = drl_dp.make_obs(drl_vis, h_true, h_des, vna, vea, vda, np.zeros(3, dtype=np.float32), age)
                            o21 = acmpc_mod.build_actor_obs(obs19, h_des, 1.0 if phase == "descent" else 0.0)
                            t_inf0 = time.perf_counter()
                            if age > 0.80 and drl_last_cmd is not None:
                                v_cmd = drl_last_cmd.copy()
                            else:
                                _a, _mean, _sol = acmpc_mod.policy_action_np(acmpc_pol, o21, iters=g.acmpc_iters, deterministic=True)
                                v_cmd = drl_dp.action_to_velocity(_a)
                                drl_last_cmd = v_cmd.copy()
                            mpc_solve_ms = (time.perf_counter() - t_inf0) * 1000.0
                            mpc_status = "acmpc"
                        cmd_vn, cmd_ve, cmd_vd = float(v_cmd[0]), float(v_cmd[1]), float(v_cmd[2])
                    dt = 0.0 if last_ctrl_sim is None else max(0.0, min(0.5, sim_now - last_ctrl_sim))
                    last_ctrl_sim = sim_now
                    if meas_fresh:
                        settled_time += dt
                else:
                    if meas_fresh:
                        e_n, e_e = last_meas[0], last_meas[1]
                        dt = 0.0 if last_ctrl_sim is None else max(0.0, min(0.5, sim_now - last_ctrl_sim))
                        if mpc is not None:
                            u_n, u_e, sl_ms, st = mpc.solve(e_n, e_e, vna, vea, vt_n_est, vt_e_est, u_prev=last_mpc_u)
                            last_mpc_u = (u_n, u_e)
                            cmd_vn, cmd_ve = u_n, u_e
                            mpc_solve_ms, mpc_status = sl_ms, st
                        else:
                            if phase in ("track", "descent") and (sim_now - t_lock) > 2.5 and abs(e_n) < 0.75 and abs(e_e) < 0.75:
                                I_n += g.ki * e_n * dt
                                I_e += g.ki * e_e * dt
                                I_n = max(-g.i_limit, min(g.i_limit, I_n))
                                I_e = max(-g.i_limit, min(g.i_limit, I_e))
                            raw_vn = g.kp * e_n + I_n - g.kd * vna
                            raw_ve = g.kp * e_e + I_e - g.kd * vea
                            mag = math.hypot(raw_vn, raw_ve)
                            if mag > g.vmax_track:
                                raw_vn *= g.vmax_track / mag
                                raw_ve *= g.vmax_track / mag
                                cmd_clipped = 1
                            cmd_vn, cmd_ve = raw_vn, raw_ve
                        last_ctrl_sim = sim_now
                        settled_time += dt
                    else:
                        if mpc is not None:
                            # brief vision dropout: hold the last optimal velocity action
                            cmd_vn, cmd_ve = last_mpc_u
                        else:
                            # brief vision dropout: coast with currently learned feed-forward + damping
                            raw_vn = I_n - g.kd * vna
                            raw_ve = I_e - g.kd * vea
                            cmd_vn, cmd_ve = raw_vn, raw_ve
                await f.send_velocity(cmd_vn, cmd_ve, cmd_vd, yaw_hold)

                if phase == "track":
                    if t_lock is not None:
                        vis_ok = meas_fresh and math.hypot(last_meas[0], last_meas[1]) < 0.22
                        if g.controller in ("drl", "acmpc"):
                            # DRL descent schedule (matches pv/drl_env.py): enter once
                            # converged for >=2.8 s, or at the 4.5 s max-wait fallback.
                            if (sim_now - t_lock >= 2.8 and vis_ok) or (sim_now - t_lock >= 4.5):
                                phase = "descent"
                                t_desc_start = sim_now
                                print("%s LOCK STABLE -> DESCENT at sim t=%.2f err_vis=(%.3f,%.3f) gt_hdist=%.3f h=%.2f vff=(%.3f,%.3f)" % (
                                    g.controller.upper(),
                                    sim_now - t_start, last_meas[0], last_meas[1], gt_hdist, h_true, vff_n, vff_e), flush=True)
                            elif sim_now - t_lock > g.max_track_wait:
                                abort_reason = "track timeout: visual error did not converge"
                                outcome = "failed_track"
                                break
                        else:
                            if sim_now - t_lock >= 1.8 and vis_ok:
                                if settled_time >= g.settle_seconds + 1.8:
                                    phase = "descent"
                                    t_desc_start = sim_now
                                    print("LOCK STABLE -> DESCENT at sim t=%.2f err_vis=(%.3f,%.3f) gt_hdist=%.3f h=%.2f I=(%.3f,%.3f) vff=(%.3f,%.3f)" % (sim_now - t_start, last_meas[0], last_meas[1], gt_hdist, h_true, I_n, I_e, vff_n, vff_e), flush=True)
                            elif sim_now - t_lock > g.max_track_wait:
                                if meas_fresh and math.hypot(last_meas[0], last_meas[1]) < 0.45:
                                    phase = "descent"
                                    t_desc_start = sim_now
                                    print("DESCENT after max wait err_vis=%.3f gt=%.3f" % (math.hypot(last_meas[0], last_meas[1]), gt_hdist), flush=True)
                                else:
                                    abort_reason = "track timeout: visual error did not converge"
                                    outcome = "failed_track"
                                    break
                else:  # descent
                    if h_true <= g.terminal_h + 0.06:
                        phase = "terminal"
                        t_terminal = sim_now
                        # Robust terminal velocity feed-forward: linear regression of the
                        # visually estimated target position over the stable upper-descent
                        # window.  This avoids the PX4 velocity-loop bias of a raw mean.
                        vreg_ok = False
                        if len(vreg_t) >= 15:
                            ts = np.array(vreg_t, dtype=float)
                            span = float(ts[-1] - ts[0])
                            tc = ts - ts.mean(); var = float(tc @ tc)
                            if span >= 1.2 and var > 1e-9:
                                pn = np.array(vreg_n, dtype=float); pe = np.array(vreg_e, dtype=float)
                                reg_n = float((tc * (pn - pn.mean())).sum() / var)
                                reg_e = float((tc * (pe - pe.mean())).sum() / var)
                                if abs(reg_n) <= 1.0 and abs(reg_e) <= 1.0:
                                    vff_n, vff_e = reg_n, reg_e
                                    vreg_ok = True
                        if not vreg_ok:
                            if vff_count > 0:
                                pass  # keep mean PX4 measured velocity as fallback
                            elif g.controller == "mpcc" and vt_valid:
                                vff_n, vff_e = vt_n_est, vt_e_est
                            else:
                                vff_n, vff_e = 0.0, g.v_car
                        # Terminal descent: coarse-to-fine.  From h=2.0 m down to fine_min_h
                        # (0.8 m) use the red-pad colour blob centre as a close-range landmark
                        # in a proportional loop around the regression feed-forward; below
                        # fine_min_h freeze a constant command with a proportional hand-off
                        # correction of the last fine offset (kT≈1 cancels it over the blind gap).
                        last_fine = None
                        fine_e_last_n = fine_e_last_e = 0.0
                        fine_cmd_n = fine_cmd_e = None
                        blind_cmd_n = blind_cmd_e = None
                        vterm_n, vterm_e = vff_n, vff_e
                        print("TERMINAL descent at sim t=%.2f h=%.3f err_gt=%.3f vff=(%.3f,%.3f) reg=%s fine_min_h=%.2f" % (sim_now - t_start, h_true, gt_hdist, vff_n, vff_e, vreg_ok, g.fine_min_h), flush=True)

            elif phase == "terminal":
                cmd_vd = g.terminal_vd
                fine_active = 0
                blind_active = 0
                fine_fresh = (last_fine is not None) and ((sim_now - last_fine[2]) <= 0.40)
                if h_true > g.fine_min_h:
                    if fine_fresh:
                        efn, efe = float(last_fine[0]), float(last_fine[1])
                        fine_e_last_n, fine_e_last_e = efn, efe
                        cn = max(-g.fine_corr_limit, min(g.fine_corr_limit, g.fine_kp * efn))
                        ce = max(-g.fine_corr_limit, min(g.fine_corr_limit, g.fine_kp * efe))
                        fine_cmd_n, fine_cmd_e = vff_n + cn, vff_e + ce
                        fine_active = 1
                    if fine_cmd_n is not None:
                        cmd_vn, cmd_ve = fine_cmd_n, fine_cmd_e
                    else:
                        cmd_vn, cmd_ve = vff_n, vff_e
                else:
                    if blind_cmd_n is None:
                        cn = max(-g.terminal_corr_limit, min(g.terminal_corr_limit, g.terminal_k * fine_e_last_n))
                        ce = max(-g.terminal_corr_limit, min(g.terminal_corr_limit, g.terminal_k * fine_e_last_e))
                        blind_cmd_n, blind_cmd_e = vff_n + cn, vff_e + ce
                    cmd_vn, cmd_ve = blind_cmd_n, blind_cmd_e
                    blind_active = 1
                vterm_n, vterm_e = cmd_vn, cmd_ve
                fine_n_est = float(last_fine[0]) if fine_fresh else float("nan")
                fine_e_est = float(last_fine[1]) if fine_fresh else float("nan")
                if sim_now - t_terminal > 12.0:
                    abort_reason = "terminal descent timeout"
                    outcome = "failed_terminal"
                    break
                if h_true <= 0.035:
                    phase = "ride"
                    t_touchdown = sim_now
                    ride_start = sim_now
                    ride_good_time = 0.0
                    ride_errors = []
                    print("TOUCHDOWN detected at sim t=%.2f h=%.3f gt_hdist=%.3f vff=(%.3f,%.3f) target_x=%.3f" % (sim_now - t_start, h_true, gt_hdist, vff_n, vff_e, tx), flush=True)
                else:
                    await f.send_velocity(cmd_vn, cmd_ve, cmd_vd, yaw_hold)

            elif phase == "ride":
                # stay on moving roof: match B's velocity, small downward press
                cmd_vn, cmd_ve = vff_n, vff_e
                cmd_vd = g.ride_vd
                await f.send_velocity(cmd_vn, cmd_ve, cmd_vd, yaw_hold)
                dt = 0.02
                ride_errors.append((gt_hdist, h_true))
                max_h_error_during_ride = max(max_h_error_during_ride, gt_hdist)
                if gt_hdist < 0.55 and h_true < 0.10:
                    ride_good_time += 0.02
                if gt_hdist > 0.75 or h_true > 0.22:
                    abort_reason = f"lost target roof during moving ride: hdist={gt_hdist:.3f} h={h_true:.3f}"
                    outcome = "failed_ride"
                    break
                if sim_now - t_touchdown >= g.ride_seconds:
                    print("POWERED RIDE OK for %.2fs on moving target: mean_hdist=%.3f max_hdist=%.3f mean_h=%.3f target_x=%.3f" % (sim_now - t_touchdown, sum(e[0] for e in ride_errors) / len(ride_errors), max(e[0] for e in ride_errors), sum(e[1] for e in ride_errors) / len(ride_errors), tx), flush=True)
                    # cut motors; vehicle keeps driving with the drone resting on its roof
                    try:
                        await f.drone.action.kill()
                    except Exception as e:
                        print("kill warning:", e, flush=True)
                    t_kill = gz.now()
                    phase = "landed_ride"
                    print("MOTORS KILLED at sim t=%.2f; observing unpowered ride on moving target" % (t_kill - t_start), flush=True)

            elif phase == "landed_ride":
                dt = 0.02
                ride_errors.append((gt_hdist, h_true))
                max_h_error_during_ride = max(max_h_error_during_ride, gt_hdist)
                if sim_now - t_kill >= g.landed_ride_seconds:
                    final_ok = gt_hdist < 0.55 and h_true < 0.10
                    print("UNPOWERED RIDE END at sim t=%.2f hdist=%.3f h=%.3f -> SUCCESS=%s" % (sim_now - t_start, gt_hdist, h_true, final_ok), flush=True)
                    outcome = "success" if final_ok else "failed_final_ride"
                    break
                if gt_hdist > 0.75 or h_true > 0.22:
                    abort_reason = "fell/slid off during unpowered ride"
                    outcome = "failed_final_ride"
                    break

            elif phase in ("on_carrier", "takeoff"):
                cmd_vn = cmd_ve = cmd_vd = 0.0

            # ---------- logging ----------
            control_time = time.time()
            row = {k: "" for k in COLUMNS}
            row.update({
                "t": fnum(sim_now - t_start, 4), "phase": phase, "frame_id": fid, "new_frame": int(new_frame), "raw_idx": raw_idx,
                "cmd_vn": fnum(cmd_vn), "cmd_ve": fnum(cmd_ve), "cmd_vd": fnum(cmd_vd), "cmd_yaw": fnum(yaw_hold, 3), "cmd_clipped": cmd_clipped,
                "h_true": fnum(h_true), "h_des": fnum(h_des, 4), "alt_px4": fnum(alt_px4),
                "drone_n": fnum(dn), "drone_e": fnum(de), "drone_d": fnum(dd), "vn_actual": fnum(vna), "ve_actual": fnum(vea), "vd_actual": fnum(vda),
                "roll": fnum(roll, 3), "pitch": fnum(pitch, 3), "yaw": fnum(yaw, 3),
                "drone_gx": fnum(dgx), "drone_gy": fnum(dgy), "drone_gz": fnum(dgz), "drone_gyaw": fnum(math.degrees(dgyaw), 2),
                "carrier_x": fnum(ax), "carrier_y": fnum(ay), "target_x": fnum(tx), "target_y": fnum(ty), "target_z": fnum(tz),
                "car_c_x": fnum(car_cx), "car_c_y": fnum(car_cy), "car_d_x": fnum(car_dx), "car_d_y": fnum(car_dy),
                "car_e_x": fnum(car_ex), "car_e_y": fnum(car_ey),
                "gt_en": fnum(gt_en), "gt_ee": fnum(gt_ee), "gt_hdist": fnum(gt_hdist, 5), "gt_range": fnum(gt_range, 5),
                "i_n": fnum(I_n), "i_e": fnum(I_e), "vff_n": fnum(vff_n), "vff_e": fnum(vff_e),
                "vterm_n": fnum(vterm_n), "vterm_e": fnum(vterm_e),
                "fine_n_est": fnum(fine_n_est), "fine_e_est": fnum(fine_e_est),
                "fine_active": fine_active, "blind_active": blind_active,
                "controller": g.controller,
                "vt_n_est": fnum(vt_n_est) if (mpc is not None or g.controller in ("drl", "acmpc")) else "",
                "vt_e_est": fnum(vt_e_est) if (mpc is not None or g.controller in ("drl", "acmpc")) else "",
                "mpc_solve_ms": fnum(mpc_solve_ms, 3) if (mpc is not None or g.controller in ("drl", "acmpc")) else "",
                "mpc_status": mpc_status if (mpc is not None or g.controller in ("drl", "acmpc")) else "",
                "measurement_age": fnum(meas_age, 4), "control_time": fnum(control_time, 5), "wall_time": fnum(control_time - t_start, 3),
            })
            if new_frame and out is not None:
                row.update({"src": out.source, "ok": int(bool(out.ok)), "conf": fnum(out.conf, 4), "yolo_ran": int(out.yolo_ran),
                            "t_yolo_ms": fnum(out.t_yolo_ms, 2), "t_kcf_ms": fnum(out.t_kcf_ms, 2), "perc_ms": fnum(out.total_ms, 2)})
                if out.bbox is not None:
                    row.update({"bbox_x": fnum(out.bbox[0], 2), "bbox_y": fnum(out.bbox[1], 2), "bbox_w": fnum(out.bbox[2], 2), "bbox_h": fnum(out.bbox[3], 2)})
                if out.yolo_bbox is not None:
                    row.update({"yolo_x": fnum(out.yolo_bbox[0], 2), "yolo_y": fnum(out.yolo_bbox[1], 2), "yolo_w": fnum(out.yolo_bbox[2], 2), "yolo_h": fnum(out.yolo_bbox[3], 2)})
            if new_frame:
                row["frame_age_ms"] = fnum((control_time - frame_time) * 1000.0, 2) if frame_time else ""
                row["cap_latency_ms"] = fnum(cap_lat * 1000.0, 2) if cap_pose is not None else ""
                if cap_pose is not None:
                    row.update({"cap_qw": fnum(cap_pose[3], 6), "cap_qx": fnum(cap_pose[4], 6), "cap_qy": fnum(cap_pose[5], 6), "cap_qz": fnum(cap_pose[6], 6)})
                if last_meas is not None and phase in ("track", "descent"):
                    row.update({"u_px": fnum(last_meas[2], 2), "v_px": fnum(last_meas[3], 2),
                                "dist_est": fnum(last_meas[4], 4), "w_px": fnum(last_meas[6], 2),
                                "e_n_est": fnum(last_meas[0], 5), "e_e_est": fnum(last_meas[1], 5)})
                if gt_bbox is not None:
                    row.update({"gt_u": fnum((gt_bbox[0] + gt_bbox[2]) / 2.0, 2), "gt_v": fnum((gt_bbox[1] + gt_bbox[3]) / 2.0, 2),
                                "gt_bw": gt_bbox[2] - gt_bbox[0], "gt_bh": gt_bbox[3] - gt_bbox[1]})
            writer.writerow(row)
            csv_f.flush()

            # pace loop at ~40 Hz wall when telemetry cached
            dt_loop = time.time() - loop_t
            if out is None and dt_loop < 1.0 / 40.0:
                await asyncio.sleep(1.0 / 40.0 - dt_loop)

        # -------- end of mission --------
        print("MISSION_END outcome=%s abort=%s sim_t=%.2f" % (outcome, abort_reason, gz.now() - t_start), flush=True)
        # summary from final state
        gpose = gz.pose(DRONE); tpose = gz.pose(TARGET); apos = gz.pose(CARRIER)
        final_gt_hdist = math.hypot(tpose[1] - gpose[1], tpose[0] - gpose[0])
        final_h_true = gpose[2] - touch_z
        summary = {
            "run_name": run_name, "config": asdict(g), "outcome": outcome, "abort_reason": abort_reason,
            "success": outcome == "success", "offboard_started": offboard_ok,
            "t_total_sim_s": gz.now() - t_start,
            "t_lock_sim_s": None if t_lock is None else t_lock - t_start,
            "t_touchdown_sim_s": None if t_touchdown is None else t_touchdown - t_start,
            "t_kill_sim_s": None if t_kill is None else t_kill - t_start,
            "final_gt_hdist_m": final_gt_hdist, "final_h_true_m": final_h_true,
            "final_target_x_m": tpose[0], "final_drone_x_m": gpose[0], "final_carrier_x_m": apos[0],
            "final_yaw_deg": (await f.attitude())[2], "touch_z": touch_z,
            "ride_good_time": ride_good_time, "ride_max_hdist": max([e[0] for e in ride_errors], default=None),
            "ride_mean_hdist": (sum(e[0] for e in ride_errors) / len(ride_errors)) if ride_errors else None,
            "raw_frames_saved": raw_saved,
        }
        (run_dir / "summary_raw.json").write_text(json.dumps(summary, indent=2))
        print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    finally:
        csv_f.close()
        stop_drive.set()
        try:
            for _ in range(15):
                gz.command_all(0.0, 0.0)
                await asyncio.sleep(0.01)
        except Exception:
            pass
        drive_task.cancel()
        if args.save_raw and tmp_raw.exists():
            dest = run_dir / "rawframes"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(tmp_raw, dest)
            shutil.rmtree(tmp_raw, ignore_errors=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
