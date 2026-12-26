"""Calibration flight: tilt the UAV over a stationary red-H target and log full
Gazebo attitude quaternion + raw red-pad pixel bbox + ground truth offset.
Used to verify the camera ray / attitude-compensation geometry offline.
"""
import asyncio, csv, json, math, os, sys, time
from pathlib import Path
_PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ))
import cv2, numpy as np
from pv.gz_io import GzIO, DRONE, TARGET, ROOF_TOP
from pv.flight import Flight

PROJ = _PROJ
OUT = PROJ / "results" / "tilt_probe"
OUT.mkdir(parents=True, exist_ok=True)
F = 135.0


def quat_to_rot(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pixel_to_world_offset(u, v, height_m, quat_wxyz):
    R = quat_to_rot(*quat_wxyz)
    du = (u - 159.5) / F; dv = (v - 119.5) / F
    rw = R @ np.array([-dv, -du, -1.0])
    s = height_m / (-rw[2])
    return float(s * rw[1]), float(s * rw[0])


def red_bbox_rgb(rgb):
    r = rgb[:, :, 0].astype(np.int16); g = rgb[:, :, 1].astype(np.int16); b = rgb[:, :, 2].astype(np.int16)
    m = (r > 150) & (r > g * 2.2) & (r > b * 2.0)
    ys, xs = np.where(m)
    if len(xs) < 20:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


async def main():
    gz = GzIO(); assert gz.wait_ready(10)
    f = Flight(); await f.connect(); assert await f.wait_armable(45)
    att = await f.attitude(); yaw_hold = float(att[2])
    touch_z = gz.pose(DRONE)[2]
    gz.set_pose(TARGET, 2.0, 1.2, 0.0, 0.0)
    await asyncio.sleep(0.5)
    await f.drone.action.set_takeoff_altitude(4.95)
    await f.drone.action.arm()
    await asyncio.sleep(0.3)
    await f.drone.action.takeoff()
    t0 = gz.now(); wt0 = time.time()
    while gz.now() - t0 < 25 and time.time() - wt0 < 70:
        p = gz.pose(DRONE)
        if p and p[2] - touch_z >= 4.0:
            break
        await asyncio.sleep(0.03)
    await asyncio.sleep(0.8)
    ok = await f.start_offboard_velocity(yaw_hold)
    print("airborne h=%.2f offboard=%s" % (gz.pose(DRONE)[2] - touch_z, ok), flush=True)
    cols = ["t", "cap_t", "cap_lat", "qw", "qx", "qy", "qz", "gz_roll", "gz_pitch", "gz_yaw", "px_roll", "px_pitch", "px_yaw",
            "dgx", "dgy", "dgz", "tx", "ty", "gt_en", "gt_ee", "h_geom", "u", "v", "w", "h", "bbox_x", "bbox_y",
            "gt_cap_en", "gt_cap_ee", "e_n_cap", "e_e_cap", "e_n_comp", "e_e_comp", "cur_n", "cur_e"]
    csv_f = open(OUT / "tilt_probe.csv", "w", newline=""); w = csv.DictWriter(csv_f, fieldnames=cols); w.writeheader()
    last_fid = -1
    sim_start = gz.now()
    try:
        while True:
            loop_t = time.time()
            sim_now = gz.now()
            ts = sim_now - sim_start
            if ts > 17.0:
                break
            # maneuver: smooth lateral/longitudinal velocity excitation (m/s NED)
            if ts < 1.0:
                vn, ve = 0.0, 0.0
            elif ts < 2.8:
                vn, ve = 0.75, 0.0
            elif ts < 4.3:
                vn, ve = -0.75, 0.0
            elif ts < 5.3:
                vn, ve = 0.0, 0.65
            elif ts < 6.8:
                vn, ve = 0.0, -0.65
            elif ts < 8.3:
                vn, ve = 0.65, 0.55
            elif ts < 9.8:
                vn, ve = -0.65, -0.55
            elif ts < 11.3:
                vn, ve = 0.55, -0.65
            elif ts < 12.8:
                vn, ve = -0.55, 0.65
            else:
                vn, ve = 0.0, 0.0
            p = gz.pose(DRONE)
            h = p[2] - touch_z
            vd = max(-0.6, min(0.6, -1.4 * (4.15 - h)))
            await f.send_velocity(vn, ve, vd, yaw_hold)
            fid = gz.frame_id
            if fid != last_fid:
                snap = gz.snapshot_with_time()
                if snap is not None:
                    last_fid = fid
                    _, _, cap_t, rgb = snap
                    bb = red_bbox_rgb(rgb)
                    p = gz.pose(DRONE); tp = gz.pose(TARGET); att = await f.attitude()
                    cap_pose = gz.pose_at(cap_t)
                    p_now = gz.pose_at(sim_now)
                    qw, qx, qy, qz = cap_pose[3:7]
                    # gz euler roll/pitch from quaternion (FLU)
                    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
                    pitch = math.asin(max(-1, min(1, 2 * (qw * qy - qz * qx))))
                    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                    row = {"t": round(sim_now - sim_start, 5), "cap_t": round(cap_t - sim_start, 5), "cap_lat": round(sim_now - cap_t, 5), "qw": qw, "qx": qx, "qy": qy, "qz": qz,
                           "gz_roll": round(math.degrees(roll), 4), "gz_pitch": round(math.degrees(pitch), 4), "gz_yaw": round(math.degrees(yaw), 4),
                           "px_roll": round(att[0], 4), "px_pitch": round(att[1], 4), "px_yaw": round(att[2], 4),
                           "dgx": round(p_now[0], 5), "dgy": round(p_now[1], 5), "dgz": round(p_now[2], 5), "tx": round(tp[0], 5), "ty": round(tp[1], 5),
                           "gt_en": round(tp[1] - p_now[1], 5), "gt_ee": round(tp[0] - p_now[0], 5), "h_geom": round(max(cap_pose[2] - 0.449, 0.05), 5),
                           "gt_cap_en": round(tp[1] - cap_pose[1], 5), "gt_cap_ee": round(tp[0] - cap_pose[0], 5)}
                    if bb is not None:
                        x0, y0, x1, y1 = bb
                        row.update({"bbox_x": x0, "bbox_y": y0, "u": round((x0 + x1 - 1) / 2.0, 3), "v": round((y0 + y1 - 1) / 2.0, 3), "w": x1 - x0, "h": y1 - y0})
                        ec_n, ec_e = pixel_to_world_offset((x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0, row["h_geom"], (qw, qx, qy, qz))
                        row.update({"e_n_cap": round(ec_n, 5), "e_e_cap": round(ec_e, 5),
                                    "e_n_comp": round(ec_n - (p_now[1] - cap_pose[1]), 5), "e_e_comp": round(ec_e - (p_now[0] - cap_pose[0]), 5)})
                        try:
                            cr, ce = pixel_to_world_offset(row["u"], row["v"], max(p[2] - 0.449, 0.05), p[3:7])
                            row.update({"cur_n": round(cr, 5), "cur_e": round(ce, 5)})
                        except Exception:
                            pass
                    w.writerow(row); csv_f.flush()
            dt = time.time() - loop_t
            if dt < 1 / 40:
                await asyncio.sleep(1 / 40 - dt)
    finally:
        csv_f.close()
        print("TILT_PROBE_DONE", flush=True)
        sys.stdout.flush(); os._exit(0)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception:
        import traceback; traceback.print_exc(); sys.stdout.flush(); os._exit(1)
