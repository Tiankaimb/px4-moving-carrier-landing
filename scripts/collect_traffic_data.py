"""Collect domain-adaptation images in the multi-vehicle world.

A hover flight above the stationary convoy.  Target_b (red-H pad) is teleported to
random positions in the downward camera FOV for positives; distractors (colored
AGVs incl. the carrier's flat deck) are placed in FOV for hard negatives.
Auto-labelling: red-pad colour mask -> bbox, same geometric label as before.
"""
import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
import cv2
import numpy as np

from pv.gz_io import GzIO, VEHICLES, DRONE, TARGET, ROOF_TOP
from pv.flight import Flight

OUT = PROJ / "data" / "traffic_yolo"
W, H = 320, 240
VEH_Z = 0.0


def red_bbox(rgb):
    r = rgb[:, :, 0].astype(np.int16); g = rgb[:, :, 1].astype(np.int16); b = rgb[:, :, 2].astype(np.int16)
    mask = (r > 150) & (r > g * 2.2) & (r > b * 2.0)
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", type=int, default=120)
    ap.add_argument("--neg", type=int, default=100)
    args = ap.parse_args()
    random.seed(20261225)
    img_dir = OUT / "raw" / "images"; lbl_dir = OUT / "raw" / "labels"
    for d in (img_dir, lbl_dir):
        if d.exists():
            import shutil; shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    meta = []

    gz = GzIO(); assert gz.wait_ready(10)
    f = Flight(); await f.connect(); armable = await f.wait_armable(45.0)
    print("armable", armable, flush=True)
    pv0 = await f.pv(); att0 = await f.attitude(); yaw_hold = float(att0[2])
    touch_z = gz.pose(DRONE)[2]
    await f.drone.action.set_takeoff_altitude(4.95)
    await f.drone.action.arm()
    await asyncio.sleep(0.3)
    await f.drone.action.takeoff()
    t0 = gz.now()
    wall_t0 = time.time()
    while gz.now() - t0 < 25 and time.time() - wall_t0 < 70:
        p = gz.pose(DRONE)
        if p and p[2] - touch_z >= 4.05:
            break
        await asyncio.sleep(0.03)
    await asyncio.sleep(1.0)
    ok = await f.start_offboard_velocity(yaw_hold)
    print("airborne h=%.2f offboard=%s" % (gz.pose(DRONE)[2] - touch_z, ok), flush=True)

    stop = False

    async def keep_hover():
        while not stop:
            p = gz.pose(DRONE)
            h = p[2] - touch_z if p else 0
            vd = max(-0.4, min(0.4, -1.2 * (4.15 - h)))
            try:
                await f.send_velocity(0.0, 0.0, vd, yaw_hold)
            except Exception:
                pass
            await asyncio.sleep(0.04)

    hover_task = asyncio.create_task(keep_hover())
    await asyncio.sleep(0.5)

    async def wait_new_frames(n=3):
        fid0 = gz.frame_id
        t = time.time()
        while gz.frame_id < fid0 + n and time.time() - t < 2.5:
            await asyncio.sleep(0.01)

    async def grab(name, positive):
        await wait_new_frames(3)
        snap = gz.snapshot()
        if snap is None:
            return False
        _, _, rgb = snap
        p = gz.pose(DRONE)
        dx, dy = p[0], p[1]
        h = p[2] - touch_z
        if positive:
            bb = red_bbox(rgb)
            if bb is None:
                return False
            x0, y0, x1, y1 = bb
            w, hh = x1 - x0, y1 - y0
            if x0 < 2 or y0 < 2 or x1 > W - 2 or y1 > H - 2 or w < 18 or hh < 18:
                return False
            if not (0.70 < w / hh < 1.43):
                return False
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            (lbl_dir / f"{name}.txt").write_text(f"0 {cx/W:.6f} {cy/H:.6f} {w/W:.6f} {hh/H:.6f}\n")
            meta.append({"name": name, "positive": True, "bbox": bb, "h": h, "drone_xy": [dx, dy]})
        else:
            if red_bbox(rgb) is not None:
                return False
            (lbl_dir / f"{name}.txt").write_text("")
            meta.append({"name": name, "positive": False, "bbox": None, "h": h, "drone_xy": [dx, dy]})
        cv2.imwrite(str(img_dir / f"{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return True

    # -------- hard negatives first: distractors placed in view, target far away --------
    gz.set_pose(TARGET, 80.0, 20.0, VEH_Z)
    neg_done = 0
    attempts = 0
    distractors = ["carrier_a", "car_c", "car_d", "car_e"]
    while neg_done < args.neg and attempts < args.neg * 4:
        attempts += 1
        p = gz.pose(DRONE); dx, dy = p[0], p[1]
        # move all distractors to random positions in the camera FOV (some may overlap slightly)
        for name in distractors:
            r = 2.3 * math.sqrt(random.random()); a = random.uniform(0, 2 * math.pi)
            ox, oy = r * math.cos(a), r * math.sin(a)
            gz.set_pose(name, dx + ox, dy + oy, VEH_Z, random.choice([0.0, 0.0, 180.0]))
        # sometimes leave only one car under the camera (focus hard negative)
        if random.random() < 0.45:
            keep = random.choice(distractors)
            for name in distractors:
                if name != keep:
                    gz.set_pose(name, dx + 25.0 + random.random() * 5, dy + 12.0, VEH_Z)
        name = f"neg_{neg_done+1:04d}"
        if await grab(name, False):
            neg_done += 1
            if neg_done % 20 == 0:
                print("neg", neg_done, flush=True)
    print("negatives collected", neg_done, "attempts", attempts, flush=True)

    # -------- positives: target_b with red H pad at varied positions in view --------
    pos_done = 0; attempts = 0
    while pos_done < args.pos and attempts < args.pos * 4:
        attempts += 1
        p = gz.pose(DRONE); dx, dy = p[0], p[1]
        r = 2.35 * math.sqrt(random.random()); a = random.uniform(0, 2 * math.pi)
        ox, oy = r * math.cos(a), r * math.sin(a)
        # put some distractors around as clutter (but not covering the target pad)
        for name in distractors:
            rr = random.uniform(2.0, 3.0); aa = random.uniform(0, 2 * math.pi)
            gz.set_pose(name, dx + rr * math.cos(aa), dy + rr * math.sin(aa), VEH_Z, 0.0)
        gz.set_pose(TARGET, dx + ox, dy + oy, VEH_Z, 0.0)
        name = f"pad_{pos_done+1:04d}"
        if await grab(name, True):
            pos_done += 1
            if pos_done % 20 == 0:
                print("pos", pos_done, flush=True)
    print("positives collected", pos_done, "attempts", attempts, flush=True)
    (OUT / "raw" / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    stop = True
    hover_task.cancel()
    print("COLLECTION_DONE", {"pos": pos_done, "neg": neg_done}, flush=True)
    # no need to land carefully for a dataset-collection flight; restart sim before next experiment
    sys.stdout.flush(); os._exit(0)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception:
        import traceback; traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
