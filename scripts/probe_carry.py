"""Probe: stationary on carrier_a roof -> drive all cars east -> is the disarmed drone carried along?"""
import asyncio
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
from pv.gz_io import GzIO, VEHICLES, DRONE
import cv2

SPEED = 0.25


async def main():
    gz = GzIO()
    print("ready", gz.wait_ready(10), flush=True)
    for n in [DRONE] + VEHICLES:
        p = gz.pose(n)
        print("initial", n, None if p is None else tuple(round(v, 3) for v in p[:3]), flush=True)
    # initial camera frame
    snap = gz.snapshot()
    if snap:
        rgb = snap[2]
        (PROJ / "results").mkdir(exist_ok=True)
        cv2.imwrite(str(PROJ / "results" / "probe_initial.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    t0 = gz.now(); wall0 = time.time()
    last_print = 0
    while gz.now() - t0 < 5.0 and time.time() - wall0 < 20:
        for n in VEHICLES:
            gz.command_vehicle(n, SPEED, 0.0)
        await asyncio.sleep(0.01)
        if gz.now() - t0 - last_print >= 0.8:
            last_print = gz.now() - t0
            p = gz.pose(DRONE); a = gz.pose("carrier_a"); b = gz.pose("target_b")
            print(f"tsim={gz.now()-t0:.2f} drone=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) carrier=({a[0]:.3f},{a[1]:.3f},{a[2]:.3f}) target=({b[0]:.3f},{b[1]:.3f},{b[2]:.3f}) rel_x={p[0]-a[0]:+.3f}", flush=True)
    # stop vehicles
    for _ in range(5):
        for n in VEHICLES:
            gz.command_vehicle(n, 0.0, 0.0)
        await asyncio.sleep(0.02)
    print("done", flush=True)


asyncio.run(main())
