"""Probe moving-carrier takeoff: arm while parked, start all cars east, take off from moving carrier."""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pv.gz_io import GzIO, VEHICLES, DRONE
from pv.flight import Flight

SPEED = 0.25
ALT = 4.5


async def main():
    gz = GzIO(); assert gz.wait_ready(10)
    f = Flight(); await f.connect()
    print("connected", flush=True)
    armable = await f.wait_armable(45.0)
    pv0 = await f.pv(); att0 = await f.attitude()
    print("armable", armable, "pv0", [round(v, 3) for v in pv0], "att0", [round(v, 2) for v in att0], flush=True)
    for n in [DRONE] + VEHICLES:
        p = gz.pose(n); print("pose", n, tuple(round(v, 3) for v in p[:3]), flush=True)
    await f.drone.action.set_takeoff_altitude(ALT)
    await f.drone.action.arm()
    print("armed", flush=True)

    async def drive():
        while True:
            for n in VEHICLES:
                gz.command_vehicle(n, SPEED, 0.0)
            await asyncio.sleep(0.02)
    dtask = asyncio.create_task(drive())
    t0 = gz.now()
    while gz.now() - t0 < 1.2:
        await asyncio.sleep(0.03)
    d = gz.pose(DRONE); a = gz.pose("carrier_a")
    print(f"before takeoff sim_t={gz.now()-t0:.2f} drone=({d[0]:.3f},{d[1]:.3f},{d[2]:.3f}) carrier=({a[0]:.3f},{a[1]:.3f},{a[2]:.3f}) rel_x={d[0]-a[0]:+.3f}", flush=True)
    await f.drone.action.takeoff()
    print("takeoff commanded at sim", round(gz.now() - t0, 2), flush=True)
    last = -999
    wall0 = time.time()
    while gz.now() - t0 < 24 and time.time() - wall0 < 60:
        pv = await f.pv(); d = gz.pose(DRONE); a = gz.pose("carrier_a"); b = gz.pose("target_b")
        t = gz.now() - t0
        if t - last >= 1.0:
            last = t
            print(f"t={t:.2f} pv_alt={-pv[2]:.2f} pv_vel=({pv[3]:+.2f},{pv[5]:+.2f}) gz_drone=({d[0]:.2f},{d[1]:.2f},{d[2]:.2f}) carrier=({a[0]:.2f},{a[2]:.2f}) target=({b[0]:.2f},{b[1]:.2f})", flush=True)
        if -pv[2] >= ALT - 0.25:
            break
        await asyncio.sleep(0.02)
    print("reached alt", -pv[2], "sim", gz.now() - t0, flush=True)
    # Stop driving and land for probe cleanup (if still in air, let PX4 take over)
    dtask.cancel()
    for _ in range(5):
        gz.command_all(0, 0); await asyncio.sleep(0.02)
    await f.land()
    await asyncio.sleep(8.0)
    print("probe done", flush=True)
    import os; os._exit(0)


asyncio.run(main())
