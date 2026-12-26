"""Async MAVSDK wrapper for PX4 SITL: cached telemetry streams, takeoff, offboard velocity, landing.

Telemetry is consumed by two long-lived background tasks with explicit rates instead of
creating a new gRPC stream on every poll (repeated stream creation leaked server resources
and once crashed mavsdk_server mid-flight during development).
"""
from __future__ import annotations

import asyncio
import time

import mavsdk
from mavsdk.offboard import VelocityNedYaw


class Flight:
    def __init__(self, address="udp://:14540"):
        self.address = address
        self.drone = mavsdk.System()
        self._pv = None
        self._att = None
        self._tasks = []
        self._stream_started = False

    async def connect(self, timeout=20.0):
        await self.drone.connect(system_address=self.address)
        t0 = time.time()
        while time.time() - t0 < timeout:
            async for state in self.drone.core.connection_state():
                if state.is_connected:
                    await self._start_streams()
                    return True
                break
            await asyncio.sleep(0.2)
        raise TimeoutError("MAVSDK did not connect to PX4")

    async def _start_streams(self, hz_pv=20.0, hz_att=20.0):
        if self._stream_started:
            return
        self._stream_started = True
        try:
            await self.drone.telemetry.set_rate_position_velocity_ned(hz_pv)
        except Exception as e:
            print("set_rate_position_velocity_ned warning:", e, flush=True)
        try:
            await self.drone.telemetry.set_rate_attitude_euler(hz_att)
        except Exception as e:
            print("set_rate_attitude_euler warning:", e, flush=True)

        async def pv_loop():
            async for p in self.drone.telemetry.position_velocity_ned():
                self._pv = (p.position.north_m, p.position.east_m, p.position.down_m,
                            p.velocity.north_m_s, p.velocity.east_m_s, p.velocity.down_m_s)

        async def att_loop():
            async for a in self.drone.telemetry.attitude_euler():
                self._att = (a.roll_deg, a.pitch_deg, a.yaw_deg)

        self._tasks = [asyncio.create_task(pv_loop()), asyncio.create_task(att_loop())]
        t0 = time.time()
        while time.time() - t0 < 8.0 and (self._pv is None or self._att is None):
            await asyncio.sleep(0.02)

    async def close(self):
        for t in self._tasks:
            t.cancel()
        self._tasks = []

    async def pv(self):
        """Latest cached position_velocity_ned -> (n,e,d,vn,ve,vd)."""
        t0 = time.time()
        while self._pv is None and time.time() - t0 < 5.0:
            await asyncio.sleep(0.01)
        return self._pv

    async def attitude(self):
        """Latest cached attitude_euler -> (roll_deg, pitch_deg, yaw_deg)."""
        t0 = time.time()
        while self._att is None and time.time() - t0 < 5.0:
            await asyncio.sleep(0.01)
        return self._att

    async def wait_armable(self, timeout=40.0):
        """Consume the health stream in one task until PX4 reports is_armable."""
        async def _wait():
            async for h in self.drone.telemetry.health():
                if h.is_armable:
                    return True
            return False

        try:
            return await asyncio.wait_for(_wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return False

    async def is_landed(self):
        async for s in self.drone.telemetry.landed_state():
            return "ON_GROUND" in str(s).upper()
        return False

    async def altitude(self):
        async for p in self.drone.telemetry.position():
            return p.relative_altitude_m
        return None

    async def arm_takeoff(self, alt_m: float, retries: int = 4):
        await self.drone.action.set_takeoff_altitude(float(alt_m))
        last_err = None
        for attempt in range(retries):
            try:
                armable = await self.wait_armable(timeout=30.0)
                await self.drone.action.arm()
                await self.drone.action.takeoff()
                return
            except Exception as e:  # ActionError
                last_err = e
                print(f"arm/takeoff attempt {attempt+1} failed: {e}", flush=True)
                await asyncio.sleep(2.0)
        raise RuntimeError(f"arm/takeoff failed: {last_err}")

    async def start_offboard_velocity(self, yaw_deg: float, prestream_cycles: int = 25, hz: float = 20.0):
        """Pre-stream zero velocity setpoints then start Offboard in velocity+NED mode."""
        cmd = VelocityNedYaw(0.0, 0.0, 0.0, float(yaw_deg))
        for _ in range(prestream_cycles):
            await self.drone.offboard.set_velocity_ned(cmd)
            await asyncio.sleep(1.0 / hz)
        last = None
        for _ in range(5):
            try:
                await self.drone.offboard.start()
                return True
            except Exception as e:
                last = e
                await self.drone.offboard.set_velocity_ned(cmd)
                await asyncio.sleep(0.25)
        print("offboard start failed:", last, flush=True)
        return False

    async def send_velocity(self, vn, ve, vd, yaw_deg):
        await self.drone.offboard.set_velocity_ned(VelocityNedYaw(float(vn), float(ve), float(vd), float(yaw_deg)))

    async def stop_offboard(self):
        try:
            await self.drone.offboard.stop()
        except Exception as e:
            print("offboard stop warning:", e, flush=True)

    async def land(self):
        try:
            await self.drone.action.land()
            return True
        except Exception as e:
            print("land command warning:", e, flush=True)
            return False
