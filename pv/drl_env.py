"""Lightweight visual-servoing simulator for training the DRL landing policy.

It models the track+descent phase (from target lock at ~4.1 m down to 2.0 m, where the
shared coarse-to-fine terminal guidance takes over in PX4 SITL):
  * relative horizontal error e = target - drone, target constant velocity (randomised),
  * height h above the roof, first-order PX4 velocity loop with delay + disturbance,
  * downward-camera projection to 320x240 pixels with capture latency, pixel/scale noise,
  * visual-offset / image-difference target-velocity estimate (same code as deployment),
  * same 19-D observation and 3-D velocity action contract as pv/drl_policy.py.

Domain randomisation: initial offsets/velocities, target speed, velocity-loop time constant,
actuation delay, image latency, pixel/scale noise, constant world-frame velocity disturbance.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from pv.drl_policy import (
    ACT_DIM, ACTION_SCALE, DESCENT_RATE, FOCAL_PX, H_HOVER, H_TERMINAL, IMG_H, IMG_W,
    OBS_DIM, PAD_SIZE_M, V_CAR, VisualVelocityTracker, action_to_velocity, make_obs, velocity_to_action,
)

CX = (IMG_W - 1) / 2.0
CY = (IMG_H - 1) / 2.0
H_DESCENT_FLOOR = 1.80  # DRL aims through the 2.06 m terminal hand-off trigger


class VisualServoEnv:
    def __init__(self, seed=None, randomize=True, dt=0.04, visual_dt=0.10):
        self.dt = float(dt)
        self.visual_dt = float(visual_dt)
        self.randomize = randomize
        self.rng = np.random.default_rng(seed)
        self.tracker = VisualVelocityTracker()
        self.reset()

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r = self.rng
        # target velocity: mostly east at the convoy speed, small variation
        if self.randomize:
            self.vt = np.array([r.uniform(-0.035, 0.035), r.uniform(0.20, 0.31)], dtype=np.float64)
        else:
            self.vt = np.array([0.0, V_CAR], dtype=np.float64)
        # initial relative position at target lock (target ahead + lane offset); v actual from search
        if self.randomize:
            # Wide target-lock distribution: covers nominal lock (~2.2,1.8) plus late/edge
            # acquisitions where the target is nearly alongside or slightly behind the UAV
            # (observed in DRL pilot: e_n~2.87, e_e~0.06 with actual east speed ~1.14 m/s).
            self.e = np.array([r.uniform(1.55, 3.05), r.uniform(-0.20, 2.45)], dtype=np.float64)
            self.h = H_HOVER + r.uniform(-0.06, 0.06)
            self.v = np.array([r.uniform(-0.12, 0.12), r.uniform(0.50, 1.25), r.uniform(-0.05, 0.05)], dtype=np.float64)
            self.tau = r.uniform(0.13, 0.28)
            self.act_delay_steps = int(r.integers(1, 4))       # 0.04–0.12 s
            self.vis_delay_steps = int(r.integers(2, 4))       # 0.08–0.12 s
            self.pixel_noise = r.uniform(0.35, 1.1)
            self.scale_noise = r.uniform(0.015, 0.055)
            self.h_noise = r.uniform(0.006, 0.025)
            self.disturbance = np.array([r.uniform(-0.022, 0.022), r.uniform(-0.022, 0.022), r.uniform(-0.015, 0.015)])
            self.dropout_p = r.uniform(0.0, 0.06)
        else:
            self.e = np.array([2.10, 1.70], dtype=np.float64)
            self.h = H_HOVER
            self.v = np.array([0.0, 0.85, 0.0], dtype=np.float64)
            self.tau = 0.20
            self.act_delay_steps = 2
            self.vis_delay_steps = 3
            self.pixel_noise = 0.7
            self.scale_noise = 0.035
            self.h_noise = 0.015
            self.disturbance = np.zeros(3)
            self.dropout_p = 0.0
        self.t = 0.0
        self.steps = 0
        self.cmd_queue = deque([np.zeros(3) for _ in range(8)], maxlen=8)
        self.hist = deque(maxlen=32)  # (t, e_n, e_e, h, vn, ve, vd)
        self.done = False
        self.outcome = "running"
        self.descending = False
        self.t_desc = None
        self.h_des = H_HOVER
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_cmd = np.zeros(ACT_DIM, dtype=np.float32)
        self.vis = None
        self.last_vis_t = 0.0
        self.vis_countdown = 0.0
        self.valid_vis = True
        self.tracker.reset()
        self._init_visual()
        return self._obs()

    # ----------------------------------------------------------- visual update
    def _measure_visual(self, t, e_n, e_e, h, vn, ve, t_arrival):
        r = self.rng
        h_meas = max(0.3, h + r.normal(0.0, self.h_noise))
        u_true = CX - e_n * FOCAL_PX / max(h, 0.2)
        v_true = CY - e_e * FOCAL_PX / max(h, 0.2)
        w_true = FOCAL_PX * PAD_SIZE_M / max(h, 0.2)
        # full pad visible only when centre is inside the image with margin
        if not (4.0 <= u_true <= IMG_W - 5.0 and 4.0 <= v_true <= IMG_H - 5.0):
            return False
        u = float(np.clip(u_true + r.normal(0.0, self.pixel_noise), 0.0, IMG_W - 1.0))
        v = float(np.clip(v_true + r.normal(0.0, self.pixel_noise), 0.0, IMG_H - 1.0))
        w = float(max(8.0, w_true * (1.0 + r.normal(0.0, self.scale_noise))))
        w_n = min(w, IMG_W * 1.05)
        e_n_meas = -(u - CX) * h_meas / FOCAL_PX
        e_e_meas = -(v - CY) * h_meas / FOCAL_PX
        edot = self.tracker.update(t_arrival, e_n_meas, e_e_meas)
        vt_est = np.clip(np.array([vn, ve]) + edot, -1.2, 1.2)
        self.vis = {
            "du": (u - CX) / (IMG_W / 2.0), "dv": (v - CY) / (IMG_H / 2.0),
            "w_norm": w_n / IMG_W, "h_norm": w_n / IMG_H,
            "e_n": float(e_n_meas), "e_e": float(e_e_meas),
            "edot_n": float(edot[0]), "edot_e": float(edot[1]),
            "vt_n_est": float(vt_est[0]), "vt_e_est": float(vt_est[1]),
        }
        self.last_vis_t = float(t_arrival)
        self.valid_vis = True
        return True

    def _init_visual(self):
        self.vis = None
        self.tracker.reset()
        # initial visual measurement at lock (arrival at t=0, no latency)
        ok = self._measure_visual(0.0, self.e[0], self.e[1], self.h, self.v[0], self.v[1], 0.0)
        if not ok:
            # place inside FOV if random start near edge (should not happen for sampled range)
            self.vis = {
                "du": 0.0, "dv": 0.0, "w_norm": 0.15, "h_norm": 0.15,
                "e_n": float(self.e[0]), "e_e": float(self.e[1]),
                "edot_n": 0.0, "edot_e": 0.0,
                "vt_n_est": float(self.v[0]), "vt_e_est": float(self.v[1]),
            }
            self.last_vis_t = 0.0
            self.valid_vis = False

    # --------------------------------------------------------------- obs/reward
    def _obs(self):
        age = max(0.0, self.t - self.last_vis_t)
        return make_obs(self.vis, self.h, self.h_des, self.v[0], self.v[1], self.v[2], self.prev_cmd, age)

    def _reward(self, vis_valid):
        e2 = float(np.hypot(self.e[0], self.e[1]))
        herr = abs(self.h - self.h_des)
        a = self.prev_action
        # tracking + altitude + effort/smoothness + visual-out-of-FOV penalty
        r = 0.30
        r -= 0.80 * min(1.5, e2)
        r -= 0.60 * min(1.0, herr / 0.5)
        r -= 0.04 * float(np.sum(a * a))
        r -= 0.08 * float(np.sum((a - getattr(self, "_last_a", np.zeros(3))) ** 2))
        if not vis_valid:
            r -= 0.5
        self._last_a = a.copy()
        return r

    # -------------------------------------------------------------------- step
    def step(self, action):
        if self.done:
            return self._obs(), 0.0, True, {"outcome": self.outcome}
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        u_cmd = action_to_velocity(a).astype(np.float64)
        self.prev_action = a
        self.cmd_queue.append(u_cmd.copy())
        u_delayed = np.array(self.cmd_queue[-1 - self.act_delay_steps], dtype=np.float64)

        # first-order PX4 velocity loop + slow world-frame disturbance
        tau = max(0.05, self.tau)
        self.v += (self.dt / tau) * (u_delayed - self.v) + self.dt * self.disturbance
        self.v = np.clip(self.v, [-1.8, -1.8, -1.0], [1.8, 1.8, 1.0])

        # integrate relative horizontal error and height
        self.e += self.dt * (self.vt - self.v[:2])
        self.h -= self.dt * self.v[2]
        self.t += self.dt
        self.steps += 1
        self.hist.append((self.t, self.e[0], self.e[1], self.h, self.v[0], self.v[1], self.v[2]))

        # visual measurement arrives every ~0.10 s using state from capture time (delay)
        self.vis_countdown -= self.dt
        if self.vis_countdown <= 0.0:
            self.vis_countdown += self.visual_dt * self.rng.uniform(0.9, 1.1)
            dropped = self.rng.random() < self.dropout_p
            if not dropped:
                idx = max(0, len(self.hist) - 1 - self.vis_delay_steps)
                _, e_n_c, e_e_c, h_c, vn_c, ve_c, _ = self.hist[idx]
                self._measure_visual(self.t, e_n_c, e_e_c, h_c, vn_c, ve_c, self.t)
            else:
                self.valid_vis = False

        # descent schedule: hover at 4.1 m until (t>=2.8 s and measured error < 0.22 m)
        # OR t>=4.5 s max-wait fallback; then ramp to 2.0 m.  The max-wait makes the
        # state machine robust to slightly under-converged tracking (no endless hover).
        if not self.descending:
            en_m = self.vis["e_n"] if self.vis else 99.0
            ee_m = self.vis["e_e"] if self.vis else 99.0
            age = self.t - self.last_vis_t
            if (self.t >= 2.8 and age < 0.25 and math.hypot(en_m, ee_m) < 0.22) or self.t >= 4.5:
                self.descending = True
                self.t_desc = self.t
            self.h_des = H_HOVER
        else:
            self.h_des = max(H_DESCENT_FLOOR, H_HOVER - DESCENT_RATE * (self.t - self.t_desc))

        # episode termination at the shared terminal hand-off trigger (h<=2.06 m, same as run_mission.py)
        err_true = float(np.hypot(self.e[0], self.e[1]))
        if self.h <= 2.06:
            self.done = True
            self.outcome = "reached_terminal"
            if err_true < 0.12:
                bonus = 16.0
            elif err_true < 0.22:
                bonus = 12.0
            elif err_true < 0.35:
                bonus = 7.0
            elif err_true < 0.55:
                bonus = 1.0
            else:
                bonus = -6.0
            r = self._reward(self.valid_vis) + bonus
            info = {"outcome": self.outcome, "err_true": err_true, "h": self.h,
                    "final_err": err_true, "success": err_true < 0.35, "strict_success": err_true < 0.22}
            return self._obs(), float(r), True, info
        if self.t > 15.0 or err_true > 7.0:
            self.done = True
            self.outcome = "timeout" if self.t > 15.0 else "out_of_range"
            r = self._reward(self.valid_vis) - 8.0
            return self._obs(), float(r), True, {"outcome": self.outcome, "err_true": err_true, "h": self.h,
                                                 "final_err": err_true, "success": False, "strict_success": False}
        r = self._reward(self.valid_vis)
        return self._obs(), float(r), False, {"outcome": "running", "err_true": err_true, "h": self.h}

    # ---------------------------------------------------------- observation teacher
    @staticmethod
    def teacher_action(obs, kp=1.1, kz=1.2):
        """Analytic teacher using ONLY the same observation (for demo seeding/BC)."""
        en = obs[4] * 3.0; ee = obs[5] * 3.0
        vtn = obs[8]; vte = obs[9]
        herr = obs[11]  # h_des - h
        vn_cmd = np.clip(vtn + kp * en, -1.0, 1.0)
        ve_cmd = np.clip(vte + kp * ee, -1.0, 1.0)
        vd_cmd = np.clip(-kz * herr, -0.5, 0.5)
        return velocity_to_action([vn_cmd, ve_cmd, vd_cmd])
