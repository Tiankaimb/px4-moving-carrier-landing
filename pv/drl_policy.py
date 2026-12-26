"""DRL visual-to-control policy: observation/action contract shared by training and PX4 deployment.

The policy is an actor-critic (SAC) network over onboard visual + flight-state features.
Vision enters through the detected red-H pad geometry (normalized pixel centre offsets,
bounding-box scale), the visually-derived ground offsets and an image-difference target
velocity estimate; no ground-truth relative position is used at deployment.  The output is
a full 3-D velocity command (v_n, v_e, v_d) in NED, which is sent to PX4 Offboard.

Inspired by:
  - Ladosz et al., "Autonomous Landing on a Moving Platform Using Vision-Based Deep
    Reinforcement Learning", IEEE RA-L 9(5), 2024 (vision-based DRL landing, 3-D velocity,
    domain randomisation).
  - Shin et al., "Vision-Based Autonomous Drone Landing on Moving Platforms With Uncertain
    Motion via Deep Reinforcement Learning", IEEE RA-L 11(5), 2026 (active perception).
For reproducibility on CPU/limited samples we use low-dimensional visual-geometric features
rather than raw 320x240 pixels end-to-end; the gap is discussed in docs/DRL_EXPERIMENTS.md.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# Must match pv.yolo_kcf / x500_mono_cam_down (320x240, f=134.98 px, 1.4 m pad)
IMG_W = 320
IMG_H = 240
FOCAL_PX = 134.98
PAD_SIZE_M = 1.4
H_HOVER = 4.10
H_TERMINAL = 2.00
DESCENT_RATE = 0.24
V_CAR = 0.25

ACT_DIM = 3
ACTION_SCALE = np.array([1.0, 1.0, 0.5], dtype=np.float32)  # vn, ve, vd [m/s]
H_MAX_ACTION = 1.35

OBS_NAMES = [
    "du_norm", "dv_norm", "w_norm", "h_norm",            # pixel centre offsets + bbox scale
    "e_n_vis", "e_e_vis",                               # visual ground offset /3 m
    "edot_n", "edot_e", "vt_n_est", "vt_e_est",         # visual velocity features
    "h_true", "h_err",                                  # height /4.5, (h_des-h)/1
    "vn", "ve", "vd",                                   # PX4 NED velocity /1.5,/1.0
    "prev_vn", "prev_ve", "prev_vd",                    # previous applied command
    "meas_age",                                         # visual measurement age
]
OBS_DIM = len(OBS_NAMES)


def _clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def action_to_velocity(a):
    """Map actor output in [-1,1]^3 to NED velocity command (m/s)."""
    a = np.asarray(a, dtype=np.float32).reshape(ACT_DIM)
    a = _clip(a, -1.0, 1.0)
    v = a * ACTION_SCALE
    hn = float(np.linalg.norm(v[:2]))
    if hn > H_MAX_ACTION:
        v[:2] *= H_MAX_ACTION / hn
    return v.astype(np.float32)


def velocity_to_action(v):
    v = np.asarray(v, dtype=np.float32).reshape(ACT_DIM)
    return _clip(v / ACTION_SCALE, -1.0, 1.0).astype(np.float32)


class VisualVelocityTracker:
    """Estimate relative velocity e_dot and target velocity from consecutive visual offsets."""

    def __init__(self, alpha=0.55, clip=1.5):
        self.alpha = float(alpha)
        self.clip = float(clip)
        self.reset()

    def reset(self):
        self.prev = None
        self.edot = np.zeros(2, dtype=np.float32)
        self.valid = False

    def update(self, t, e_n, e_e):
        e = np.array([e_n, e_e], dtype=np.float64)
        if self.prev is not None:
            dt = float(t) - self.prev[2]
            if 0.03 <= dt <= 0.35:
                raw = _clip((e - self.prev[:2]) / dt, -self.clip, self.clip)
                if not self.valid:
                    self.edot = raw.astype(np.float32)
                    self.valid = True
                else:
                    self.edot = (self.alpha * raw + (1.0 - self.alpha) * self.edot).astype(np.float32)
        self.prev = (float(e[0]), float(e[1]), float(t))
        return self.edot


def make_obs(vis, h_true, h_des, vn, ve, vd, prev_cmd, meas_age):
    """Build the 19-D observation.  All inputs are onboard-available at deployment."""
    du = float(vis["du"])
    dv = float(vis["dv"])
    obs = np.array([
        _clip(du, -2.0, 2.0), _clip(dv, -2.0, 2.0),
        _clip(vis["w_norm"], 0.0, 1.2), _clip(vis["h_norm"], 0.0, 1.2),
        _clip(vis["e_n"] / 3.0, -1.5, 1.5), _clip(vis["e_e"] / 3.0, -1.5, 1.5),
        _clip(vis["edot_n"] / 1.5, -1.0, 1.0), _clip(vis["edot_e"] / 1.5, -1.0, 1.0),
        _clip(vis["vt_n_est"], -1.2, 1.2), _clip(vis["vt_e_est"], -1.2, 1.2),
        _clip(h_true / 4.5, 0.0, 1.2), _clip((h_des - h_true), -2.0, 2.0),
        _clip(vn / 1.5, -1.5, 1.5), _clip(ve / 1.5, -1.5, 1.5), _clip(vd / 1.0, -1.5, 1.5),
        _clip(prev_cmd[0], -1.0, 1.0), _clip(prev_cmd[1], -1.0, 1.0), _clip(prev_cmd[2] / 0.5, -1.0, 1.0),
        _clip(float(meas_age), 0.0, 0.30) / 0.15,
    ], dtype=np.float32)
    return obs


def obs_from_measurement(u, v, w_px, h_px, e_n, e_e, edot_n, edot_e, vt_n, vt_e,
                         h_true, h_des, vn, ve, vd, prev_cmd, meas_age):
    vis = {
        "du": (u - (IMG_W - 1) / 2.0) / (IMG_W / 2.0),
        "dv": (v - (IMG_H - 1) / 2.0) / (IMG_H / 2.0),
        "w_norm": w_px / IMG_W, "h_norm": h_px / IMG_H,
        "e_n": e_n, "e_e": e_e,
        "edot_n": edot_n, "edot_e": edot_e,
        "vt_n_est": vt_n, "vt_e_est": vt_e,
    }
    return make_obs(vis, h_true, h_des, vn, ve, vd, prev_cmd, meas_age)


def actor_class():
    import torch
    import torch.nn as nn

    class GaussianActor(nn.Module):
        def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=256):
            super().__init__()
            self.fc1 = nn.Linear(obs_dim, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.mean = nn.Linear(hidden, act_dim)
            self.log_std = nn.Linear(hidden, act_dim)
            self.act_dim = act_dim

        def forward(self, obs):
            x = torch.relu(self.fc1(obs))
            x = torch.relu(self.fc2(x))
            mean = self.mean(x)
            log_std = torch.clamp(self.log_std(x), -5.0, 2.0)
            return mean, log_std

        def act(self, obs, deterministic=False, eps=None):
            mean, log_std = self.forward(obs)
            if deterministic:
                return torch.tanh(mean)
            std = log_std.exp()
            if eps is None:
                eps = torch.randn_like(mean)
            return torch.tanh(mean + std * eps)

    return GaussianActor


def load_actor(path, device="cpu"):
    import torch
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    cls = actor_class()
    actor = cls(obs_dim=ckpt.get("obs_dim", OBS_DIM), act_dim=ckpt.get("act_dim", ACT_DIM),
                hidden=ckpt.get("hidden", 256))
    actor.load_state_dict(ckpt["state_dict"])
    actor.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return actor, meta


def act_deterministic_np(actor, obs):
    import torch
    with torch.no_grad():
        a = actor.act(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), deterministic=True)
    return a.squeeze(0).cpu().numpy()
