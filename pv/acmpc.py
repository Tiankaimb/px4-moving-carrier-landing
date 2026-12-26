"""Actor-Critic Model Predictive Control (AC-MPC) for the visual landing task.

Implements the core architecture/requirements of:
  Romero, Aljalbout, Song, Scaramuzza, "Actor-Critic Model Predictive Control:
  Differentiable Optimization Meets Reinforcement Learning for Agile Flight",
  IEEE T-RO 42, 2026.

Core components (mapped to paper2):
  * Neural cost map: observation -> per-stage diagonal state/input quadratic weights
    Q_k, R_k and linear terms p_k, r_k (plus terminal P, p_N), positive-bounded via
    sigmoid for quadratic weights; linear terms bounded via tanh for stability.
  * Differentiable MPC layer: a linear visual-servo model (relative error e, height h,
    velocity v with first-order PX4 velocity loop) and a box-constrained QP over a
    horizon of N velocity commands, solved by unrolled FISTA projected gradient so
    gradients from the actor loss flow through the MPC solution back to the cost map.
  * Actor-critic PPO: Gaussian exploration around the MPC mean with learnable std;
    clipped surrogate actor loss; value critic.
  * MPVE (Model-Predictive Value Expansion): critic target augmented with H-step
    predicted states/rewards from the MPC rollout using the TD-k trick.
  * Input constraints: |v_n|,|v_e| <= 0.95 m/s, |v_d| <= 0.45 m/s; action executed as
    normalized command via the same action_to_velocity contract as DRL-SAC.

Adaptations for this project (documented in docs/ACMPC_PRACTICE.md):
  - low-dimensional visual-geometric observation instead of raw pixels;
  - diagonal quadratic weights are bounded to [0.05,20] for Q/R and [0.1,60] for P,
    linear terms to [-1.5,1.5] state / [-1,1] input (paper2 uses sigmoid with
    [0.1,1e5] for both quadratic and linear coefficients);
  - the MPC model is the calibrated first-order velocity-loop visual-servo model used
    by the training simulator, not a full quadrotor thrust/rate model;
  - PPO + MPVE are implemented from scratch in PyTorch for this task.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pv.drl_policy import (
    ACT_DIM, ACTION_SCALE, DESCENT_RATE, H_TERMINAL, OBS_DIM, OBS_NAMES, V_CAR,
    action_to_velocity,
)

# MPC model / horizon
MPC_N = 10
MPC_DT = 0.04
MPC_TAU = 0.16
MPC_A = math.exp(-MPC_DT / MPC_TAU)
MPC_B = 1.0 - MPC_A
ACTOR_OBS_DIM = OBS_DIM + 2     # base 19 + descending flag + h_des/4.5
CRITIC_STATE_DIM = 10
U_MIN = np.array([-0.95, -0.95, -0.45], dtype=np.float32)
U_MAX = np.array([0.95, 0.95, 0.45], dtype=np.float32)
ACTION_SCALE_T = torch.tensor(ACTION_SCALE, dtype=torch.float32)
U_MIN_T = torch.tensor(U_MIN, dtype=torch.float32)
U_MAX_T = torch.tensor(U_MAX, dtype=torch.float32)
# nominal tracking-MPC cost weights used to initialise the neural cost map
NOM_Q = np.array([2.5, 2.5, 1.2, 0.15, 0.15, 0.25], dtype=np.float32)
NOM_R = np.array([0.8, 0.8, 0.8], dtype=np.float32)
NOM_P = np.array([12.0, 12.0, 6.0, 0.5, 0.5, 0.6], dtype=np.float32)
Q_MIN, Q_MAX = 0.05, 20.0
R_MIN, R_MAX = 0.05, 20.0
P_MIN, P_MAX = 0.1, 60.0
PMIN_LIN, PMAX_LIN = -1.5, 1.5
RMIN_LIN, RMAX_LIN = -1.0, 1.0


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def action_to_velocity_torch(a):
    """Torch version of pv.drl_policy.action_to_velocity (a in [-1,1]^3)."""
    a = torch.clamp(a, -1.0, 1.0)
    v = a * ACTION_SCALE_T.to(a.device)
    return v


def velocity_to_action_torch(v):
    return v / ACTION_SCALE_T.to(v.device)


def build_actor_obs(obs19, h_des, descending):
    """Concatenate the base 19-D DRL observation with [descending_flag, h_des/4.5]."""
    obs19 = np.asarray(obs19, dtype=np.float32).reshape(-1)
    return np.concatenate([obs19, np.array([1.0 if descending else 0.0, float(h_des) / 4.5], dtype=np.float32)])


def critic_state_from_actor_obs(o21):
    """10-D physical/value state from the 21-D actor observation (torch, batched)."""
    e_n = o21[..., 4] * 3.0
    e_e = o21[..., 5] * 3.0
    h = o21[..., 10] * 4.5
    vn = o21[..., 12] * 1.5
    ve = o21[..., 13] * 1.5
    vd = o21[..., 14] * 1.0
    vt_n = o21[..., 8]
    vt_e = o21[..., 9]
    desc = o21[..., 19]
    h_des = o21[..., 20] * 4.5
    return torch.stack([e_n / 3.0, e_e / 3.0, h / 4.5, vn / 1.5, ve / 1.5, vd / 1.0,
                        vt_n / 1.2, vt_e / 1.2, h_des / 4.5, desc], dim=-1)


def critic_state_from_xpred(x_pred, vt_ref, desc, k):
    """Build critic state at horizon step k from predicted physical x=[e_n,e_e,h,vn,ve,vd]."""
    # x_pred: (B, N+1, 6); vt_ref: (B,2); desc: (B,)
    xt = x_pred[:, k, :]
    h = xt[:, 2]
    h_des_k = 0.0  # placeholder replaced below via stored h_des? handled in trainer with h_des
    return xt, h_des_k


class CostMap(nn.Module):
    """Observation -> diagonal quadratic cost coefficients (Q_k, R_k, P) and linear terms (p_k, r_k, p_N)."""

    def __init__(self, obs_dim=ACTOR_OBS_DIM, hidden=192, n=MPC_N):
        super().__init__()
        self.n = n
        self.n_out = n * 18 + 12
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, self.n_out)
        self._init_nominal()

    def _init_nominal(self):
        n = self.n
        bias_q = np.tile(_logit((NOM_Q - Q_MIN) / (Q_MAX - Q_MIN)), n)
        bias_r = np.tile(_logit((NOM_R - R_MIN) / (R_MAX - R_MIN)), n)
        bias_p = np.zeros(n * 6, dtype=np.float32)
        bias_rr = np.zeros(n * 3, dtype=np.float32)
        bias_P = _logit((NOM_P - P_MIN) / (P_MAX - P_MIN))
        bias_pN = np.zeros(6, dtype=np.float32)
        bias = np.concatenate([bias_q, bias_r, bias_p, bias_rr, bias_P, bias_pN])
        with torch.no_grad():
            nn.init.constant_(self.out.bias, 0.0)
            self.out.bias.copy_(torch.from_numpy(bias.astype(np.float32)))
            # start exactly at the nominal tracking-MPC cost map (residual-like init);
            # PPO learns the last-layer weights from a small random seed.
            nn.init.normal_(self.out.weight, 0.0, 0.0005)

    def forward(self, o):
        B = o.shape[0]; n = self.n
        x = F.relu(self.fc1(o)); x = F.relu(self.fc2(x)); raw = self.out(x)
        i = 0
        q = raw[:, i:i + n * 6].reshape(B, n, 6); i += n * 6
        r = raw[:, i:i + n * 3].reshape(B, n, 3); i += n * 3
        p = raw[:, i:i + n * 6].reshape(B, n, 6); i += n * 6
        rr = raw[:, i:i + n * 3].reshape(B, n, 3); i += n * 3
        P = raw[:, i:i + 6]; i += 6
        pN = raw[:, i:i + 6]; i += 6
        Q = Q_MIN + (Q_MAX - Q_MIN) * torch.sigmoid(q)
        R = R_MIN + (R_MAX - R_MIN) * torch.sigmoid(r)
        P = P_MIN + (P_MAX - P_MIN) * torch.sigmoid(P)
        p = PMAX_LIN * torch.tanh(p)
        rr = RMAX_LIN * torch.tanh(rr)
        pN = PMAX_LIN * torch.tanh(pN)
        return {"Q": Q, "R": R, "P": P, "p": p, "r": rr, "pN": pN}


class DiffMPC(nn.Module):
    """Differentiable linear visual-servo MPC with box input constraints (unrolled FISTA)."""

    def __init__(self, n=MPC_N, dt=MPC_DT, tau=MPC_TAU):
        super().__init__()
        self.n = n; self.dt = dt; self.tau = tau
        a = math.exp(-dt / tau); b = 1.0 - a
        # state order: [e_n, e_e, h, vn, ve, vd]; input [un, ue, ud]
        A = np.zeros((6, 6), dtype=np.float32)
        A[0, 0] = 1.0; A[0, 3] = -dt * a
        A[1, 1] = 1.0; A[1, 4] = -dt * a
        A[2, 2] = 1.0; A[2, 5] = -dt * a
        A[3, 3] = a; A[4, 4] = a; A[5, 5] = a
        B = np.zeros((6, 3), dtype=np.float32)
        B[0, 0] = -dt * b
        B[1, 1] = -dt * b
        B[2, 2] = -dt * b
        B[3, 0] = b; B[4, 1] = b; B[5, 2] = b
        self.register_buffer("A", torch.from_numpy(A))
        self.register_buffer("B", torch.from_numpy(B))
        A_pows = [torch.eye(6)]
        for _ in range(n):
            A_pows.append(A_pows[-1] @ self.A)
        self.register_buffer("A_pows", torch.stack(A_pows, dim=0))  # (n+1,6,6)
        # S[k] maps flattened U (n*3) to z_k (6): z_k = A^k z0 + S[k] @ U
        S = torch.zeros((n + 1, n * 3, 6))
        for k in range(1, n + 1):
            for j in range(k):
                S[k, 3 * j:3 * j + 3, :] = (A_pows[k - 1 - j] @ self.B).T
        self.register_buffer("S", S)  # (n+1, n*3, 6)

    def obs_to_x0(self, o21):
        """Recover physical state x0=[e_n,e_e,h,vn,ve,vd], references and vt from actor obs."""
        e_n = o21[:, 4] * 3.0; e_e = o21[:, 5] * 3.0
        h = o21[:, 10] * 4.5
        vn = o21[:, 12] * 1.5; ve = o21[:, 13] * 1.5; vd = o21[:, 14] * 1.0
        vt_n = o21[:, 8]; vt_e = o21[:, 9]
        desc = torch.clamp(o21[:, 19], 0.0, 1.0)
        h_des = o21[:, 20] * 4.5
        x0 = torch.stack([e_n, e_e, h, vn, ve, vd], dim=-1)
        vt_ref = torch.stack([vt_n, vt_e], dim=-1)
        vd_ref = DESCENT_RATE * desc
        return x0, vt_ref, h_des, desc, vd_ref

    def _h_ref(self, h_des, desc, k):
        return h_des - DESCENT_RATE * self.dt * float(k) * desc

    def forward(self, cost, o21, warm_start=None, iters=40):
        B = o21.shape[0]; n = self.n; m = n * 3
        x0, vt_ref, h_des, desc, vd_ref = self.obs_to_x0(o21)
        u_ref = torch.stack([vt_ref[:, 0], vt_ref[:, 1], vd_ref], dim=-1)  # (B,3)
        x_ref0 = torch.stack([torch.zeros_like(h_des), torch.zeros_like(h_des), h_des, vt_ref[:, 0], vt_ref[:, 1], vd_ref], dim=-1)
        z0 = x0 - x_ref0
        Q = cost["Q"]; R = cost["R"]; P = cost["P"]; p = cost["p"]; rr = cost["r"]; pN = cost["pN"]
        H = torch.zeros(B, m, m, device=o21.device, dtype=o21.dtype)
        f = torch.zeros(B, m, device=o21.device, dtype=o21.dtype)
        S = self.S.to(o21.device); Ap = self.A_pows.to(o21.device)
        # state costs at k=0..n-1
        for j in range(n):
            Sj = S[j]  # (m,6)
            zfree = torch.einsum("ij,bj->bi", Ap[j], z0)  # (B,6)
            H = H + 2.0 * torch.einsum("mi,bi,ni->bmn", Sj, Q[:, j], Sj)
            f = f + 2.0 * torch.einsum("mi,bi->bm", Sj, Q[:, j] * zfree) + torch.einsum("mi,bi->bm", Sj, p[:, j])
        # terminal state cost
        SN = S[n]; zfreeN = torch.einsum("ij,bj->bi", Ap[n], z0)
        H = H + 2.0 * torch.einsum("mi,bi,ni->bmn", SN, P, SN)
        f = f + 2.0 * torch.einsum("mi,bi->bm", SN, P * zfreeN) + torch.einsum("mi,bi->bm", SN, pN)
        # input costs around u_ref
        for j in range(n):
            idx = slice(3 * j, 3 * j + 3)
            H[:, idx, idx] = H[:, idx, idx] + torch.diag_embed(2.0 * R[:, j])
            f[:, idx] = f[:, idx] + (-2.0 * R[:, j] * u_ref + rr[:, j])
        H = 0.5 * (H + H.transpose(1, 2)) + 1e-5 * torch.eye(m, device=o21.device, dtype=o21.dtype).unsqueeze(0)
        # accelerated projected gradient with step from largest eigenvalue (detached)
        L = torch.linalg.eigvalsh(H.detach()).max(dim=-1).values.clamp(min=1e-4)
        step = (1.0 / L).unsqueeze(-1)
        if warm_start is None:
            U = torch.zeros(B, m, device=o21.device, dtype=o21.dtype)
        else:
            U = warm_start.to(o21.device).reshape(B, m).clone()
        Y = U.clone(); t = 1.0
        umin = U_MIN_T.to(o21.device).repeat(n); umax = U_MAX_T.to(o21.device).repeat(n)
        eye = torch.eye(m, device=o21.device, dtype=o21.dtype)
        for _ in range(iters):
            grad = torch.bmm(H, Y.unsqueeze(-1)).squeeze(-1) + f
            U_new = torch.clamp(Y - step * grad, umin, umax)
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            Y = U_new + ((t - 1.0) / t_new) * (U_new - U)
            U = U_new; t = t_new
        # predicted states x_k (physical): z_k = A^k z0 + S[k] U; x_k = z_k + x_ref_k
        Z = torch.einsum("kij,bj->bki", Ap, z0) + torch.einsum("kui,bu->bki", S, U)
        k_idx = torch.arange(n + 1, device=o21.device, dtype=o21.dtype)
        h_ref_all = h_des.unsqueeze(1) - DESCENT_RATE * self.dt * desc.unsqueeze(1) * k_idx.unsqueeze(0)
        x_ref = torch.stack([
            torch.zeros_like(h_ref_all), torch.zeros_like(h_ref_all), h_ref_all,
            vt_ref[:, 0:1].expand(-1, n + 1), vt_ref[:, 1:2].expand(-1, n + 1),
            vd_ref.unsqueeze(1).expand(-1, n + 1)
        ], dim=-1)
        x_pred = Z + x_ref
        U3 = U.reshape(B, n, 3)
        return {"u0": U3[:, 0, :], "U": U3, "U_flat": U, "x_pred": x_pred, "x_ref": x_ref,
                "vt_ref": vt_ref, "h_des": h_des, "desc": desc, "u_ref": u_ref, "z0": z0}


class ValueCritic(nn.Module):
    def __init__(self, state_dim=CRITIC_STATE_DIM, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, s):
        return self.net(s).squeeze(-1)


class ACMPCPolicy(nn.Module):
    """Actor = neural cost map + differentiable MPC last layer + Gaussian exploration."""

    def __init__(self, obs_dim=ACTOR_OBS_DIM, hidden=192, n=MPC_N, init_log_std=math.log(0.22)):
        super().__init__()
        self.n = n
        self.cost_map = CostMap(obs_dim=obs_dim, hidden=hidden, n=n)
        self.mpc = DiffMPC(n=n)
        self.log_std = nn.Parameter(torch.ones(ACT_DIM) * init_log_std)

    def forward(self, o, warm_start=None, deterministic=False, iters=40, eps=None, actions=None):
        cost = self.cost_map(o)
        sol = self.mpc(cost, o, warm_start=warm_start, iters=iters)
        a_mean = torch.clamp(velocity_to_action_torch(sol["u0"]), -1.0, 1.0)
        std = self.log_std.exp().clamp(0.02, 1.0)
        if actions is not None:
            a_raw = actions
        elif deterministic:
            a_raw = a_mean
        else:
            if eps is None:
                eps = torch.randn_like(a_mean)
            a_raw = a_mean + std * eps
        logp = (-0.5 * ((a_raw - a_mean) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(dim=-1)
        sol.update({"a_mean": a_mean, "a_raw": a_raw, "logp": logp, "std": std})
        return sol


def load_acmpc(path, map_location="cpu"):
    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    cfg = ckpt.get("config", {})
    n = int(cfg.get("mpc_N", MPC_N))
    pol = ACMPCPolicy(obs_dim=int(ckpt.get("actor_obs_dim", ACTOR_OBS_DIM)), hidden=int(ckpt.get("cost_hidden", 192)), n=n)
    pol.load_state_dict(ckpt["policy_state_dict"])
    pol.eval()
    critic = None
    if "critic_state_dict" in ckpt:
        critic = ValueCritic(state_dim=int(ckpt.get("critic_state_dim", CRITIC_STATE_DIM)), hidden=int(ckpt.get("critic_hidden", 256)))
        critic.load_state_dict(ckpt["critic_state_dict"]); critic.eval()
    return pol, critic, ckpt


def policy_action_np(pol, actor_obs21, iters=60, deterministic=True):
    with torch.no_grad():
        o = torch.as_tensor(np.asarray(actor_obs21, dtype=np.float32)).reshape(1, -1)
        sol = pol(o, deterministic=deterministic, iters=iters)
    a = sol["a_raw"][0].cpu().numpy()
    a = np.clip(a, -1.0, 1.0).astype(np.float32)
    return a, float(sol["a_mean"][0, 0].item()), sol
