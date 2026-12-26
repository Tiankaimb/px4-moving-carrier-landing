"""Model Predictive Contouring Control (MPCC) for moving-target visual servoing.

The controller is a receding-horizon quadratic MPC in the target-relative frame.
For a predicted target velocity v_t, the target's path direction is d=v_t/||v_t||;
the relative position error e = p_target - p_uav is decomposed into

    contouring error   e_c = cross(d, e)      (perpendicular to target path)
    lag error          e_l = dot(d, e)        (along target path)

Both are penalised over an N-step horizon with different weights (contouring is
weighted more), together with relative control effort ||u - v_t||^2 and command
smoothness ||u_k - u_{k-1}||^2.  The UAV velocity loop is modelled as a
first-order lag (time constant tau_v) around the PX4 Offboard velocity setpoint.
Box constraints bound every commanded horizontal velocity component to +-vmax.
The resulting strictly convex QP is solved every control step with OSQP and the
first control action is sent to PX4 Offboard (receding-horizon principle).

This differs from the baseline PI+velocity-feedforward controller: it predicts
coupled future contouring/lag errors, explicitly handles velocity saturation and
balances lateral contouring vs. along-track lag over a preview horizon.
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np
import osqp
from scipy import sparse


class TargetVelocityEstimator:
    """Estimate target ground velocity from vision offsets + PX4 local position.

    Target NED position = drone NED position + (north, east) vision offset.
    A sliding-window linear regression over ~1 s smooths pixel quantisation.
    Updates are frozen below freeze_height to avoid low-altitude scale bias.
    """

    def __init__(self, window_s=8.0, min_span_s=0.35, min_samples=4, alpha=0.15,
                 max_speed=1.0, freeze_height=2.5):
        self.window_s = window_s
        self.min_span_s = min_span_s
        self.min_samples = min_samples
        self.alpha = alpha
        self.max_speed = max_speed
        self.freeze_height = freeze_height
        self.samples = deque()
        self.v = np.zeros(2)
        self.valid = False
        self.last_dir = np.array([0.0, 1.0])

    def update(self, t, drone_n, drone_e, e_n, e_e, h_true):
        if h_true < self.freeze_height or not np.isfinite([t, drone_n, drone_e, e_n, e_e]).all():
            return self.v.copy()
        pt = np.array([drone_n + e_n, drone_e + e_e], dtype=float)
        self.samples.append((float(t), pt))
        while self.samples and t - self.samples[0][0] > self.window_s:
            self.samples.popleft()
        if len(self.samples) >= self.min_samples:
            ts = np.array([s[0] for s in self.samples])
            span = ts[-1] - ts[0]
            if span >= self.min_span_s:
                pts = np.array([s[1] for s in self.samples])
                tc = ts - ts.mean()
                var = float(tc @ tc)
                if var > 1e-8:
                    slope = (tc[:, None] * (pts - pts.mean(axis=0))).sum(axis=0) / var
                    if np.linalg.norm(slope) <= self.max_speed:
                        slope = np.clip(slope, -self.max_speed, self.max_speed)
                        if not self.valid:
                            self.v = slope
                            self.valid = True
                        else:
                            self.v = self.alpha * slope + (1.0 - self.alpha) * self.v
                        if np.linalg.norm(self.v) > 0.03:
                            self.last_dir = self.v / np.linalg.norm(self.v)
        return self.v.copy()


class MPCCController:
    def __init__(self, N=20, dt=0.10, tau_v=0.16, q_contour=4.0, q_lag=1.2,
                 q_control=0.30, q_du=1.0, terminal_scale=3.0, vmax=0.95,
                 eps_abs=2e-4, eps_rel=2e-4, max_iter=600):
        self.N = int(N)
        self.dt = float(dt)
        self.tau_v = float(tau_v)
        self.q_contour = float(q_contour)
        self.q_lag = float(q_lag)
        self.q_control = float(q_control)
        self.q_du = float(q_du)
        self.terminal_scale = float(terminal_scale)
        self.vmax = float(vmax)
        self.eps_abs = eps_abs
        self.eps_rel = eps_rel
        self.max_iter = max_iter
        self.n = 2 * self.N
        self.last_dir = np.array([0.0, 1.0])
        self.last_u = np.zeros(2)
        self.last_solve_ms = 0.0
        self.last_status = ""
        self.last_obj = float("nan")

        a = float(np.exp(-self.dt / self.tau_v))
        self.a = a
        I2 = np.eye(2)
        A = np.zeros((4, 4))
        A[:2, :2] = I2
        A[:2, 2:] = -self.dt * a * I2
        A[2:, 2:] = a * I2
        B = np.zeros((4, 2))
        B[:2, :] = -self.dt * (1.0 - a) * I2
        B[2:, :] = (1.0 - a) * I2
        self.A = A
        self.B = B

        # G[k] maps the stacked control vector U (2N) to the predicted relative
        # position error e_k (2): e_k = ebase_k + G[k] @ U.
        G = np.zeros((self.N + 1, 2, self.n))
        Apow = [np.eye(4)]
        for _ in range(self.N):
            Apow.append(Apow[-1] @ A)
        for k in range(1, self.N + 1):
            for j in range(k):
                G[k][:, 2 * j:2 * j + 2] = (Apow[k - 1 - j] @ B)[:2, :]
        self.G = G

        # D U = [u_0 - u_prev, u_1-u_0, ..., u_{N-1}-u_{N-2}]
        D = np.zeros((self.n, self.n))
        D[:2, :2] = I2
        for k in range(1, self.N):
            D[2 * k:2 * k + 2, 2 * k:2 * k + 2] = I2
            D[2 * k:2 * k + 2, 2 * k - 2:2 * k] = -I2
        self.D = D
        self.DtD = D.T @ D
        self.ones_eye = np.eye(self.n)

    @staticmethod
    def _Hmat(d, qc, ql):
        d = d / max(np.linalg.norm(d), 1e-9)
        perp = np.array([-d[1], d[0]])
        return qc * np.outer(perp, perp) + ql * np.outer(d, d)

    def solve(self, e_n, e_e, v_n, v_e, vt_n, vt_e, u_prev=None):
        t0 = time.perf_counter()
        vt = np.array([vt_n, vt_e], dtype=float)
        spd = float(np.linalg.norm(vt))
        if spd > 0.04:
            d = vt / spd
            self.last_dir = d.copy()
        else:
            d = self.last_dir
        H = self._Hmat(d, self.q_contour, self.q_lag)
        Ht = self._Hmat(d, self.q_contour * self.terminal_scale, self.q_lag * self.terminal_scale)
        x = np.array([e_n, e_e, v_n, v_e], dtype=float)
        n = self.n
        P = np.zeros((n, n)); q = np.zeros(n)
        dt_vt = np.array([self.dt * vt_n, self.dt * vt_e, 0.0, 0.0])
        for k in range(self.N + 1):
            if k >= 1:
                Gk = self.G[k]
                Hk = Ht if k == self.N else H
                P += 2.0 * (Gk.T @ Hk @ Gk)
                q += 2.0 * (Gk.T @ Hk @ x[:2])
            if k < self.N:
                # Base trajectory uses U=0: x <- A x + [dt*vt; 0]
                x = self.A @ x + dt_vt
        vt_rep = np.tile(vt, self.N)
        P += 2.0 * self.q_control * self.ones_eye
        q += -2.0 * self.q_control * vt_rep
        b = np.zeros(n)
        b[:2] = self.last_u if u_prev is None else np.asarray(u_prev, dtype=float)
        P += 2.0 * self.q_du * self.DtD
        q += -2.0 * self.q_du * (self.D.T @ b)
        P = 0.5 * (P + P.T)
        # tiny regularisation keeps P strictly PD
        P += 1e-8 * np.eye(n)

        prob = osqp.OSQP()
        prob.setup(P=sparse.csc_matrix(P), q=q, A=sparse.eye(n, format="csc"),
                   l=-self.vmax * np.ones(n), u=self.vmax * np.ones(n),
                   verbose=False, eps_abs=self.eps_abs, eps_rel=self.eps_rel,
                   max_iter=self.max_iter, polish=False, warm_starting=True)
        res = prob.solve()
        status = res.info.status
        if res.x is None or not np.isfinite(res.x[:2]).all():
            # safe fallback: proportional velocity around target feed-forward
            u = vt + np.array([e_n, e_e]) * 0.5
            u = np.clip(u, -self.vmax, self.vmax)
            self.last_status = "fallback"
        else:
            u = np.asarray(res.x[:2], dtype=float)
            u = np.clip(u, -self.vmax, self.vmax)
            self.last_status = status
            self.last_obj = float(res.info.obj_val)
        self.last_u = u.copy()
        self.last_solve_ms = (time.perf_counter() - t0) * 1000.0
        return float(u[0]), float(u[1]), self.last_solve_ms, self.last_status
