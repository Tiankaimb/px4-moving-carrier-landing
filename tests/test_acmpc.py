import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
from pv.acmpc import (
    ACMPCPolicy, ACTOR_OBS_DIM, CostMap, DiffMPC, ValueCritic, build_actor_obs,
    load_acmpc, MPC_N, U_MIN, U_MAX,
)
from pv.drl_env import VisualServoEnv
from pv.drl_policy import action_to_velocity


class TestACMPCComponents(unittest.TestCase):
    def test_cost_map_shapes_and_bounds(self):
        torch.manual_seed(0)
        cm = CostMap()
        o = torch.randn(4, ACTOR_OBS_DIM)
        c = cm(o)
        self.assertEqual(c["Q"].shape, (4, MPC_N, 6))
        self.assertEqual(c["R"].shape, (4, MPC_N, 3))
        self.assertEqual(c["P"].shape, (4, 6))
        self.assertEqual(c["p"].shape, (4, MPC_N, 6))
        self.assertEqual(c["r"].shape, (4, MPC_N, 3))
        self.assertTrue(torch.all(c["Q"] >= 0.05 - 1e-5) and torch.all(c["Q"] <= 20 + 1e-5))
        self.assertTrue(torch.all(c["R"] >= 0.05 - 1e-5) and torch.all(c["R"] <= 20 + 1e-5))
        self.assertTrue(torch.all(c["P"] >= 0.1 - 1e-5) and torch.all(c["P"] <= 60 + 1e-5))
        self.assertTrue(torch.all(c["p"].abs() <= 1.5 + 1e-5))

    def test_diffmpc_respects_input_constraints(self):
        pol = ACMPCPolicy()
        o = torch.randn(3, ACTOR_OBS_DIM) * 0.5
        with torch.no_grad():
            sol = pol(o, deterministic=True, iters=20)
        u0 = sol["u0"].numpy()
        self.assertTrue(np.all(u0 >= U_MIN - 1e-4) and np.all(u0 <= U_MAX + 1e-4))
        self.assertTrue(np.all(np.isfinite(u0)))
        self.assertEqual(sol["x_pred"].shape, (3, MPC_N + 1, 6))
        self.assertEqual(sol["U"].shape, (3, MPC_N, 3))

    def test_gradient_flows_from_mpc_to_cost_map(self):
        torch.manual_seed(1)
        pol = ACMPCPolicy()
        o = torch.randn(2, ACTOR_OBS_DIM) * 0.3
        sol = pol(o, deterministic=True, iters=8)
        loss = (sol["a_mean"] ** 2).sum() + sol["x_pred"][:, -1, :2].pow(2).sum()
        loss.backward()
        g = pol.cost_map.out.weight.grad
        self.assertIsNotNone(g)
        self.assertGreater(float(g.abs().sum().item()), 0.0)
        self.assertIsNotNone(pol.cost_map.out.bias.grad)

    def test_nominal_policy_reaches_terminal_in_env(self):
        ck = PROJ / "models" / "acmpc_nominal.pt"
        if not ck.exists():
            self.skipTest("acmpc_nominal.pt not present")
        pol, critic, meta = load_acmpc(ck)
        env = VisualServoEnv(seed=1, randomize=True)
        obs = env.reset(seed=321); done = False; vt = None; info = {}
        for _ in range(420):
            raw = np.array([obs[8], obs[9]], dtype=np.float32)
            lo = np.array([-0.25, 0.02], dtype=np.float32); hi = np.array([0.30, 0.48], dtype=np.float32)
            vt = np.clip(raw, lo, hi) if vt is None else np.clip(0.8 * vt + 0.2 * raw, lo, hi)
            o19 = obs.copy(); o19[8:10] = vt
            o21 = build_actor_obs(o19, env.h_des, env.descending)
            with torch.no_grad():
                sol = pol(torch.from_numpy(o21).unsqueeze(0), deterministic=True, iters=30)
            a = np.clip(sol["a_raw"][0].numpy(), -1, 1)
            obs, r, done, info = env.step(a)
            if done:
                break
        self.assertTrue(done)
        self.assertEqual(info.get("outcome"), "reached_terminal")
        self.assertLess(info.get("final_err", 99.0), 0.22)

    def test_trained_actor_loads_and_marks_ppo(self):
        ck = PROJ / "models" / "acmpc_policy.pt"
        if not ck.exists():
            self.skipTest("acmpc_policy.pt not present")
        pol, critic, meta = load_acmpc(ck)
        self.assertEqual(meta.get("config", {}).get("stage"), "acmpc_ppo_mpve")
        self.assertGreater(int(meta.get("config", {}).get("best_iter", 0)), 0)
        self.assertIsNotNone(critic)
        o = torch.zeros(1, ACTOR_OBS_DIM)
        with torch.no_grad():
            sol = pol(o, deterministic=True, iters=20)
        self.assertEqual(sol["a_raw"].shape, (1, 3))
        self.assertTrue(torch.all(torch.isfinite(sol["a_raw"])))


if __name__ == "__main__":
    unittest.main()
