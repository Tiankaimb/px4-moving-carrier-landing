import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

from pv.drl_policy import (
    ACT_DIM, ACTION_SCALE, OBS_DIM, OBS_NAMES, VisualVelocityTracker, action_to_velocity,
    make_obs, obs_from_measurement, velocity_to_action,
)


class TestDRLContract(unittest.TestCase):
    def test_obs_dim(self):
        self.assertEqual(OBS_DIM, 19)
        self.assertEqual(len(OBS_NAMES), OBS_DIM)
        self.assertEqual(ACT_DIM, 3)
        vis = {"du": 0.1, "dv": -0.2, "w_norm": 0.15, "h_norm": 0.2, "e_n": 0.8, "e_e": -0.4,
               "edot_n": 0.1, "edot_e": -0.9, "vt_n_est": 0.0, "vt_e_est": 0.25}
        obs = make_obs(vis, 4.1, 4.1, 0.0, 1.1, 0.0, np.zeros(3), 0.05)
        self.assertEqual(obs.shape, (OBS_DIM,))
        self.assertTrue(np.all(np.isfinite(obs)))

    def test_obs_from_measurement_consistent(self):
        o1 = obs_from_measurement(159.5, 119.5, 48.0, 48.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25,
                                  4.1, 4.1, 0.0, 0.25, 0.0, np.zeros(3), 0.05)
        vis = {"du": 0.0, "dv": 0.0, "w_norm": 48.0 / 320.0, "h_norm": 48.0 / 240.0, "e_n": 0.0, "e_e": 0.0,
               "edot_n": 0.0, "edot_e": 0.0, "vt_n_est": 0.0, "vt_e_est": 0.25}
        o2 = make_obs(vis, 4.1, 4.1, 0.0, 0.25, 0.0, np.zeros(3), 0.05)
        np.testing.assert_allclose(o1, o2, atol=1e-6)

    def test_action_roundtrip_and_clipping(self):
        v = np.array([0.25, -0.10, 0.22])
        a = velocity_to_action(v)
        np.testing.assert_allclose(action_to_velocity(a), v, atol=1e-6)
        a2 = np.array([1.5, 1.5, 3.0])
        v2 = action_to_velocity(a2)
        self.assertLessEqual(float(np.linalg.norm(v2[:2])), 1.35 + 1e-5)
        self.assertAlmostEqual(float(v2[2]), 0.5, places=6)

    def test_visual_velocity_tracker_constant(self):
        tr = VisualVelocityTracker()
        tr.update(0.0, 2.0, 1.0)
        for k in range(1, 15):
            t = 0.1 * k
            # relative velocity e_dot = vt - v = (0, 0.25 - 1.0) = (0, -0.75)
            ed = tr.update(t, 2.0, 1.0 - 0.75 * t)
        self.assertTrue(tr.valid)
        self.assertAlmostEqual(float(ed[0]), 0.0, places=2)
        self.assertAlmostEqual(float(ed[1]), -0.75, delta=0.12)


class TestDRLSim(unittest.TestCase):
    def test_teacher_reaches_terminal(self):
        from pv.drl_env import VisualServoEnv
        env = VisualServoEnv(seed=123, randomize=True)
        obs = env.reset(seed=123)
        done = False
        info = {}
        for _ in range(450):
            obs, r, done, info = env.step(env.teacher_action(obs))
            if done:
                break
        self.assertTrue(done)
        self.assertEqual(info.get("outcome"), "reached_terminal")
        self.assertLess(info.get("final_err", 99.0), 0.22)
        self.assertLess(env.h, 2.07)

    def test_actor_loads_and_outputs_3d_action(self):
        import torch
        from pv.drl_policy import load_actor, act_deterministic_np
        model = PROJ / "models" / "drl_sac_actor.pt"
        if not model.exists():
            self.skipTest("trained DRL actor not present")
        actor, meta = load_actor(model)
        self.assertEqual(meta.get("stage"), "sac_finetuned")
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        a = act_deterministic_np(actor, obs)
        self.assertEqual(a.shape, (3,))
        self.assertTrue(np.all(np.isfinite(a)))
        self.assertTrue(np.all(np.abs(a) <= 1.0 + 1e-5))


if __name__ == "__main__":
    unittest.main()
