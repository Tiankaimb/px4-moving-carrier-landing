"""CPU-only unit tests for the MPCC controller and target-velocity estimator."""
import sys
import unittest
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
from pv.mpcc import MPCCController, TargetVelocityEstimator


class TestMPCC(unittest.TestCase):
    def test_control_direction_and_bounds(self):
        m = MPCCController()
        # target is north-east ahead; drone velocity is east; command must accelerate north/east
        un, ue, ms, status = m.solve(2.0, 1.5, 0.0, 1.1, 0.0, 0.25)
        self.assertEqual(status, "solved")
        self.assertGreater(un, 0.2)
        self.assertGreater(ue, 0.0)
        self.assertLessEqual(abs(un), m.vmax + 1e-6)
        self.assertLessEqual(abs(ue), m.vmax + 1e-6)
        self.assertGreater(ms, 0.0)

    def test_closed_loop_kinematic_convergence(self):
        m = MPCCController()
        e = np.array([2.5, 1.8]); v = np.array([0.0, 1.1]); vt = np.array([0.0, 0.25])
        uprev = np.zeros(2); dt = 0.1; a = np.exp(-dt / m.tau_v)
        errs = []
        for _ in range(40):
            un, ue, _, status = m.solve(e[0], e[1], v[0], v[1], vt[0], vt[1], uprev)
            self.assertEqual(status, "solved")
            u = np.array([un, ue]); uprev = u
            v = a * v + (1 - a) * u
            e = e + dt * (vt - v)
            errs.append(float(np.linalg.norm(e)))
        self.assertLess(errs[-1], 0.05)
        # after first converging below 0.1 m the error should stay small (no sustained oscillation)
        arr = np.asarray(errs)
        settle_idx = int(np.argmax(arr < 0.1))
        self.assertLess(settle_idx, 35)
        self.assertLess(float(arr[settle_idx:].max()), 0.15)

    def test_contouring_weight_prioritises_lateral_error(self):
        # With error purely lateral vs purely along-track, the lateral (contouring)
        # component should produce a stronger correction since q_contour > q_lag.
        m = MPCCController()
        ul_n, _, _, _ = m.solve(0.2, 0.0, 0.0, 0.25, 0.0, 0.25)
        ul_e, _, _, _ = m.solve(0.0, 0.2, 0.0, 0.25, 0.0, 0.25)
        self.assertGreater(abs(ul_n), abs(ul_e - 0.25))


class TestTargetVelocityEstimator(unittest.TestCase):
    def test_linear_regression_recovers_straight_line_velocity(self):
        est = TargetVelocityEstimator(window_s=0.9, min_span_s=0.35, alpha=1.0, freeze_height=1.0)
        # target in NED: north=0, east=0.25 m/s; drone stationary at (0,0); vision offset = target-drone
        v = np.zeros(2)
        for k in range(8):
            t = 0.1 * k
            v = est.update(t, 0.0, 0.0, 0.0, 0.25 * t, 4.0)
        self.assertTrue(est.valid)
        self.assertAlmostEqual(v[0], 0.0, places=2)
        self.assertAlmostEqual(v[1], 0.25, places=2)

    def test_frozen_below_height(self):
        est = TargetVelocityEstimator(freeze_height=2.5)
        est.update(0.0, 0, 0, 0, 0, 4.0)
        est.update(0.4, 0, 0, 0, 0, 4.0)
        v_before = est.v.copy()
        est.update(0.5, 0, 9, 0, 9, 1.0)  # should be ignored below freeze height
        np.testing.assert_allclose(est.v, v_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
