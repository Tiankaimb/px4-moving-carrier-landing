"""Regression test on saved tilt-calibration flight: stamped-pose geometry + latency
compensation should give sub-0.12 m 2D mean error under ~10 deg roll/pitch excitation."""
import csv
import math
import unittest
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
CSV = PROJ / "results" / "tilt_probe" / "tilt_probe.csv"


def quat_to_rot(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class TestTiltGeometry(unittest.TestCase):
    def test_saved_tilt_probe_accuracy(self):
        self.assertTrue(CSV.exists(), "tilt_probe.csv missing")
        errs = []
        with open(CSV, newline="") as f:
            for r in csv.DictReader(f):
                if not r.get("u") or not r.get("e_n_comp"):
                    continue
                if int(r["bbox_x"]) <= 2 or int(r["bbox_y"]) <= 2:
                    continue
                en, ee = float(r["e_n_comp"]), float(r["e_e_comp"])
                gn, ge = float(r["gt_en"]), float(r["gt_ee"])
                errs.append(math.hypot(en - gn, ee - ge))
        self.assertGreater(len(errs), 80)
        arr = np.asarray(errs)
        self.assertLess(float(arr.mean()), 0.12)
        self.assertLess(float(np.quantile(arr, 0.95)), 0.25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
