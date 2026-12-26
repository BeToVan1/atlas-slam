import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark_stationary as bench


class StationaryBenchmarkTests(unittest.TestCase):
    def test_peak_ignores_rejected_poses(self):
        rows = [{"fixed_ok": ok, "fixed_distance_m": d} for ok, d in
                [("1", "0"), ("1", ".1"), ("0", "1"), ("1", "0")]]
        self.assertEqual(bench.displacement(rows, "fixed"), (3, 0, 10))
        self.assertEqual(bench.displacement(rows[:-1], "fixed"), (2, None, 10))
        self.assertEqual(bench.displacement(rows[2:3], "fixed"), (0, None, None))

    def test_run_selects_new_trial_only(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(bench, "ROOT", Path(folder)):
            recordings = bench.ROOT / "recordings"
            recordings.mkdir()
            (recordings / "compare_1_stationary_off_sp3_coverage30.csv").touch()
            new = recordings / "compare_2_stationary_off_sp3_coverage30.csv"
            with patch.object(bench.subprocess, "run", side_effect=lambda *a, **kw: new.touch()):
                self.assertEqual(bench.run("off"), new)
                with self.assertRaises(RuntimeError):
                    bench.run("off")
