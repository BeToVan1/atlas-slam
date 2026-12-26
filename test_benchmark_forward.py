import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark_forward as bench


class ForwardTests(unittest.TestCase):
    def test_holds_ignore_motion_rejections_and_outliers(self):
        rows = [dict(seconds=t, fixed_ok=ok, fixed_x_m=0, fixed_y_m=0, fixed_z_m=z)
                for t, z, ok in [(4, .1, "1"), (4.1, .1, "1"), (4.2, .9, "1"),
                                 (5, .8, "1"), (11, .6, "1"), (12, .4, "1"),
                                 (13, .4, "1"), (13.1, .2, "0"), (13.2, .4, "1")]]
        self.assertEqual(bench.travel(rows, "fixed"), (0, 0, 30))
        self.assertIsNone(bench.travel(rows[:-1], "fixed"))

    def test_direction_and_lateral_error(self):
        self.assertEqual(bench.errors((3, 4, 30), 30), (0, 0, 5))
        self.assertEqual(bench.errors((0, 0, -30), 30), (60, 200, 60))
        self.assertEqual(bench.errors((0, 0, 27), 30), (3, 10, 3))

    @patch("benchmark_forward.time.sleep")
    def test_select_new_filtered_result(self, sleep):
        with tempfile.TemporaryDirectory() as folder, patch.object(bench, "ROOT", Path(folder)):
            recordings = bench.ROOT / "recordings"
            recordings.mkdir()
            new = recordings / "compare_1_forward_speckle_sp3_coverage30.csv"
            with patch.object(bench.subprocess, "run", side_effect=lambda *a, **kw: new.touch()):
                self.assertEqual(bench.capture("speckle"), new)
