import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from benchmark_refinement import compare
from room_scan import BIN
from test_refine import record_cylinder


class BenchmarkTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node") and (BIN / "atlas_room.exe").exists(),
                         "Requires Node.js and atlas_room")
    def test_isolated_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            record_cylinder(source, 16)
            scan = source / "refined.room"
            (source / "depth.room").rename(scan)
            original = scan.read_bytes()
            (source / "alignment.json").write_text(json.dumps({"scans": [{"start": 0}, {"start": 8}]}))

            # Hold the synthetic poses fixed. Exercise the real mesh, texture and scoring pipeline.
            with patch("benchmark_refinement.cross_matches") as matches, \
                    patch("benchmark_refinement.refine_poses") as solver:
                solver.side_effect = lambda poses, *args, **kw: (poses.copy(), {"limit": kw["max_evaluations"]})
                result = compare(source, source / "output", views=6)
                matches.assert_called_once()
                self.assertEqual(solver.call_count, 3)
                # Call histories retain a Windows memory map of the temporary scan.
                matches.reset_mock()
                solver.reset_mock()
            self.assertEqual(scan.read_bytes(), original)
            self.assertEqual(len(result["texture_views"]), 6)
            self.assertTrue(set(result["texture_views"]).issubset(result["groups"]["build"]))
            trials = result["trials"]
            self.assertEqual(set(trials), {"25eval_2cm", "25eval_1cm", "100eval_2cm", "250eval_2cm"})
            self.assertGreater(trials["25eval_1cm"]["triangles"], trials["25eval_2cm"]["triangles"])
            for name, trial in trials.items():
                self.assertEqual(trial["solver"]["limit"], int(name.split("eval")[0]))
                self.assertEqual(set(trial["check"]["views"]), {4, 12})
                self.assertEqual(set(trial["select"]["views"]), {0, 8})
