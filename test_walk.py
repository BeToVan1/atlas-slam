import unittest
from unittest.mock import patch
import numpy as np
from odometry import BUILD, compose, local_scan, track, evaluate

class WalkTests(unittest.TestCase):
    def test_turn_then_translate(self):
        p = compose([4,0,np.pi/2],[2,3,0])
        np.testing.assert_allclose(p,[7,-2,np.pi/2])

    def test_walk(self):
        depth = np.loadtxt(BUILD/'depth.csv',delimiter=',',usecols=0).reshape(-1,3072)
        scans = [local_scan(frame) for frame in depth]
        with patch('numpy.loadtxt', side_effect=AssertionError("Unexpected file read")):
            path = track(scans, surfaces=True)
        self.assertEqual(path.shape,(36,3))
        _,position,yaw = evaluate(path)
        self.assertLess(position.max(),.04)
        self.assertLess(yaw.max(),.5)

if __name__ == '__main__':
    unittest.main()
