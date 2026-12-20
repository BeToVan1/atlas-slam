import unittest
import numpy as np
from motion import classify, experiment

class MotionTests(unittest.TestCase):
    def test_blank_wall_and_missing_data(self):
        frames = np.full((3,3072),2.)
        self.assertEqual(classify(frames,0),['uncertain']*2)
        frames[1] = np.nan
        self.assertEqual(classify(frames,0),['invalid']*2)

    def test_uniform_corridor(self):
        # Parallel side walls, ceiling and floor. Ignore returns beyond 6 m.
        v,u = np.indices((48,64))
        lateral = 60/np.maximum(abs(u-32),.001)
        vertical = 54/np.maximum(abs(v-24),.001)
        depth = np.minimum(lateral,vertical)
        depth[depth>6] = 0
        self.assertEqual(classify(np.stack([depth]*3),0),['uncertain']*2)

    def test_stop_then_resume(self):
        for sigma in (0,.02):
            states,base,path,truth = experiment(sigma)
            self.assertEqual(states[18:23],['candidate']+['likely_still']*4)
            self.assertEqual(states[:18]+states[23:],['moving']*35)
            self.assertLess(np.linalg.norm(path[23,:2]-path[18,:2]),.01)
            self.assertGreater(np.linalg.norm(path[24,:2]-path[23,:2]),.1)
