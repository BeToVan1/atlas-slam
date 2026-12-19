import unittest
import numpy as np
from register import experiment, place, register

class RegistrationTests(unittest.TestCase):
    def test_known_transform(self):
        local = np.random.default_rng(42).uniform(-1,1,(200,3))
        pose = [.08,-.03,.07]
        ref = place(local,pose)
        result = register(ref,local,[0,0,0])
        np.testing.assert_allclose(result[-1][:3],pose,atol=1e-7)

    def test_no_overlap(self):
        points = np.zeros((100,3))
        with self.assertRaises(ValueError):
            register(points,points,[10,0,0])

    def test_two_views(self):
        _,_,history,truth = experiment()
        self.assertLess(np.linalg.norm(history[-1][:2]-truth[:2]),.02)
        self.assertLess(abs(history[-1][2]-truth[2]),np.deg2rad(1))
        self.assertLess(history[-1][3],history[0][3])

if __name__ == '__main__':
    unittest.main()
