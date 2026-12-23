"""Deterministic assertions over the educational examples, not physics tests."""
import unittest
import numpy as np
from examples import rgbd_geometry, kick_alignment, keeper_window, imu_gravity_estimator, planner_evaluation


class ExampleTests(unittest.TestCase):
    def test_rgbd(self):
        points = rgbd_geometry.demo()
        self.assertEqual(points.shape, (2, 3))
        np.testing.assert_allclose(points.mean(axis=0), [2, 0, .13])

    def test_invalid_depth(self):
        points = rgbd_geometry.backproject([(0, 0), (1, 1)], [float("nan"), -1],
                                           rgbd_geometry.Intrinsics(1, 1, 0, 0))
        self.assertEqual(points.shape, (0, 3))

    def test_alignment_and_edge(self):
        self.assertEqual(kick_alignment.demo(), (True, False))

    def test_no_ball_observations(self):
        with self.assertRaises(ValueError):
            kick_alignment.estimate_ball([], .1)

    def test_keeper(self):
        period, score = keeper_window.demo()
        self.assertAlmostEqual(period, 3.4, delta=.04)
        self.assertEqual(score, 1.)

    def test_gravity(self):
        self.assertAlmostEqual(imu_gravity_estimator.demo(), 20., delta=.1)

    def test_gravity_rejects_high_accel_correction(self):
        result = imu_gravity_estimator.update_gravity([0,0,-1], [0,0,0], [20,0,0], .01)
        np.testing.assert_allclose(result, [0,0,-1])

    def test_planner_retry(self):
        plan, attempts = planner_evaluation.demo()
        self.assertEqual(attempts, 2)
        self.assertEqual(plan[-1], {"task": "soccer"})

    def test_planner_exhausted(self):
        with self.assertRaises(ValueError):
            planner_evaluation.request_plan(lambda _: '{"steps":[]}', ["soccer"], None, 2)


if __name__ == "__main__":
    unittest.main()
