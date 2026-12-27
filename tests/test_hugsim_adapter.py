"""CPU regression checks for HUGSIM's observation and action conventions."""

import unittest

import numpy as np

from navsim.agents.drivetto_hugsim.hugsim_adapter import CAMERAS, History, simulator_plan
from navsim.agents.drivetto_hugsim.navigation_command import encode_command


def sample(step):
    image = np.zeros((12, 20, 3), dtype=np.uint8)
    calibration = {
        "intrinsic": {"W": 20, "H": 12, "fovx": 1.0, "fovy": 1.0, "cx": 10.0, "cy": 6.0},
        "l2c": np.eye(4),
    }
    observation = {"rgb": {name: image for name, _ in CAMERAS}}
    info = {
        "cam_params": {name: calibration for name, _ in CAMERAS},
        "timestamp": step * 0.25,
        "ego_pos": [0.0, 0.0, step * 0.25],
        "ego_rot": [0.0, 0.0, 0.0],
        "ego_steer": 0.0,
        "ego_velo": 1.0,
        "accelerate": 0.0,
        "command": step % 3,
    }
    return observation, info


class HugsimAdapterTest(unittest.TestCase):
    def test_observed_command(self):
        for index, expected in enumerate([2, 0, 1]):
            np.testing.assert_array_equal(encode_command(index), np.eye(4)[expected])
        for invalid in (True, -1, 3, 1.1):
            with self.assertRaises(ValueError):
                encode_command(invalid)

    def test_causal_history(self):
        history = History("episode")
        history.build(*sample(0))
        self.assertEqual(history.padding, 3)
        for step in range(1, 7):
            current = history.build(*sample(step))
        self.assertEqual(history.padding, 0)
        self.assertEqual(history.sampled_times, [0.0, 0.5, 1.0, 1.5])
        self.assertEqual(history.sampled_commands, [0, 2, 1, 0])
        np.testing.assert_allclose(current.ego_statuses[-1].ego_pose, np.zeros(3))
        np.testing.assert_allclose(current.ego_statuses[0].ego_pose, [-1.5, 0.0, 0.0])
        self.assertEqual(current.cameras[-1].cam_f0.image.shape, (12, 20, 3))
        with self.assertRaises(ValueError):
            history.build(*sample(6))

    def test_waypoint_axes(self):
        trajectory = np.tile(np.array([1.0, -2.0, 0.25]), (8, 1))
        plan = simulator_plan(trajectory)
        np.testing.assert_array_equal(plan, np.tile([2.0, 1.0], (8, 1)))
        self.assertEqual(trajectory[0, 1], -2.0)


if __name__ == "__main__":
    unittest.main()
