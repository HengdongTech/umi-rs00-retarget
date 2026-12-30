import unittest

import numpy as np

from mirrored_v1 import corrected_poses


class TestAxes(unittest.TestCase):
    def test_from_umi_basis(self):
        x, y, z = np.eye(3)
        legacy = np.column_stack((y, z, x))
        expected = np.stack((np.column_stack((z, -y, x)), np.column_stack((-z, y, x))))
        poses = np.tile(np.eye(4), (2, 2, 1, 1))
        world = np.stack((np.eye(3), np.column_stack((z, x, y))))[:, None]
        poses[..., :3, :3] = world @ legacy
        poses[..., :3, 3] = np.arange(12).reshape(2, 2, 3)
        before = poses.copy()
        result = corrected_poses(poses)
        np.testing.assert_array_equal(poses, before)
        np.testing.assert_array_equal(result[..., :3, :3], world @ expected)
        np.testing.assert_array_equal(result[..., 2:], poses[..., 2:])
        np.testing.assert_array_equal(result[..., 3, :], poses[..., 3, :])
        np.testing.assert_allclose(np.linalg.det(result[..., :3, :3]), 1)

    def test_invalid_input(self):
        for poses in (np.zeros((2, 4, 4)), np.full((1, 2, 4, 4), np.nan)):
            with self.assertRaises(ValueError):
                corrected_poses(poses)


if __name__ == '__main__':
    unittest.main()
