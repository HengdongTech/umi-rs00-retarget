"""只验证离线数据边界和已知固定章节。"""
import unittest
import numpy as np
from umi_replay.kinematics.fixed_base import require_fixed, CHAPTERS


class FixedBaseTests(unittest.TestCase):
    def test_reject_motion(self):
        q = np.zeros((3,17))
        for bad in (dict(virtual_base=True),dict(base_xy_m=[[0,0],[1e-12,0],[0,0]]),
                    dict(base_yaw_rad=np.nan),dict(wheel_cmd=[0,1]),dict(base_twist=[1])):
            with self.subTest(data=bad), self.assertRaises(ValueError):
                require_fixed(dict(q_si=q,**bad))
        for bad in (np.zeros((3,19)), np.full((3,17),np.nan),np.zeros((0,17))):
            with self.assertRaises(ValueError):
                require_fixed(dict(q_si=bad))

    def test_fixed_data(self):
        q = np.zeros((3,17))
        q[1,2] = .2
        np.testing.assert_array_equal(require_fixed(dict(q_si=q,base_xy_m=np.zeros((3,2)))),q)

    def test_retired_entry(self):
        from umi_replay.kinematics import virtual_base
        with self.assertRaises(ValueError):
            virtual_base.solve()

    def test_chapters(self):
        from umi_replay.visualization import full_replay
        for ep in (136,306):
            with self.assertRaises(ValueError):
                full_replay.load(ep)
        self.assertEqual(sum(len(require_fixed(full_replay.load(i))) for i in CHAPTERS),1965)
