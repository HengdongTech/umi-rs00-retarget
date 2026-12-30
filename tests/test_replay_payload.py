"""验证配置读取和反馈比较，全程不加载硬件 SDK。"""
import unittest
from unittest.mock import patch
import numpy as np

from umi_replay.grippers import replay_payload as payload


class SharedPayloadTests(unittest.TestCase):
    def test_model_and_adapter(self):
        record = payload.bundled_profile()
        self.assertIs(record['installation_calibration_verified'], False)
        model = np.array([record['full_model'][side] for side in ('left_tool','right_tool')])
        applied = payload.default_payload()
        np.testing.assert_array_equal(applied[:, 0], [.965, .965])
        np.testing.assert_array_equal(np.nonzero(model != applied)[1], [5, 8, 5, 8])
        np.testing.assert_array_equal(applied[:, [5, 8]], 0.)
        self.assertLess(applied[0,2], 0)
        self.assertGreater(applied[1,2], 0)
        np.testing.assert_array_equal(payload.reference(payload.PROFILE), applied)

    def test_changed_or_swapped_profile(self):
        for key in ('robot', 'frame', 'left_tool', 'installation_calibration_verified'):
            info = payload.bundled_profile()
            info[key] = info['right_tool'] if key == 'left_tool' else 'changed'
            with self.subTest(key=key), self.assertRaises(ValueError):
                payload.validate_reference(info)
        with patch.object(type(payload.PROFILE), 'read_bytes', return_value=b'{}'):
            with self.assertRaises(ValueError):
                payload.default_payload()

    def test_feedback(self):
        expected = payload.default_payload()
        internal = expected[:, [0,1,2,3,4,7,9]]
        payload.require_payload(expected, expected.astype('float32'), internal.astype('float32'))
        for data in (expected[::-1], expected*0, expected*1.01):
            with self.assertRaises(RuntimeError):
                payload.require_payload(expected, data, internal)
        for feedback in (internal[::-1], internal*0, internal[:, :6]):
            with self.assertRaises(RuntimeError):
                payload.require_payload(expected, expected, feedback)
