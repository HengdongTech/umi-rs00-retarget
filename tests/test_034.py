"""Tests use local recordings, in-memory packets and fault injection only."""
import unittest

import numpy as np

from umi_replay.control.inspect_034 import stable_payload, verified_commands, guard
from umi_replay.planning.plan_034 import SCALE, DT, VMAX, AMAX, TRACK
from umi_replay.validation.simulate_034 import OfflineBus, pack, rehearse, frame, MOVING, GROUPS, delayed


class Trial034(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cmd, cls.ix, cls.plan = verified_commands()

    def test_target_ticks(self):
        self.assertEqual(len(self.ix), 282)
        self.assertTrue(np.all(np.diff(self.ix) > 0))
        np.testing.assert_array_equal(self.cmd[self.ix], self.plan['q_si']*SCALE)
        self.assertEqual(self.plan['recorded_opening_lr'].shape, (282, 2))
        np.testing.assert_array_equal(self.cmd[-1], self.cmd[self.ix[-1]])
        self.assertFalse(self.cmd.flags.writeable)

    def test_wire_limits(self):
        wire = self.cmd.astype(np.float32).astype(float)
        self.assertTrue(np.all(abs(np.diff(wire, axis=0))/DT <= VMAX))
        self.assertTrue(np.all(abs(np.diff(wire, 2, axis=0))/DT**2 <= AMAX))
        lag = delayed(wire, np.full(17, 150.))
        self.assertTrue(np.all(abs(lag[1:]-self.cmd[:-1]) < TRACK))

    def test_channel_layout(self):
        self.assertEqual(GROUPS, (0,1,3,4))
        packet = pack(np.arange(17, dtype=float))
        self.assertEqual(packet, (list(range(3,10)), list(range(10,17)),
                                  [1,2,0,0,0,0], [0,0]))
        bus = OfflineBus(1)
        bus.collect(packet)
        np.testing.assert_equal(bus.frames[0], np.arange(17))

    def test_invalid_padding(self):
        packet = pack(self.cmd[0])
        packet[2][2] = 1.
        with self.assertRaisesRegex(ValueError, 'unused'):
            OfflineBus(1).collect(packet)

    def test_controlled_stop_on_partial_tick(self):
        for group in GROUPS:
            with self.subTest(group=group):
                bus = OfflineBus(30, reject=(10, group))
                with self.assertRaisesRegex(RuntimeError, 'Synthetic rejection'):
                    rehearse(bus, self.cmd[:30], self.cmd[:30])
                self.assertEqual(bus.count, 10)
                self.assertEqual(bus.stop_mask, 0x1B)

    def test_tracking_stop(self):
        for j in (0, 1, 2, 3, 16):
            bus = OfflineBus(30)
            bad = self.cmd[:30].copy()
            bad[:,j] += TRACK[j]+.001
            with self.assertRaisesRegex(RuntimeError, 'Tracking error'):
                rehearse(bus, self.cmd[:30], bad)
            self.assertEqual(bus.count, 0)
            self.assertEqual(bus.stop_mask, 0x1B)

    def test_speed_and_drive_faults(self):
        target = self.cmd[0]
        for component in ('lift','body','head'):
            f = frame(target, np.zeros(17), 0)
            f[component]['state']['err'] = 110
            with self.assertRaisesRegex(RuntimeError, '110'):
                guard(f, MOVING, target, TRACK)
        f = frame(target, np.zeros(17), 0)
        f['body']['fb_vel'][1] = np.nan
        with self.assertRaisesRegex(RuntimeError, 'feedback'):
            guard(f, MOVING, target, TRACK)
        moving = np.tile(target, (30,1))
        moving[:,0] += np.minimum(np.arange(30)*.21,1.2)
        bus = OfflineBus(30)
        with self.assertRaisesRegex(RuntimeError, 'Lift overspeed'):
            rehearse(bus, self.cmd[:30], moving)
        self.assertEqual(bus.count, 5)
        self.assertEqual(bus.stop_mask, 0x1B)

    def test_tool_feedback_gate(self):
        zero = np.zeros((2,10))
        self.assertFalse(stable_payload(zero, zero))
        one = zero.copy()
        one[0,0] = .965
        self.assertFalse(stable_payload(one, one))
        two = one.copy()
        two[1,0] = .965
        self.assertFalse(stable_payload(two, one))
        self.assertFalse(stable_payload(two[:,:8], two[:,:8]))
        two[0,3] = np.inf
        self.assertFalse(stable_payload(two, two))

    def test_offline_hold(self):
        hold = self.cmd[-60:]
        bus = OfflineBus(60)
        peak = rehearse(bus, hold, hold)
        np.testing.assert_equal(peak, 0.)
        self.assertEqual(bus.count, 60)
        self.assertEqual(bus.stop_mask, 0)


if __name__ == '__main__':
    unittest.main()
