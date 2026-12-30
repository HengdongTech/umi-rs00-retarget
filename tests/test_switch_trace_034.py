"""In-memory tests for the bounded 034 mode-switch log. No SDK connection."""
import copy
import json
import unittest
import weakref

import numpy as np

from umi_replay.control import controller
from umi_replay.control.control_034 import GROUPS, DT, SWITCH_TIMEOUT_S, CSP_READY_S, CONFIRM_S
from umi_replay.validation.simulate_034 import frame
from umi_replay.diagnostics.switch_trace_034 import SwitchTrace
from tests.test_control_034 import Drive


def trace():
    return SwitchTrace(len(GROUPS), DT, SWITCH_TIMEOUT_S, CSP_READY_S, CONFIRM_S)


class TestSwitchTrace(unittest.TestCase):
    def test_live_layout_round_trip_without_retaining_containers(self):
        class TrackedList(list):
            pass

        events = trace()
        self.assertEqual(list(events), [])
        rt = controller.motion_feedback(controller.ROBOT_RT())
        rt['frame_serial'] = 0xffffffff
        rt['pdo_state'] = [2, 2, 2]
        rt['body']['state'].update(cur=109, cmd=0, err=110)
        rt['body']['fb_pos'] = [3.4, -9.9]
        rt['body']['fb_vel'] = [-1., .007]
        rt['body']['unused'] = [1., 2., 3., 4.]
        rt['head']['fb_pos'] = [-.10787200927734375, -.02260437048971653]
        rt['lift']['fb_pos'] = [611.6290283203125]
        rt['lift']['unused'] = [5.]
        for i, arm in enumerate(rt['arms']):
            for j, key in enumerate(arm['fb']):
                arm['fb'][key] = TrackedList(i * 100 + j * 10 + k + .001 for k in range(7))
        ref = weakref.ref(rt['arms'][0]['fb']['fb_pos'])
        before = copy.deepcopy(rt)
        events.record(3, False, 26281.020939522, .08460773100159713, rt)
        rt['arms'][0]['fb']['fb_pos'] = [0.] * 7
        rt['body']['state']['err'] = 0
        self.assertIsNone(ref())
        expected = (3, False, 26281.020939522, .08460773100159713, before)
        self.assertEqual(json.dumps(list(events)), json.dumps([expected]))
        self.assertEqual(list(events), [expected])

    def test_simulated_variants(self):
        events = trace()
        q = np.arange(17, dtype=float)
        simple = frame(q, q / 10., 10)
        drive = Drive(q[None], q[None])
        extended = drive.get_rt_dict()
        extended['arms'][0]['fb']['fb_vel'][1] = -.602989197
        expected = [(0, True, 103., .02, simple), (1, True, 104., .04, extended)]
        for args in expected:
            events.record(*args)
        self.assertEqual(list(events), expected)
        self.assertEqual(len(events), 2)

    def test_bound_includes_timeout_and_settling_for_every_group(self):
        events = trace()
        self.assertFalse(events.rows.dtype.hasobject)
        rt = frame(np.zeros(17), np.zeros(17), 0)
        for enabling in (True, False):
            for gid in GROUPS:
                n = int(SWITCH_TIMEOUT_S / DT) + int((CONFIRM_S + enabling * CSP_READY_S) / DT) + 1
                for i in range(n):
                    events.record(gid, enabling, 1., i * DT, rt)
        while len(events) < len(events.rows):
            events.record(4, False, 2., .5, rt)
        with self.assertRaisesRegex(RuntimeError, 'capacity'):
            events.record(4, False, 3., .51, rt)
        self.assertEqual(len(events), len(events.rows))
        self.assertEqual(next(iter(events)), (0, True, 1., 0., rt))


if __name__ == '__main__':
    unittest.main()
