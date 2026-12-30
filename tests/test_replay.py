"""Run with python3 -m unittest. No controller or motors required."""
import contextlib
import io
import time
import unittest
from unittest.mock import patch

import numpy as np

from umi_replay.control import controller as ctrl
from umi_replay.control.replay import interpolate, load_targets, SPEED, APPROACH_S, PERIOD, HOLD_S

LEAD = round(APPROACH_S / PERIOD)
ENTRY = round((APPROACH_S + HOLD_S) / PERIOD)
RUN_S = 262 / 30 / SPEED
from umi_replay.control.skye import LIFT, offline, solve


class Clock:
    time_ns = staticmethod(time.time_ns)

    def __init__(self):
        self.now = 0.

    def monotonic(self):
        self.now += .0001  # Simulate clock progression during the last 2 ms.
        return self.now

    def sleep(self, duration):
        self.now += duration


class SimulatedRobot:
    def __init__(self, start):
        self.q = start.copy()
        self.modes = [0, 0]
        self.serial = 0
        self.commands = []
        self.stop_mask = 0
        self.stale = False
        self.reject = None
        self.payload = ctrl.default_payload()
        self.diag = [0]*4

    def get_sg_dict(self):
        return dict(frame_serial=self.serial, arms=[dict(set=dict(tool_dyna=row.tolist()))
                                                   for row in self.payload])

    def system_set_user_fbk_type(self, channel, code):
        self.diag[channel] = code
        return 0

    def switch_to_position_mode(self, arm, timeout, vel, acc):
        self.modes[arm] = 1
        return 0

    def switch_to_idle(self, arm, timeout):
        self.modes[arm] = 0
        return 0

    def check_link_state(self):
        return 1

    def get_servo_error_codes(self, arm):
        return 0, '\n'.join(f'J{i}: 0x0000 - No error' for i in range(1, 8))

    def get_rt_dict(self):
        def state(mode):
            return dict(err=0, cur=mode, cmd=mode)
        if not self.stale:
            self.serial += 1
        return dict(system_user_fbk=dict(types=self.diag.copy(), chn=[
                        self.payload[int(c == 202), [0,1,2,3,4,7,9]].tolist() + [0] for c in self.diag]),
                    frame_serial=self.serial, pdo_state=[2, 2, 2],
                    arms=[dict(state=state(mode), fb=dict(fb_pos=q.tolist(), fb_vel=[0]*7,
                                                          cmd_pos=q.tolist(), input_pos=q.tolist()))
                          for mode, q in zip(self.modes, self.q)],
                    body=dict(state=state(0), fb_pos=[0, 0]),
                    head=dict(state=state(0), fb_pos=[0, 0]),
                    lift=dict(state=state(0), fb_pos=[LIFT]))

    def runtime_set_joint_pos_cmd(self, arm, q):
        if self.reject == arm:
            return -1
        self.commands.append((arm, q))
        self.q[arm] = q
        return 0

    def emergency_stop(self, mask):
        self.stop_mask = mask
        return mask


class TestArmModelGate(unittest.TestCase):
    def test_old_arm_plans_rejected_before_connection(self):
        with patch.object(ctrl, 'GentoRobot') as sdk, patch.object(ctrl, 'check_ports') as ports:
            for operation in ('HOME', 'REPLAY 000'):
                with self.subTest(operation=operation), self.assertRaisesRegex(RuntimeError, 'RS00'):
                    ctrl.connected_run(None, True, None, None, None, None,
                                       operation=operation, expected=ctrl.default_payload())
            ports.assert_not_called()
            sdk.assert_not_called()

    def test_direct_arm_stream_rejects_new_model_without_stop_request(self):
        commands = np.zeros((1, 2, 7))
        robot = SimulatedRobot(commands[0])
        with self.assertRaisesRegex(RuntimeError, 'RS00'):
            ctrl.stream(robot, [0.], commands)
        self.assertEqual((robot.modes, robot.commands, robot.stop_mask), ([0, 0], [], 0))


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t, p, opening = load_targets()
        robot = offline()
        try:
            cls.joints = solve(robot, p)
        finally:
            robot.cleanup()
        cls.ticks, cls.commands, _ = interpolate(t, cls.joints)
        cls.opening = opening

    def setUp(self):
        self.robot = SimulatedRobot(self.joints[0])
        self.clock = Clock()
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(ctrl, 'time', self.clock))
        self.request_rt = self.stack.enter_context(patch.object(ctrl, 'request_realtime'))
        self.stack.enter_context(patch.object(ctrl, 'verify_realtime'))
        self.stack.enter_context(patch.object(ctrl, 'check_ports'))
        self.stack.enter_context(patch.object(ctrl, 'operator_stop', return_value=False))
        self.stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def simulate_stream(self, robot, ticks, commands, trace=None):
        self.assertIsInstance(robot, SimulatedRobot)
        with patch.object(ctrl, 'require_rs00_plan'):
            ctrl.stream(robot, ticks, commands, trace)

    def test_lag_estimate(self):
        from umi_replay.diagnostics.analyze_trace import lag_ms
        t = np.arange(1000) * .01
        q = np.sin(t) * 3
        y = np.interp(t - .094, t, q)
        best, raw, aligned = lag_ms(t, q, t, y)
        self.assertEqual(best, 94)
        self.assertLess(aligned, raw * .001)
        self.assertTrue(np.isnan(lag_ms(t, q, t, y * .01)[0]))

    def test_home_entry(self):
        from umi_replay.control import replay
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp, patch.object(replay, 'OUTPUT', Path(tmp)), \
                patch.object(replay, 'check_model'):
            _, joints, ticks, commands = replay.prepare(from_home=True)
            with np.load(Path(tmp) / 'ep_000_from_home_slow.npz') as d:
                np.testing.assert_array_equal(d['recorded_opening_lr'], self.opening)
        np.testing.assert_allclose(commands[0], replay.home_angles())
        np.testing.assert_allclose(commands[ENTRY], joints[0])
        self.assertTrue(np.all(np.diff(ticks) > 0))
        with self.assertRaisesRegex(RuntimeError, 'Joint error'):
            ctrl.preflight(SimulatedRobot(replay.RESUME_POSE), commands[0])

    def test_home_stream(self):
        from umi_replay.control import home
        with patch.object(home, 'check_model'):
            _, _, ticks, commands = home.prepare_home()
        robot = SimulatedRobot(home.RESUME_POSE)
        trace = ctrl.Trace(commands)
        self.simulate_stream(robot, ticks, commands, trace)
        self.assertEqual(trace.size, len(ticks))
        self.assertTrue(np.all(trace.data['sent_s'] > trace.data['read_s'][:, None]))
        np.testing.assert_allclose(robot.q, home.home_angles())
        np.testing.assert_allclose(trace.data['fb_pos'][1:], commands[:-1])
        self.assertEqual(robot.modes, [0, 0])
        self.assertFalse(robot.stop_mask)

    def test_full_stream(self):
        ctrl.preflight(self.robot, self.joints[0])
        self.simulate_stream(self.robot, self.ticks, self.commands)
        self.assertEqual(len(self.ticks), int(np.ceil(RUN_S / PERIOD)) + 1)
        self.assertAlmostEqual(self.ticks[-1], RUN_S)
        self.assertEqual(self.opening.shape, (263, 2))
        self.assertEqual([arm for arm, q in self.robot.commands], [0, 1] * len(self.ticks))
        np.testing.assert_allclose(self.robot.q, self.joints[-1])
        self.assertEqual(self.robot.modes, [0, 0])
        self.assertEqual(self.robot.stop_mask, 0)

    def test_reject_wrong_pose(self):
        self.robot.q[0, 0] += .3
        with self.assertRaisesRegex(RuntimeError, 'Joint error'):
            ctrl.preflight(self.robot, self.joints[0])
        self.assertFalse(self.robot.commands)

    def test_reject_body_or_feedback_faults(self):
        for part, value in [('body', .2), ('lift', LIFT + 2), ('head', np.nan)]:
            rt = self.robot.get_rt_dict()
            rt[part]['fb_pos'][0] = value
            with self.assertRaises(RuntimeError):
                ctrl.guard(rt, [0, 0], self.joints[0], .25)
        rt = self.robot.get_rt_dict()
        rt['arms'][0]['state']['err'] = 99
        with self.assertRaises(RuntimeError):
            ctrl.guard(rt, [0, 0], self.joints[0], .25)

    def test_stale_frames_stop(self):
        self.robot.stale = True
        with self.assertRaisesRegex(RuntimeError, 'no new frame.*by cycle deadline'):
            self.simulate_stream(self.robot, self.ticks, self.commands)
        self.assertEqual(self.robot.stop_mask, 3)
        self.assertFalse(self.robot.commands)

    def test_short_feedback_delay_recovers_before_sending(self):
        read = self.robot.get_rt_dict
        retry_reads = 0

        def delayed_feedback():
            nonlocal retry_reads
            # Two reads of the last position-mode frame, then a new frame.
            if self.robot.serial == 2 and retry_reads < 2:
                retry_reads += 1
                self.assertFalse(self.robot.commands)
                frame = read()
                self.robot.serial -= 1
                frame['frame_serial'] = self.robot.serial
                return frame
            return read()

        with patch.object(self.robot, 'get_rt_dict', side_effect=delayed_feedback):
            self.simulate_stream(self.robot, self.ticks[:3], self.commands[:3])
        self.assertEqual(retry_reads, 2)
        self.assertEqual(len(self.robot.commands), 6)
        self.assertEqual(self.robot.modes, [0, 0])
        self.assertEqual(self.robot.stop_mask, 0)

    def test_feedback_after_deadline_cannot_recover_cycle(self):
        first = self.robot.get_rt_dict()
        read = self.robot.get_rt_dict

        def late_feedback():
            self.clock.sleep(.005)
            return read()

        # The retry starts before the deadline but the SDK read ends after it.
        pending = iter((lambda: first, late_feedback))
        with patch.object(self.robot, 'get_rt_dict', side_effect=lambda: next(pending)()):
            with self.assertRaisesRegex(RuntimeError, 'no new frame.*by cycle deadline'):
                ctrl.feedback(self.robot, first['frame_serial'], fresh_by=.005)

    def test_command_step_stops(self):
        commands = self.commands.copy()
        commands[5, 1, 2] += 1
        with self.assertRaisesRegex(RuntimeError, 'Command step'):
            self.simulate_stream(self.robot, self.ticks, commands)
        self.assertEqual(len(self.robot.commands), 10)
        self.assertEqual(self.robot.stop_mask, 3)

    def test_tracking_uses_last_sent_command(self):
        # Values from the tick that previously stopped in episode 000.
        commands = np.repeat(self.joints[:1], 2, axis=0)
        commands[:, 1, 0] = [-141.88640960, -141.95145973]
        ticks = np.array([0., .01])
        for actual in (-141.19975281, -141.13):
            with self.subTest(actual=actual):
                robot = SimulatedRobot(commands[0])
                read = robot.get_rt_dict

                def lagged_feedback():
                    frame = read()
                    if len(robot.commands) == 2:
                        frame['arms'][1]['fb']['fb_pos'][0] = actual
                    return frame

                with patch.object(robot, 'get_rt_dict', side_effect=lagged_feedback):
                    if actual == -141.19975281:
                        self.simulate_stream(robot, ticks, commands)
                        self.assertEqual(len(robot.commands), 4)
                        self.assertEqual(robot.stop_mask, 0)
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'Joint error arm 1 J1'):
                            self.simulate_stream(robot, ticks, commands)
                        self.assertEqual(len(robot.commands), 2)
                        self.assertEqual(robot.stop_mask, 3)

    def test_failed_second_command_stops_both(self):
        self.robot.reject = 1
        trace = ctrl.Trace(self.commands)
        with self.assertRaisesRegex(RuntimeError, 'arm 1 position'):
            self.simulate_stream(self.robot, self.ticks, self.commands, trace)
        self.assertEqual(trace.size, 1)
        self.assertTrue(np.isfinite(trace.data['sent_s'][0, 0]))
        self.assertTrue(np.isnan(trace.data['sent_s'][0, 1]))
        self.assertEqual(len(self.robot.commands), 1)
        self.assertEqual(self.robot.stop_mask, 3)

    def test_missed_deadline(self):
        with patch.object(self.clock, 'sleep', lambda dt: setattr(self.clock, 'now', self.clock.now + dt + .01)):
            with self.assertRaisesRegex(RuntimeError, 'deadline'):
                self.simulate_stream(self.robot, self.ticks, self.commands)
        self.assertEqual(self.robot.stop_mask, 3)
        self.assertFalse(self.robot.commands)

    def test_inspection_and_cancel_never_enable_motors(self):
        from ipaddress import IPv4Address
        from unittest.mock import Mock
        for execute in (True, False):
            r = self.robot
            r.link, r.unlink, r.cleanup = Mock(return_value=0), Mock(), Mock()
            with patch.object(ctrl, 'GentoRobot', return_value=r), patch.object(ctrl, 'check_config'), \
                    patch.object(ctrl, 'require_rs00_plan') as gate, \
                    patch('builtins.input', return_value='cancel') as prompt:
                ctrl.connected_run(IPv4Address('192.0.2.1'), execute, None, self.joints,
                                   self.ticks, self.commands)
                self.assertEqual(prompt.called, execute)
                self.assertEqual(gate.called, execute)
            self.assertEqual(r.modes, [0, 0])
            self.assertFalse(r.commands)
            r.unlink.assert_called_once()
            r.cleanup.assert_called_once()

    def test_payload_changed_after_confirmation(self):
        from ipaddress import IPv4Address
        from unittest.mock import Mock
        r = self.robot
        r.link, r.unlink, r.cleanup = Mock(return_value=0), Mock(), Mock()

        def change(_):
            r.payload[1, 0] += .12
            return 'REPLAY 000'

        with patch.object(ctrl, 'GentoRobot', return_value=r), patch.object(ctrl, 'check_config'), \
                patch.object(ctrl, 'require_rs00_plan'), \
                patch('builtins.input', side_effect=change), self.assertRaisesRegex(RuntimeError, 'differ'):
            ctrl.connected_run(IPv4Address('192.0.2.1'), True, None, self.joints,
                               self.ticks, self.commands)
        self.assertEqual((r.modes, r.commands, r.diag), ([0, 0], [], [0]*4))
        r.unlink.assert_called_once()

    def test_operator_stop(self):
        with patch.object(ctrl, 'operator_stop', side_effect=[False, False, False, True]):
            with self.assertRaisesRegex(RuntimeError, 'Operator'):
                self.simulate_stream(self.robot, self.ticks, self.commands)
        self.assertEqual(len(self.robot.commands), 2)
        self.assertEqual(self.robot.stop_mask, 3)

    def test_measured_entry_path(self):
        from umi_replay.control import replay
        # The independent mesh check runs in replay.py itself.
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp, patch.object(replay, 'OUTPUT', Path(tmp)), \
                patch.object(replay, 'check_model') as model:
            poses, joints, ticks, commands = replay.prepare(from_snapshot=True)
        np.testing.assert_allclose(commands[0], replay.SNAPSHOT)
        np.testing.assert_allclose(commands[LEAD], joints[0])
        np.testing.assert_allclose(commands[ENTRY], joints[0])
        self.assertTrue(np.all(np.diff(ticks) > 0))
        self.assertAlmostEqual(ticks[-1], APPROACH_S + HOLD_S + RUN_S)
        self.assertGreaterEqual(len(model.call_args.args[0]), LEAD + 1 + len(self.ticks))
        robot = SimulatedRobot(replay.SNAPSHOT)
        ctrl.preflight(robot, commands[0])
        self.simulate_stream(robot, ticks, commands)
        np.testing.assert_allclose(robot.q, joints[-1])
        self.assertEqual(robot.stop_mask, 0)
        self.assertEqual(robot.modes, [0, 0])

    def test_idle_timing_failure_keeps_servos_idle(self):
        with patch.object(self.clock, 'sleep', lambda dt: setattr(self.clock, 'now', self.clock.now + dt + .01)):
            with self.assertRaisesRegex(RuntimeError, 'idle timing test'):
                ctrl.timing_check(self.robot, self.joints[0], count=4)
        self.assertEqual(self.robot.modes, [0, 0])
        self.assertFalse(self.robot.commands)
        self.assertEqual(self.robot.stop_mask, 0)

    def test_feedback_snapshot_preserves_guard_fields(self):
        raw = ctrl.ROBOT_RT()
        raw.m_RT_FrameSerial = 111
        raw.m_DEVICE.m_DEVICE_FBK_Pdo_State[:3] = [2, 2, 2]
        raw.m_LIFT.m_LIFT_OUT.m_LIFT_FBK_Joint_Pos[0] = LIFT
        raw.m_ARMS[1].m_ARM_OUT.m_ARM_FBK_Joint_Pos[6] = 11.25
        raw.m_ARMS[0].m_ARM_OUT.m_ARM_FBK_Joint_Vel[1] = .25
        rt = ctrl.motion_feedback(raw)
        self.assertEqual(rt['frame_serial'], 111)
        self.assertEqual(rt['pdo_state'], [2, 2, 2])
        self.assertEqual(rt['arms'][0]['fb']['fb_vel'][1], .25)
        target = np.zeros((2, 7))
        target[1, 6] = 11.25
        raw.m_ARMS[1].m_ARM_State.m_ERRCode = 110
        ctrl.guard(rt, [0, 0], target, .25, stationary=True)
        with self.assertRaisesRegex(RuntimeError, '110'):
            ctrl.guard(ctrl.motion_feedback(raw), [0, 0], target, .25)

    def test_stop_entry_rejects_old_start_and_streams_from_new_pose(self):
        from umi_replay.control import replay
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp, patch.object(replay, 'OUTPUT', Path(tmp)), \
                patch.object(replay, 'check_model') as model:
            poses, joints, ticks, commands = replay.prepare(from_stop=True)
        np.testing.assert_allclose(commands[0], replay.STOPPED)
        np.testing.assert_allclose(commands[ENTRY], joints[0])
        np.testing.assert_allclose(model.call_args.args[0][:LEAD+1], commands[:LEAD+1])
        with self.assertRaisesRegex(RuntimeError, 'Joint error'):
            ctrl.preflight(SimulatedRobot(replay.SNAPSHOT), commands[0])
        robot = SimulatedRobot(replay.STOPPED)
        ctrl.preflight(robot, commands[0])
        ctrl.timing_check(robot, commands[0])
        self.simulate_stream(robot, ticks, commands)
        np.testing.assert_allclose(robot.q, joints[-1])
        self.assertEqual(robot.modes, [0, 0])
        self.assertEqual(robot.stop_mask, 0)
