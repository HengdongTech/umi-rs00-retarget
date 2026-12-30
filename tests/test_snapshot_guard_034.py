"""No devices. Exercise the checked SDK buffer reader using scripted binary copies."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from umi_replay.control import controller as ctrl
from umi_replay.control import control_034 as run
from tests.test_replay import Clock


def packet(frame, speed, state=101, err=0):
    raw = ctrl.ROBOT_RT()
    raw.m_RT_FrameSerial = frame
    raw.m_DEVICE.m_DEVICE_FBK_Pdo_State[:3] = (2,2,2)
    arm = raw.m_ARMS[0]
    arm.m_ARM_State.m_CurState = state
    arm.m_ARM_State.m_CmdState = 1 if state else 0
    arm.m_ARM_State.m_ERRCode = err
    arm.m_ARM_OUT.m_ARM_FBK_Joint_Vel[1] = speed
    arm.m_ARM_OUT.m_ARM_FBK_Joint_SensorTor[1] = -1.25
    arm.m_ARM_OUT.m_ARM_FBK_Joint_GravityTor[1] = 2.5
    arm.m_ARM_OUT.m_ARM_FBK_Joint_ExternalTorEst[1] = .125
    return raw


class Buffer:
    def __init__(self,*sequence):
        self.sequence = iter(sequence)

    def __bytes__(self):
        return bytes(next(self.sequence))


class SnapshotTest(unittest.TestCase):
    def test_left_entry_profile_is_scoped_to_transition(self):
        self.assertFalse(np.shares_memory(run.STILL_SPEED, run.LEFT_ENTRY_SPEED))
        self.assertFalse(run.STILL_SPEED.flags.writeable)
        self.assertFalse(run.LEFT_ENTRY_SPEED.flags.writeable)
        for group in range(4):
            for enable in (True, False):
                for pair in ((0,0), (0,1), (101,1), (1,1), (1,0), (109,0)):
                    _, limits = run.switch_speed_profile(group, enable, pair)
                    entry = group == 0 and enable and pair == (101,1)
                    self.assertIs(limits, run.LEFT_ENTRY_SPEED if entry else run.STILL_SPEED)
                    np.testing.assert_array_equal(limits, np.full(16,.5))

    def test_entry_to_position_in_one_buffer_update(self):
        # The second copy has already reached POSITION. No entry policy
        # may carry over into the first settled sample.
        for first, next_, stage, count in (
                (packet(31,-1.027734), packet(32,.01,1), '左臂切入位置模式', 1),
                (packet(31,.35), packet(32,-.603,1), '静止检查', 2)):
            clock = Clock()
            robot = SimpleNamespace(rt=Buffer(first,next_,next_), check_link_state=lambda:1,
                                    switch_to_position_mode=lambda *args:0)
            log = run.Log(np.zeros((1,17)))
            with patch.object(ctrl,'time',clock),patch.object(run,'time',clock), \
                    patch.object(ctrl,'operator_stop',return_value=False), \
                    self.assertRaisesRegex(RuntimeError,stage+'.*L2'):
                run.transition(robot,list(run.IDLE),0,True,np.zeros(17),30,log=log)
            self.assertEqual(len(log.switch_frames),count)
            self.assertEqual(log.n,0)

    def test_entry_checks_other_axes_position_faults_and_bad_feedback(self):
        for fault in ('R2', 'Tracking error', '110', 'Invalid speed feedback'):
            sample = packet(31,.35)
            if fault == 'R2':
                sample.m_ARMS[1].m_ARM_OUT.m_ARM_FBK_Joint_Vel[1] = .6
            elif fault == 'Tracking error':
                sample.m_ARMS[0].m_ARM_OUT.m_ARM_FBK_Joint_Pos[1] = .09
            elif fault == '110':
                sample.m_ARMS[0].m_ARM_State.m_ERRCode = 110
            else:
                sample.m_ARMS[0].m_ARM_OUT.m_ARM_FBK_Joint_Vel[1] = np.nan
            clock = Clock()
            robot = SimpleNamespace(rt=Buffer(sample,sample), check_link_state=lambda:1,
                                    switch_to_position_mode=lambda *args:0)
            with patch.object(ctrl,'time',clock),patch.object(run,'time',clock), \
                    patch.object(ctrl,'operator_stop',return_value=False), \
                    self.assertRaisesRegex(RuntimeError,'左臂切入位置模式.*'+fault):
                run.transition(robot,list(run.IDLE),0,True,np.zeros(17),30)

    def test_guard_every_copy_on_change(self):
        a,b = packet(11,.375),packet(12,.25)
        for seq in ((a,a),(a,b,b)):
            check = []
            out=ctrl.checked_snapshot(Buffer(*seq), check.append)
            self.assertEqual(out['frame_serial'], seq[-1].m_RT_FrameSerial)
            self.assertEqual(len(check),len(seq)-2)
            if check:
                self.assertEqual(check[0]['arms'][0]['fb']['fb_vel'][1],.375)
        with self.assertRaisesRegex(RuntimeError,'一致快照'):
            ctrl.checked_snapshot(Buffer(a,b,a),check.append)

    def test_raw_switch_trip_in_either_copy_and_log(self):
        normal=packet(21,.1)
        bad=packet(22,-1.0277338)
        other=packet(23,.01)
        for seq in ((bad,bad),(bad,other,other),(normal,bad,bad),(normal,bad,other)):
            clock = Clock()
            robot = SimpleNamespace(rt=Buffer(*seq),check_link_state=lambda:1,
                                    switch_to_position_mode=lambda *args:0)
            log = run.Log(np.zeros((1,17)))
            with patch.object(ctrl,'time',clock),patch.object(run,'time',clock), \
                    patch.object(ctrl,'operator_stop',return_value=False), \
                    self.assertRaisesRegex(RuntimeError,'L2 .*1.027734'):
                run.transition(robot,list(run.IDLE),0,True,np.zeros(17),20,log=log)
            item = list(log.switch_frames)[-1][-1]
            self.assertEqual(item['frame_serial'],22)
            self.assertEqual(item['arms'][0]['fb']['fb_sensor'][1],-1.25)
            self.assertEqual(item['arms'][0]['fb']['fb_gravity_torque'][1],2.5)
            self.assertEqual(item['arms'][0]['fb']['fb_ext_torque'][1],.125)

    def test_idle_refuses_overlapping_errors(self):
        log=run.Log(np.zeros((1,17)))
        normal=packet(5,.0,0)
        for first in (packet(4,-1.,0),packet(4,.1,0,110)):
            with self.assertRaisesRegex(RuntimeError,'L2|110'):
                ctrl.checked_snapshot(Buffer(first,normal,normal),log.check_idle_overlap)
        self.assertEqual(log.idle_overlaps,2)

    def test_after_stop_kept_separate(self):
        log=run.Log(np.zeros((1,17)))
        robot=SimpleNamespace(rt=packet(33,.125,100,110))
        clock=Clock()
        with patch.object(run,'time',clock):
            run.observe_after_stop(robot, log)
        self.assertTrue(.1 <= clock.now < .102)
        self.assertEqual(len(log.after_stop),1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'test.npz'
            log.save(path,False,np.zeros((2,10)))
            with np.load(path,allow_pickle=False) as saved:
                self.assertEqual(len(saved['switch_frames_json']),0)
                self.assertEqual(len(saved['submitted_s']),0)
                a=json.loads(saved['after_stop_json'][0])['feedback']
                self.assertEqual(a['frame_serial'],33)
                self.assertEqual(a['arms'][0]['state']['err'],110)

    def test_stop_read_error_does_not_replace_cause(self):
        class Disconnected:
            @property
            def rt(self):
                raise RuntimeError('link lost')
        log=run.Log(np.zeros((1,17)))
        log.stop_reason='original reason'
        with patch.object(run,'time',Clock()):
            run.observe_after_stop(Disconnected(),log)
        self.assertEqual(log.after_stop_error,'link lost')
        self.assertEqual(log.stop_reason,'original reason')


if __name__=='__main__':
    unittest.main()
