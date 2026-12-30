"""In-memory tests only. No ROS graph, connected hardware or real-time scheduling."""
import contextlib
import io
import socket
import unittest
from unittest.mock import patch

import numpy as np

from umi_replay.control import control_034 as run
from umi_replay.control import controller as ctrl
from umi_replay.grippers import hands_034 as ipc
from umi_replay.grippers import hands_worker_034 as worker
from umi_replay.grippers import openings_034 as openings
from umi_replay.planning import repeat_034 as repeat
from umi_replay.planning import snapshot_034 as snap
from tests.test_control_034 import Drive
from tests.test_replay import Clock
from umi_replay.validation.simulate_034 import delayed
from umi_replay.validation.check_lags_034 import estimate


def readings(pair,enabled=(True,True)):
    return [(x,int(e),0.,0.) for x,e in zip(pair,enabled,strict=True)]


class SequenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets = openings.schedule()

    def test_recording_and_direction(self):
        a = self.targets
        self.assertFalse(a.flags.writeable)
        self.assertEqual(a.shape,(17336,2))
        self.assertAlmostEqual(worker.trigger(a[13156,1]),.93380865)
        with np.load(repeat.PATH) as p:
            np.testing.assert_array_equal(a[p['knot_indices']],p['recorded_opening_lr'])
        for x in [float('nan'),-.01,1.01]:
            with self.assertRaises(ValueError):
                worker.trigger(x)

    def test_preparation_and_stream(self):
        s = worker.Sequence(self.targets)
        actual = (.566695,.510457)
        self.assertIsNone(s.target(readings(actual,(0,0)),0))
        for k in range(600):
            t = k*.01
            s.accept(ipc.PRIME,t,t,True)
            result = s.target(readings(actual,(k>=10,k>=19)),t)
            self.assertTrue(all(a <= b <= 1 for a,b in zip(actual,result)))
            actual = result
        self.assertEqual(s.phase,ipc.READY)
        np.testing.assert_array_equal(actual,(1.,1.))
        for i,cmd in enumerate(self.targets):
            t = 6.+i*.01
            s.accept(i,t,t,True)
            result = s.target(readings(actual),t)
            self.assertTrue((result==cmd).all())
            if i%2==0:
                actual = result
        s.accept(i,t+.01,t+.01,True)
        s.target(readings(actual),t+.01)
        with self.assertRaises(RuntimeError):
            s.accept(0,t+.02,t+.02,True)

    def test_no_permit_no_targets_and_watchdog(self):
        s = worker.Sequence(self.targets)
        s.accept(ipc.WATCH,0.,0.,False)
        with self.assertRaises(RuntimeError):
            s.accept(ipc.PRIME,.01,.01,False)
        with self.assertRaises(RuntimeError):
            s.accept(0,.02,.02,True)
        with self.assertRaises(RuntimeError):
            s.accept(ipc.PRIME,.03,.2,True)
        with self.assertRaises(RuntimeError):
            s.target(readings((1.,1.),(1,0)),.1)
        s.accept(ipc.PRIME,.21,.21,True)
        s.target(readings((.4,.6),(0,0)),.21)
        s.target(readings((.4,.6)),.22)
        with self.assertRaisesRegex(RuntimeError,'失能'):
            s.target(readings((.4,.6),(0,1)),.25)
        with self.assertRaisesRegex(RuntimeError,'心跳'):
            s.target(readings((.4,.6)),.4)

    def test_encoder_tracking_and_enable_timeout(self):
        s = worker.Sequence(self.targets)
        s.accept(ipc.PRIME,1.,1.,True)
        s.target(readings((.4,.6),(0,0)),1.)
        with self.assertRaisesRegex(RuntimeError,'未跟随'):
            s.target(readings((.4,.8),(0,1)),1.02)
        s.accept(ipc.PRIME,3.1,3.1,True)
        with self.assertRaisesRegex(RuntimeError,'未确认'):
            s.target(readings((.4,.6),(0,1)),3.1)

    def test_socket_state_and_failure(self):
        a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        with a,b:
            link = ipc.Link(a,False)
            worker.reply(b,ipc.OFF,readings((.6,.5),(0,0)))
            self.assertEqual(link.wait_off(True),(.6,.5))
            with self.assertRaises(RuntimeError):
                link.pulse(ipc.PRIME)
            link.pulse(ipc.WATCH)
            self.assertEqual(ipc.COMMAND.unpack(b.recv(128))[0],ipc.WATCH)
            worker.reply(b,ipc.FAILED,readings((.6,.5)))
            with self.assertRaises(RuntimeError):
                link.pulse(ipc.WATCH)
            link.request_stop()
            self.assertEqual(ipc.COMMAND.unpack(b.recv(128))[0],ipc.STOP)
            worker.reply(b,ipc.STOPPED,readings((.6,.5),(0,0)))
            link.finish()

    def test_stop_confirmation(self):
        clock = Clock()
        class Dummy:
            count = 0
            def release(self):
                self.count += 1
            def spin(self):
                clock.sleep(.01)
            def sample(self):
                return readings((1.,1.),(0,0))
        w=Dummy()
        with patch.object(worker,'time',clock):
            worker.release(w,w,True)
            self.assertGreaterEqual(clock.now,2.)
            self.assertGreater(w.count,50)
            w.sample=lambda: readings((1.,1.),(0,1))
            with self.assertRaisesRegex(RuntimeError,'未确认'):
                worker.release(w,w,False)

    def test_reject_other_paths_and_wrong_phrase(self):
        with patch.object(run,'GentoRobot') as sdk, patch.object(ipc,'session') as start:
            for flags in [[],['--rs00-v2','--corrected'],['--from-end']]:
                with patch.object(run.sys,'argv',['control_034.py','--grippers','--execute',*flags]), \
                        contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    run.main()
            start.assert_not_called()
            sdk.assert_not_called()
        for line,expected in [('SKYE 034\n',False),('SKYE 034 RS00\n',True)]:
            with patch.object(run.sys,'stdin',io.StringIO(line)),patch.object(run.sys.stdin,'isatty',return_value=True), \
                 patch.object(run.select,'select',return_value=([1],[],[])),patch.object(ctrl,'operator_stop',return_value=False), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run.operator_start(grippers=True),expected)


class SimHands:
    def __init__(self,clock,fail=None):
        self.seq = worker.Sequence(openings.schedule())
        self.clock,self.fail=clock,fail
        self.actual = (.566695,.510457)
        self.status = (0,0)
        self.stops = 0
        self.calls = []

    def wait_off(self):
        return self.actual

    def pulse(self,i):
        self.calls.append(i)
        if self.fail == i:
            raise RuntimeError('mock USB fault')
        t = self.clock.now
        self.seq.accept(i,t,t,True)
        self.actual = self.seq.target(readings(self.actual,self.status),t)
        self.status = (1,1)
        return self.seq.phase == ipc.READY

    def request_stop(self):
        self.stops+=1

    def finish(self):
        self.request_stop()
        self.status=(0,0)


class JointReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            cls.q,_,_ = repeat.build()
            cls.modeled = delayed(cls.q.astype('f').astype(float),estimate(from_end=True))

    def simulate(self,fail=None,arm_fault=None):
        clock=Clock()
        robot=Drive(self.q,self.modeled)
        robot.head=snap.HEAD_DEG
        robot.ref=run.default_payload()
        robot.fault=arm_fault
        log=run.Log(self.q,from_snapshot=True,corrected=True,from_end=True)
        hands=log.hands=SimHands(clock,fail)
        with patch.object(run,'time',clock),patch.object(ctrl,'time',clock), \
                patch.object(ctrl,'operator_stop',return_value=False),patch.object(ctrl,'verify_realtime'), \
                contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            if fail is None and arm_fault is None:
                run._run_stream(robot,log,robot.ref,rs00_v2=True)
            else:
                with self.assertRaisesRegex(RuntimeError,'mock USB fault|unexpected state'):
                    run._run_stream(robot,log,robot.ref,rs00_v2=True)
        self.assertEqual(hands.stops,1)
        return robot,hands,log

    def test_full_cycle(self):
        r,h,log=self.simulate()
        self.assertEqual(r.stops,[])
        self.assertEqual(r.writes,17336*4)
        self.assertEqual(r.modes,[0]*4)
        self.assertEqual(h.status,(0,0))
        self.assertEqual(log.phase,'idle')
        self.assertEqual(sorted(set(h.calls)),list(range(-1,17336)))
        np.testing.assert_array_equal(r.captured,self.q.astype('f'))

    def test_fault_before_body_does_not_enable_it(self):
        r,h,log=self.simulate(ipc.PRIME)
        self.assertEqual((r.writes,r.switches,r.stops),(0,[],[]))

    def test_fault_during_trajectory_requests_both_stops(self):
        for fault in [dict(fail=20),dict(arm_fault=20)]:
            r,h,log=self.simulate(**fault)
            self.assertEqual(r.writes,80)
            self.assertEqual(r.stops,[0x1b])
