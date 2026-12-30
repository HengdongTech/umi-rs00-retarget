"""Entire stream exercised on an in-memory SDK stand-in, no hardware access."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from umi_replay.control import controller as ctrl
from umi_replay.control import control_034 as run
from umi_replay.control import onsite_034 as onsite
from umi_replay.grippers import rs00_payload as payload
from umi_replay.planning import snapshot_034 as snapshot
from umi_replay.planning import corrected_034 as revision
from umi_replay.planning import repeat_034 as repeat
from umi_replay.validation.simulate_034 import frame, GROUPS, delayed, simulated_lags
from tests.test_replay import Clock


class Drive:
    def __init__(self, plan, modeled):
        self.q, self.modeled = plan, modeled
        self.serial = 0
        self.modes = [0]*4
        self.switches = []
        self.switch_frames = 0
        self.transition_hook = None
        self.writes = 0
        self.stops = []
        self.captured = np.zeros_like(plan, dtype=np.float32)
        self.fault, self.reject, self.late, self.freeze, self.bad_mode = (None,)*5
        self.diag = [0]*4
        self.head = [0.,0.]
        # Arbitrary, synthetic signal for exercising the comparison logic.
        self.ref = np.ones((2,10))
        self.ref[:, [5,6,8]] = 0

    def check_link_state(self):
        return 1

    def get_servo_error_codes(self, gid):
        n = [7,7,3,6,2][gid]
        return 0, '\n'.join(f'J{i+1}: 0x0000 - No error' for i in range(n))

    def get_sg_dict(self):
        status = dict(get=dict(low_speed_flag=1, traj_state=0))
        return dict(frame_serial=self.serial, arms=[dict(**status, set=dict(tool_dyna=row.tolist(), tool_kine=[0.]*6))
                    for row in self.ref], body=status, lift=status)

    def system_set_user_fbk_type(self, ch, code):
        self.diag[ch] = code
        return 0

    def get_rt_dict(self):
        i = self.writes//4
        if i != self.freeze:
            self.serial += 1
        k = min(len(self.q)-1,i)
        f = frame(self.modeled[k], (self.modeled[k]-self.modeled[max(0,k-1)])/run.DT, self.serial)
        f['head']['fb_pos'] = list(self.head)
        f['system_user_fbk'] = dict(types=self.diag.copy(), chn=[
            self.ref[int(c==202),[0,1,2,3,4,7,9]].tolist() + [0] for c in self.diag])
        parts = [*f['arms'], f['body'], f['lift']]
        for g, mode in enumerate(self.modes):
            parts[g]['state'] = dict(cmd=mode,cur=mode,err=0)
        if i == self.fault:
            f['lift']['state']['err'] = 110
        if self.bad_mode is not None and self.modes[self.bad_mode]:
            parts[self.bad_mode]['state']['cmd'] = 0
        if self.switches and self.transition_hook is not None:
            self.switch_frames += 1
            self.transition_hook(self.switch_frames, parts)
        return f

    def switch_to_position_mode(self, gid, timeout, vel, acc):
        assert (timeout,vel,acc) == (0,10.,10.)
        self.switch_frames = 0
        self.switches.append((gid,1))
        self.modes[GROUPS.index(gid)] = 1
        return 0

    def switch_to_idle(self, gid, timeout):
        assert timeout == 0
        self.switch_frames = 0
        self.switches.append((gid,0))
        self.modes[GROUPS.index(gid)] = 0
        return 0

    def runtime_set_joint_pos_cmd(self, gid, packet):
        i, j = divmod(self.writes, 4)
        assert gid == GROUPS[j] and self.modes == [1]*4
        if self.reject == self.writes:
            return -1
        if self.late == self.writes:
            run.time.sleep(.006)
        if gid == 0:
            self.captured[i, 3:10] = packet
        elif gid == 1:
            self.captured[i, 10:17] = packet
        elif gid == 3:
            assert packet[2:] == [0.]*4
            self.captured[i, 1:3] = packet[:2]
        else:
            assert gid == 4 and packet[1:] == [0.]
            self.captured[i, 0] = packet[0]
        self.writes += 1
        return 0

    def emergency_stop(self, mask):
        self.stops.append(mask)
        return mask


class TestControl034(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q, cls.ix, cls.plan = run.verified_commands()
        cls.modeled = delayed(cls.q.astype(np.float32).astype(float), simulated_lags())

    def setUp(self):
        self.drive = Drive(self.q, self.modeled)
        self.log = run.Log(self.q)
        self.clock = Clock()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for obj, attr, value in ((run,'time',self.clock), (ctrl,'time',self.clock),
                                 (ctrl,'verify_realtime',lambda: None), (ctrl,'operator_stop',lambda: False)):
            stack.enter_context(patch.object(obj, attr, value))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def execute_fake(self, expected=None):
        self.assertIsInstance(self.drive, Drive)
        with patch.object(run, 'require_rs00_plan'):
            run._run_stream(self.drive, self.log, self.drive.ref.copy() if expected is None else expected)

    def test_changed_urdf_blocks_both_onsite_payload_choices_before_link(self):
        rows = [' '.join(map(str, row)) for row in self.drive.ref]
        with patch.object(run, 'GentoRobot') as sdk, patch.object(run, 'check_ports') as ports:
            for choice in (['R'], ['M', *rows]):
                with self.subTest(choice=choice[0]), patch.object(onsite, 'field', side_effect=choice):
                    _, expected = onsite.onsite_reference()
                    with self.assertRaisesRegex(RuntimeError, 'RS00'):
                        run.connected(self.q, self.ix, self.plan, execute=True, expected=expected)
            ports.assert_not_called()
            sdk.assert_not_called()

    def test_onsite_refuses_changed_urdf_before_reading_parameters(self):
        with patch.object(onsite.sys, 'argv', ['onsite_034.py', '--execute']), \
                patch.object(onsite, 'onsite_reference') as ask, patch.object(run, 'connected') as connect:
            with self.assertRaisesRegex(RuntimeError, 'RS00'):
                onsite.main()
            ask.assert_not_called()
            connect.assert_not_called()

    def test_changed_urdf_blocks_direct_stream_before_arming(self):
        with self.assertRaisesRegex(RuntimeError, 'RS00'):
            run._run_stream(self.drive, self.log, self.drive.ref.copy())
        self.assertEqual((self.drive.writes, self.drive.switches, self.drive.stops), (0, [], []))

    def test_v2_pinned_model_mesh_profile_and_plan(self):
        from umi_replay.kinematics import robot_description as desc
        expected = run.default_payload()
        with patch.object(run, 'GentoRobot') as sdk, patch.object(run, 'check_ports') as ports:
            for field in ('V2_034_MODEL_SHA256', 'V2_034_COLLISION_SHA256'):
                with self.subTest(field=field), patch.object(desc,field,'changed'):
                    with self.assertRaisesRegex(RuntimeError,'034'):
                        run.connected(self.q,self.ix,self.plan,execute=True,expected=expected,rs00_v2=True)
            with self.assertRaisesRegex(RuntimeError, 'RS00'):
                run.connected(self.q,self.ix,self.plan,execute=True,expected=self.drive.ref,rs00_v2=True)
            wrong = self.q.copy()
            wrong[200,1] += .01
            wrong.setflags(write=False)
            with self.assertRaises(ValueError):
                run.connected(wrong,self.ix,self.plan,execute=True,expected=expected,rs00_v2=True)
            ports.assert_not_called()
            sdk.assert_not_called()

    def test_v2_rejects_start_or_payload_and_saves_snapshot(self):
        expected = run.default_payload()
        self.drive.ref = expected.copy()
        self.drive.modeled = self.modeled.copy()
        with tempfile.TemporaryDirectory() as folder, patch.object(run, 'ROOT', Path(folder)):
            self.drive.modeled[0,10] += 10.
            with self.assertRaisesRegex(RuntimeError,'Tracking error'):
                run.report_start(self.drive,self.q[0],expected)
            path, = (Path(folder)/'runs/rs00').glob('v2_start_034*.json')
            report = json.loads(path.read_text())
            self.assertEqual(report['axes'][10],'R1')
            self.assertAlmostEqual(report['measured'][10],self.drive.modeled[0,10])
            self.drive.modeled = self.modeled
            self.drive.ref[1,0] = .734
            with self.assertRaisesRegex(RuntimeError,'负载'):
                run.report_start(self.drive,self.q[0],expected)
        self.assertEqual((self.drive.switches,self.drive.writes,self.drive.stops),([],0,[]))

    def test_v2_after_confirmation_tool_frame_change(self):
        self.drive.ref = run.default_payload()
        sg = self.drive.get_sg_dict()
        sg['arms'][1]['set']['tool_kine'][0] = 7.
        with patch.object(self.drive,'get_sg_dict',return_value=sg):
            with self.assertRaisesRegex(RuntimeError,'ToolK'):
                run._run_stream(self.drive,self.log,self.drive.ref,rs00_v2=True)
        self.assertEqual((self.drive.switches,self.drive.writes,self.drive.stops),([],0,[]))

    def test_snapshot_pinned_start_and_same_episode(self):
        q, ix, _ = snapshot.build()
        first, second = snapshot.readings()
        np.testing.assert_array_equal(q[0], second['measured'])
        self.assertTrue(np.all(abs(q[0]-first['measured']) <= run.ENTRY_TOL))
        np.testing.assert_array_equal(q[ix[0]-100:], self.q[self.ix[0]-100:])
        np.testing.assert_array_equal(ix-ix[0], self.ix-self.ix[0])
        for path, use_snapshot in ((self.q,True),(q,False),(q.copy(),True)):
            with self.assertRaises(ValueError):
                run.assert_plan(path, from_snapshot=use_snapshot)
        with self.assertRaisesRegex(ValueError,'RS00'):
            run.connected(q,ix,{},execute=True,expected=run.default_payload(),from_snapshot=True)

    def test_controller_comparison_is_offline_only(self):
        argv = ['control_034.py', '--compare-controller']
        with patch.object(run, 'connected') as connect, patch.object(run, 'GentoRobot') as sdk, \
                patch('subprocess.run') as compare:
            for other in (['--inspect'], ['--execute'], ['--rs00-v2'], ['--from-snapshot'],
                          ['--calibration', 'other.json']):
                with self.subTest(other=other), patch.object(run.sys, 'argv', argv + other):
                    with self.assertRaises(SystemExit) as error:
                        run.main()
                    self.assertEqual(error.exception.code, 2)
            compare.assert_not_called()
            compare.return_value.returncode = 1
            with patch.object(run.sys, 'argv', argv):
                self.assertEqual(run.main(), 1)
            compare.assert_called_once_with([run.sys.executable, '-B', '-m', 'umi_replay.diagnostics.compare_034_payload'])
            connect.assert_not_called()
            sdk.assert_not_called()

    def test_snapshot_observed_configuration_denied_before_enable(self):
        q, ix, plan = revision.build()
        for record in snapshot.readings():
            for execute in (True,False):
                with self.subTest(frame=record['frame'], execute=execute), contextlib.ExitStack() as stack:
                    drive = Drive(q, q[:1])
                    drive.head = record['head_deg']
                    drive.ref = np.array(record['tool_dyna'])
                    folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                    for name, val in [('link',lambda *args:0),('unlink',lambda:None),('cleanup',lambda:None)]:
                        stack.enter_context(patch.object(drive,name,val,create=True))
                    stack.enter_context(patch.object(run,'ROOT',folder))
                    stack.enter_context(patch.object(run,'GentoRobot',return_value=drive))
                    for obj, name in ((run,'check_ports'),(payload,'identify'),
                                      (run.sys.stdin,'isatty'),(run.sys.stdout,'isatty')):
                        stack.enter_context(patch.object(obj,name,return_value=True))
                    prompt = stack.enter_context(patch.object(run,'operator_start'))
                    with self.assertRaisesRegex(RuntimeError,'负载'):
                        run.connected(q,ix,plan,execute=execute,expected=run.default_payload(),
                                      rs00_v2=True,from_snapshot=True,corrected=True)
                    prompt.assert_not_called()
                    self.assertEqual((drive.switches,drive.writes,drive.stops),([],0,[]))
                    self.assertEqual(drive.diag,[0]*4)
                    files = list((folder/'runs/rs00').glob('*.diagnostic.json'))
                    self.assertEqual(len(files),int(not execute))
                    if files:
                        self.assertIs(json.loads(files[0].read_text())['static_matches_internal'],True)

    def test_tool_diagnostic_distinguishes_internal_from_static(self):
        q,_,_ = snapshot.build()
        record = snapshot.readings()[1]
        drive = Drive(q, np.asarray([record['measured']]))
        drive.head = record['head_deg']
        drive.ref = np.array(record['tool_dyna'])
        simulated = run.default_payload()[:,[0,1,2,3,4,7,9]]
        with tempfile.TemporaryDirectory() as folder, patch.object(run,'ROOT',Path(folder)), \
                patch.object(ctrl, 'read_internal',return_value=simulated):
            with self.assertRaisesRegex(RuntimeError,'负载'):
                run.report_start(drive,q[0],run.default_payload(),from_snapshot=True,diagnose=True)
            path, = (Path(folder)/'runs/rs00').glob('*.diagnostic.json')
            self.assertIs(json.loads(path.read_text())['static_matches_internal'],False)
            self.assertEqual((drive.switches, drive.writes, drive.stops),([],0,[]))

    def test_snapshot_requires_its_fixed_head_reference(self):
        q, ix, plan = revision.build()
        drive = Drive(q,q)
        drive.ref = run.default_payload()
        drive.head = list(snapshot.HEAD_DEG)
        run.guard(ctrl.feedback(drive), run.IDLE, q[0], run.ENTRY_TOL, from_snapshot=True)
        with self.assertRaisesRegex(RuntimeError,'head'):
            run.guard(ctrl.feedback(drive), run.IDLE, q[0], run.ENTRY_TOL)
        drive.head[0] += .011
        with self.assertRaisesRegex(RuntimeError,'head'):
            run._run_stream(drive,run.Log(q,from_snapshot=True,corrected=True),drive.ref,rs00_v2=True)
        self.assertEqual((drive.switches,drive.writes,drive.stops),([],0,[]))

    def test_snapshot_idle_and_stream_simulation(self):
        q,_,_ = revision.build()
        drive = Drive(q,delayed(q.astype(np.float32).astype(float), np.full(17,150.)))
        drive.head = snapshot.HEAD_DEG
        drive.ref = run.default_payload()
        run.idle_loop(drive,q,from_snapshot=True,corrected=True)
        self.assertEqual((drive.switches,drive.writes,drive.stops),([],0,[]))
        run._run_stream(drive,run.Log(q,from_snapshot=True,corrected=True),drive.ref,rs00_v2=True)
        self.assertEqual((drive.modes,drive.writes,drive.stops),([0]*4,4*len(q),[]))
        np.testing.assert_array_equal(drive.captured,q.astype(np.float32))

    def test_v2_inspect_cancel_and_full_session(self):
        q, ix, plan = revision.build()
        from umi_replay.validation.check_lags_034 import estimate
        modeled = delayed(q.astype('f').astype(float), estimate())
        for execute, confirm in [(False,False),(True,False),(True,True)]:
            with self.subTest(execute=execute,confirm=confirm), contextlib.ExitStack() as stack:
                drive = Drive(q, modeled)
                drive.head = snapshot.HEAD_DEG
                drive.ref = run.default_payload()
                folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                for name, val in [('link',lambda *args:0),('unlink',lambda:None),('cleanup',lambda:None)]:
                    stack.enter_context(patch.object(drive,name,val,create=True))
                stack.enter_context(patch.object(run,'ROOT',folder))
                stack.enter_context(patch.object(run,'GentoRobot',return_value=drive))
                for obj, name in ((run,'check_ports'),(run,'configuration'),(payload,'identify'),
                                  (ctrl,'request_realtime'),(run,'drop_priority'),
                                  (run.sys.stdin,'isatty'),(run.sys.stdout,'isatty')):
                    stack.enter_context(patch.object(obj,name,return_value=True))
                prompt = stack.enter_context(patch.object(run,'operator_start',return_value=confirm))
                run.connected(q, ix, plan, execute=execute, expected=drive.ref, rs00_v2=True,
                              from_snapshot=True, corrected=True)
                self.assertEqual(prompt.call_count,int(execute))
                self.assertEqual(drive.writes,4*len(q) if confirm else 0)
                self.assertEqual(len(drive.switches),8 if confirm else 0)
                self.assertEqual(drive.diag,[0]*4)
                self.assertEqual(drive.stops,[])
                if execute:
                    with np.load(next((folder/'runs').glob('WHOLE_034_*.npz'))) as log:
                        self.assertEqual(log['plan_sha256'], revision.HASH)
                        self.assertEqual(log['revision'], revision.REVISION)
                        self.assertEqual(bool(log['complete']), confirm)
                if confirm:
                    np.testing.assert_array_equal(drive.captured,q.astype(np.float32))

    def test_legacy_cli_and_legacy_v2_motion_blocked(self):
        with patch.object(run, 'GentoRobot') as sdk, patch.object(run, 'check_ports') as ports:
            for flags in ([], ['--rs00-v2'], ['--rs00-v2','--from-snapshot'],
                          ['--corrected'], ['--rs00-v2','--from-snapshot','--corrected']):
                with patch.object(run.sys,'argv',['control_034.py','--execute',*flags]):
                    with self.assertRaises(SystemExit):
                        run.main()
            for measured, data in [(True,snapshot.build()), (False,(self.q,self.ix,self.plan))]:
                q, ix, plan = data
                with self.assertRaisesRegex(RuntimeError, '旧版'):
                    run.connected(q, ix, plan, execute=True, expected=run.default_payload(),
                                  rs00_v2=True, from_snapshot=measured)
                drive = Drive(q,q)
                with self.assertRaisesRegex(RuntimeError, '旧版'):
                    run._run_stream(drive,run.Log(q,from_snapshot=measured),run.default_payload(),rs00_v2=True)
                self.assertEqual((drive.switches,drive.writes,drive.stops),([],0,[]))
            ports.assert_not_called()
            sdk.assert_not_called()

    def test_correction_basis_and_binding(self):
        q, ix, plan = revision.build()
        targets = plan['poses_m']
        old = self.plan['poses_m']
        np.testing.assert_array_equal(targets[:,:,:,2:], old[:,:,:,2:])
        for side,sign in enumerate((1.,-1.)):
            np.testing.assert_array_equal(targets[:,side,:3,0], sign * old[:,side,:3,1])
            np.testing.assert_array_equal(targets[:,side,:3,1], -sign * old[:,side,:3,0])
        altered = q.copy()
        altered[100, 2] += 1.e-10
        altered.setflags(write=False)
        for val in (altered, q.copy(), self.q, snapshot.build()[0]):
            with self.assertRaises(ValueError):
                run.assert_plan(val, from_snapshot=True, corrected=True)
        with patch.object(run, 'GentoRobot') as sdk:
            for indices,poses in ((ix+1,targets), (ix,old)):
                with self.assertRaisesRegex(ValueError,'目标'):
                    run.connected(q, indices, dict(poses_m=poses), execute=True, expected=run.default_payload(),
                                  rs00_v2=True, from_snapshot=True, corrected=True)
            sdk.assert_not_called()

    def test_repeat_uses_one_unchanged_episode_from_its_terminal_pose(self):
        q, ix, plan = repeat.build()
        old, old_ix, old_plan = revision.build()
        np.testing.assert_array_equal(q[0], old[-1])
        np.testing.assert_array_equal(q[-1], old[-1])
        np.testing.assert_array_equal(q[ix[0]-100:], old[old_ix[0]-100:])
        np.testing.assert_array_equal(ix-ix[0], old_ix-old_ix[0])
        for name in ('poses_m','recorded_opening_lr','source_s'):
            np.testing.assert_array_equal(plan[name], old_plan[name])
        with patch.object(run, 'GentoRobot') as sdk:
            for cmds, indexes, end in [(old,old_ix,True), (q,ix,False), (q,old_ix,True)]:
                with self.assertRaises(ValueError):
                    run.connected(cmds, indexes, plan, execute=True, expected=run.default_payload(),
                                  rs00_v2=True, from_snapshot=True, corrected=True, from_end=end)
            for flags in ([], ['--corrected'], ['--rs00-v2'], ['--rs00-v2','--from-snapshot']):
                with patch.object(run.sys,'argv',['control_034.py','--from-end','--execute',*flags]):
                    with self.assertRaises(SystemExit):
                        run.main()
            sdk.assert_not_called()

    def test_repeat_cli_one_session_and_cancel(self):
        from umi_replay.validation.check_lags_034 import estimate
        q, _, _ = repeat.build()
        modeled = delayed(q.astype('f').astype(float), estimate(from_end=True))
        for mode, confirm in [('--inspect',False), ('--execute',False), ('--execute',True)]:
            with self.subTest(mode=mode, confirm=confirm), contextlib.ExitStack() as stack:
                drive = Drive(q, modeled)
                drive.head = snapshot.HEAD_DEG
                drive.ref = run.default_payload()
                drive.link = lambda *args: 0
                drive.unlink = drive.cleanup = lambda: None
                folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                stack.enter_context(patch.object(run,'ROOT',folder))
                stack.enter_context(patch.object(run,'GentoRobot',return_value=drive))
                for obj, name in ((run,'check_ports'),(run,'configuration'),(payload,'identify'),
                                  (ctrl,'request_realtime'),(run,'drop_priority'),
                                  (run.sys.stdin,'isatty'),(run.sys.stdout,'isatty')):
                    stack.enter_context(patch.object(obj,name,return_value=True))
                prompt = stack.enter_context(patch.object(run,'operator_start',return_value=confirm))
                stack.enter_context(patch.object(run.sys,'argv',
                    ['control_034.py','--corrected','--rs00-v2','--from-end',mode]))
                self.assertEqual(run.main(), 0)
                self.assertEqual(prompt.call_count, int(mode=='--execute'))
                self.assertEqual(drive.writes, 4*len(q) if confirm else 0)
                self.assertEqual(len(drive.switches), 8 if confirm else 0)
                self.assertEqual(drive.modes, [0]*4)
                self.assertEqual(drive.stops, [])
                path, = (folder/'runs/rs00').glob('v2_start_034_*.json')
                self.assertEqual(json.loads(path.read_text())['plan_sha256'],repeat.HASH)
                if confirm:
                    np.testing.assert_array_equal(drive.captured,q.astype('f'))
                    with np.load(next((folder/'runs').glob('WHOLE_034_*.npz'))) as d:
                        self.assertEqual(d['plan_sha256'], repeat.HASH)
                        self.assertEqual(d['revision'], repeat.REVISION)
                        self.assertTrue(d['complete'])
                        self.assertEqual(d['last_phase'], 'idle')
                        self.assertTrue(len(d['switch_frames_json']))

    def test_repeat_faults_block_before_enable_and_list_all_groups(self):
        q, ix, plan = repeat.build()
        drive = Drive(q, q)
        drive.head = snapshot.HEAD_DEG
        drive.ref = run.default_payload()
        drive.link = lambda *args: 0
        drive.unlink = drive.cleanup = lambda: None
        rt = drive.get_rt_dict()
        for part, code in zip([*rt['arms'],rt['body'],rt['lift']], [110,110,101,101]):
            part['state'] = dict(cur=100, cmd=int(code == 110), err=code)
        drive.get_rt_dict = lambda: rt
        with contextlib.ExitStack() as stack:
            output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(patch.object(run,'ROOT',folder))
            stack.enter_context(patch.object(run,'GentoRobot',return_value=drive))
            for obj, name in ((run,'check_ports'),(payload,'identify'),
                              (run.sys.stdin,'isatty'),(run.sys.stdout,'isatty')):
                stack.enter_context(patch.object(obj,name,return_value=True))
            prompt = stack.enter_context(patch.object(run,'operator_start'))
            with self.assertRaisesRegex(RuntimeError, 'left.*110'):
                run.connected(q,ix,plan,execute=True,expected=drive.ref,rs00_v2=True,
                              from_snapshot=True,corrected=True,from_end=True)
            prompt.assert_not_called()
            self.assertEqual((drive.switches,drive.writes,drive.stops),([],0,[]))
            for name,code in [('左臂',110), ('右臂',110), ('腰部',101), ('升降',101), ('头部',0)]:
                self.assertRegex(output.getvalue(), f'{name} 当前状态 .*错误码 {code}')

    def test_complete_17_axis_stream(self):
        self.execute_fake()
        self.assertEqual(self.drive.writes, len(self.q)*4)
        np.testing.assert_array_equal(self.drive.captured,self.q.astype(np.float32))
        self.assertEqual(self.drive.switches, [(g,1) for g in GROUPS]+[(g,0) for g in reversed(GROUPS)])
        self.assertEqual(self.drive.stops, [])
        self.assertTrue(np.all(np.diff(self.log.data['submitted_s'].ravel()) > 0))

    def test_idle_no_motion(self):
        run.idle_loop(self.drive, self.q)
        self.assertEqual((self.drive.writes,self.drive.switches,self.drive.stops),(0,[],[]))

    def test_inspection_remains_available_without_motion(self):
        self.drive.link = lambda *args: 0
        self.drive.unlink = self.drive.cleanup = lambda: None
        with patch.object(run.sys.stdin, 'isatty', return_value=True), \
                patch.object(run, 'GentoRobot', return_value=self.drive), patch.object(run, 'check_ports'), \
                patch.object(run, 'configuration'), patch.object(ctrl, 'request_realtime'), \
                patch.object(run, 'drop_priority'):
            run.connected(self.q, self.ix, self.plan, execute=False, expected=self.drive.ref.copy())
        self.assertEqual((self.drive.writes, self.drive.switches, self.drive.stops), (0, [], []))

    def test_model_inspection_cannot_enable(self):
        with contextlib.ExitStack() as stack:
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            for obj, attr, value in (
                (payload, 'BASE', folder), (payload.sys.stdin, 'isatty', lambda: True),
                (payload, 'link', lambda: self.drive), (payload, 'identify', lambda r: []),
                (run, 'verified_commands', lambda: (self.q,self.ix,self.plan)),
                (run, 'configuration', lambda *args: None),
                (ctrl, 'request_realtime', lambda: None), (run, 'drop_priority', lambda: None)):
                stack.enter_context(patch.object(obj, attr, value))
            self.drive.unlink = self.drive.cleanup = lambda: None
            payload.inspect_034(self.drive.ref)
            summary, = folder.glob('*/summary.json')
            result = json.loads(summary.read_text())
            self.assertTrue(result['model_match'])
            self.assertFalse(result['installation_calibration_verified'])
            self.assertEqual(self.drive.diag, [0]*4)
            self.assertEqual((self.drive.writes,self.drive.switches,self.drive.stops), (0,[],[]))

    def test_common_profile_matches_idle_only(self):
        with patch.object(onsite, 'field', return_value='R'):
            label, expected = onsite.onsite_reference()
        self.assertEqual(label, 'taccap_rs00_open_v042')
        self.drive.ref = ctrl.default_payload().astype(np.float32)
        run.payload_check(self.drive, self.q, expected)
        self.drive.ref[0, 2] *= -1
        with self.assertRaisesRegex(RuntimeError, 'differ'):
            run.payload_check(self.drive, self.q, expected)
        self.assertEqual((self.drive.writes, self.drive.switches, self.drive.diag), (0, [], [0]*4))

    def test_no_payload_no_enable(self):
        self.drive.ref[:] = 0
        with self.assertRaisesRegex(RuntimeError, 'Tool feedback'):
            self.execute_fake()
        self.assertEqual(self.drive.diag, [0]*4)
        self.assertEqual((self.drive.writes,self.drive.switches,self.drive.stops),(0,[],[]))

    def test_wrong_payload_no_enable(self):
        with self.assertRaisesRegex(RuntimeError,'differ'):
            self.execute_fake(self.drive.ref*2.)
        self.assertEqual((self.drive.writes,self.drive.switches,self.drive.stops),(0,[],[]))

    def test_onsite_record_still_requires_match(self):
        left, right = [' '.join(map(str, row)) for row in self.drive.ref]
        with patch.object(onsite, 'field', side_effect=['M',left,right]) as ask:
            label, expected = onsite.onsite_reference()
        self.assertIsNone(label)
        self.assertEqual(ask.call_count, 3)
        np.testing.assert_array_equal(expected, self.drive.ref)
        expected[0,0] += .1
        with self.assertRaisesRegex(RuntimeError,'differ'):
            self.execute_fake(expected)
        self.assertEqual((self.drive.writes,self.drive.switches,self.drive.stops),(0,[],[]))

    def reference_record(self):
        return dict(robot='V3.0_M6SC-696-V4.0', mount='RS00',
                    left_tool=self.drive.ref[0].tolist(), right_tool=self.drive.ref[1].tolist())

    def test_onsite_reject_incomplete_or_nonphysical(self):
        entry = '1 0 0 0 1 0 0 1 0 1'
        for bad in ('', '0.965', entry.replace('1 0 0 0','1 3000 0 0'), entry.replace('1 ', 'nan ',1)):
            with self.subTest(bad=bad), patch.object(onsite, 'field',
                    side_effect=['M',entry,bad]):
                with self.assertRaises(ValueError):
                    onsite.onsite_reference()

    def test_json_id_is_optional_and_only_logged(self):
        base = self.reference_record()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'verified.json'
            for extra, label in (({},None), ({'calibration_id':None},None),
                                 ({'calibration_id':'  '},None), ({'calibration_id':'legacy'},'legacy')):
                with self.subTest(extra=extra):
                    path.write_text(json.dumps({**base, **extra}))
                    np.testing.assert_array_equal(run.reference(path),self.drive.ref)
                    with patch.object(onsite,'field',side_effect=[str(path)]) as ask:
                        logged, expected = onsite.onsite_reference()
                    self.assertEqual(ask.call_count,1)
                    self.assertEqual(logged,label)
                    np.testing.assert_array_equal(expected,self.drive.ref)

    def test_wrong_installation_or_incomplete_json(self):
        base = self.reference_record()
        for missing in base:
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                run.validate_reference({k:v for k,v in base.items() if k != missing})
        for bad in ([], dict(base,robot='other'),dict(base,mount='other'),dict(base,left_tool=[1]),
                    dict(base,right_tool=None),dict(base,installation_calibration_verified=False)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run.validate_reference(bad)

    def test_model_and_feedback_are_not_installation_records(self):
        base = self.reference_record()
        for extra in ({'source':'open gripper model with adapter'}, {'full_model':base},
                      {'tool_dyna':self.drive.ref.tolist()}, {'submitted_parameters':self.drive.ref.tolist()}):
            for label in ({}, {'calibration_id':'legacy'}):
                with self.subTest(fields=extra.keys(), label=label), self.assertRaises(ValueError):
                    run.validate_reference({**base, **extra, **label})

    def test_mistaken_model_can_cancel_before_link(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'export.json'
            path.write_text(json.dumps(dict(source='open gripper model with adapter')))
            with contextlib.ExitStack() as stack:
                for stream in (onsite.sys.stdin, onsite.sys.stdout):
                    stack.enter_context(patch.object(stream,'isatty',return_value=True))
                stack.enter_context(patch.object(onsite.sys,'argv',['onsite_034.py','--execute']))
                stack.enter_context(patch.object(onsite.signal,'signal'))
                stack.enter_context(patch.object(onsite, 'require_rs00_plan'))
                stack.enter_context(patch.object(onsite, 'field', side_effect=[
                    str(path), RuntimeError('cancelled')]))
                connect = stack.enter_context(patch.object(run,'connected'))
                with self.assertRaisesRegex(RuntimeError,'cancelled'):
                    onsite.main()
                connect.assert_not_called()

    def test_start_prompt(self):
        for line, pending, ready, approved in [
                ('SKYE 034\n',False,True,True), ('SKYE 034\n',True,True,False),
                ('SKYE 034\n',False,False,False), ('yes\n',False,True,False),
                ('',False,True,False)]:
            with self.subTest(line=line,pending=pending,ready=ready):
                terminal = io.StringIO(line)
                terminal.isatty = lambda: True
                with patch.object(run.sys,'stdin',terminal), patch.object(ctrl,'operator_stop',return_value=pending), \
                        patch.object(run.select,'select',return_value=([terminal] if ready else [], [], [])):
                    self.assertIs(run.operator_start(),approved)

    def test_group_failure_no_more_writes(self):
        for group in range(4):
            with self.subTest(group=group):
                self.drive = Drive(self.q, self.modeled)
                self.drive.reject = 40 + group
                with self.assertRaisesRegex(RuntimeError, 'failed'):
                    self.execute_fake()
                self.assertEqual(self.drive.writes,self.drive.reject)
                self.assertEqual(self.drive.stops,[0x1b])

    def test_partial_arming(self):
        self.drive.bad_mode = 2
        with self.assertRaisesRegex(RuntimeError,'waist'):
            self.execute_fake()
        self.assertEqual(self.drive.writes,0)
        self.assertEqual(len(self.drive.switches),3)
        self.assertEqual(self.drive.stops,[0x1b])

    def test_corrected_l2_enable_stop_keeps_trigger_frame_without_position_writes(self):
        q, _, _ = revision.build()
        drive = Drive(q, q)
        drive.head = snapshot.HEAD_DEG
        drive.ref = run.default_payload()
        log = run.Log(q, from_snapshot=True, corrected=True)
        # Reproduce the terminal feedback. The timing and controller state
        # in this simulation are synthetic, the incident did not log them.
        def inject(n, groups):
            if n == 3:
                groups[2]['fb_vel'] = [-.0115807056, .0245625973]
                groups[0]['fb']['fb_vel'] = [-.202148438, -.602989197, .0735809356,
                                             -.00694885245, -.237744138, .00102310185, -.0488822944]
                groups[1]['fb']['fb_vel'] = [-.00290679932, -.00618553162, -.00680465717,
                                             .0291137695, .0172073357, .0135200499, .000370788563]
        drive.transition_hook = inject
        with self.assertRaisesRegex(RuntimeError, 'L2 .*[-]0.602989.*±0.5'):
            run._run_stream(drive, log, drive.ref, rs00_v2=True)
        self.assertEqual((drive.switches,drive.stops,drive.writes), ([(0,1)], [0x1b], 0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'halt.npz'
            log.save(path, False, drive.ref)
            with np.load(path, allow_pickle=False) as f:
                self.assertEqual(f['last_phase'], 'enable left arm')
                self.assertIn('L2', str(f['stop_reason']))
                self.assertEqual(f['submitted_s'].shape, (0,4))
                traces = [json.loads(x) for x in f['switch_frames_json']]
                self.assertEqual(len(traces), 3)
                self.assertEqual(traces[-1]['group_id'], 0)
                self.assertTrue(traces[-1]['enabling'])
                self.assertEqual(traces[-1]['feedback']['arms'][0]['fb']['fb_vel'][1], -.602989197)
                self.assertEqual(traces[0]['feedback']['arms'][0]['fb']['fb_vel'][1], 0.)

    def test_switch_speed_channel_order_and_boundary(self):
        rt = ctrl.feedback(self.drive)
        for group, name, idx in [(rt['body'], '腰部转动', 1), (rt['arms'][0]['fb'],'L2',1),
                                 (rt['arms'][1]['fb'],'R7',6)]:
            group['fb_vel'][idx] = .5
            run.guard(rt, run.IDLE, self.q[0], run.ENTRY_TOL)
            group['fb_vel'][idx] = np.nextafter(.5,1.)
            with self.assertRaisesRegex(RuntimeError, name):
                run.guard(rt, run.IDLE, self.q[0], run.ENTRY_TOL)
            group['fb_vel'][idx] = 0.

    def test_both_switch_directions_and_settle(self):
        modes = [0]*4
        serial = None
        for enable in (True, False):
            old, new = int(not enable), int(enable)
            feedback = [(old,old), (old,new), (101 if enable else 109,new), (new,new)]
            observed = []
            def pending(n, parts):
                observed.append(self.clock.now)
                cur, cmd = feedback[min(n-1,3)]
                parts[0]['state'].update(cur=cur,cmd=cmd)
            self.drive.transition_hook = pending
            serial = run.transition(self.drive, modes, 0, enable, self.q[0], serial)
            self.assertGreaterEqual(observed[-1]-observed[3], .28 if enable else .03)
            self.assertEqual(modes, [new,0,0,0])
            self.assertEqual(self.drive.writes, 0)

    def test_switch_timeout(self):
        def stalled(n, parts):
            parts[0]['state']['cur'] = 101
        self.drive.transition_hook = stalled
        with self.assertRaisesRegex(RuntimeError, 'timed out'):
            self.execute_fake()
        self.assertLessEqual(self.drive.switch_frames, 201)
        self.assertEqual(self.drive.switches, [(0,1)])
        self.assertEqual((self.drive.writes,self.drive.stops), (0,[0x1b]))

    def test_switch_regression(self):
        def regress(n, parts):
            if n == 2:
                parts[0]['state']['cur'] = 101
        self.drive.transition_hook = regress
        with self.assertRaisesRegex(RuntimeError, 'unexpected transition'):
            self.execute_fake()
        self.assertEqual(self.drive.switch_frames, 2)
        self.assertEqual((self.drive.writes,self.drive.stops), (0,[0x1b]))

    def test_other_group_error_during_csp_wait(self):
        def fault(n, parts):
            if n == 9:
                parts[3]['state']['err'] = 110
        self.drive.transition_hook = fault
        with self.assertRaisesRegex(RuntimeError, 'lift.*110'):
            self.execute_fake()
        self.assertEqual(self.drive.switch_frames, 9)
        self.assertEqual((self.drive.writes,self.drive.stops), (0,[0x1b]))

    def test_cancel_during_csp_wait(self):
        self.drive.transition_hook = lambda n, parts: None
        with patch.object(ctrl, 'operator_stop', lambda: self.drive.switch_frames >= 5):
            with self.assertRaisesRegex(RuntimeError, 'Operator cancelled'):
                self.execute_fake()
        self.assertEqual(self.drive.switches, [(0,1)])
        self.assertEqual((self.drive.writes,self.drive.stops), (0,[0x1b]))

    def test_frozen_entry_no_requests(self):
        def freeze():
            self.drive.freeze = 0
        with patch.object(ctrl, 'verify_realtime', freeze):
            with self.assertRaisesRegex(RuntimeError,'Stale feedback'):
                self.execute_fake()
        self.assertEqual((self.drive.writes,self.drive.switches,self.drive.stops), (0,[],[]))

    def test_missed_deadline(self):
        self.drive.late = 2
        with self.assertRaisesRegex(RuntimeError,'deadline'):
            self.execute_fake()
        self.assertEqual(self.drive.writes,3)
        self.assertEqual(self.drive.stops,[0x1b])

    def test_lift_drive_fault(self):
        self.drive.fault = 20
        with self.assertRaisesRegex(RuntimeError,'110'):
            self.execute_fake()
        self.assertEqual(self.drive.writes,80)
        self.assertEqual(self.drive.stops,[0x1b])

    def test_repeated_frames(self):
        self.drive.freeze = 20
        with self.assertRaisesRegex(RuntimeError,'Stale feedback'):
            self.execute_fake()
        self.assertEqual(self.drive.writes,80)
        self.assertEqual(self.drive.stops,[0x1b])

    def test_edited_plan_no_enable(self):
        edited = self.q.copy()
        edited[42,0] += 1
        edited.flags.writeable = False
        self.log = run.Log(edited)
        with self.assertRaises(ValueError):
            self.execute_fake()
        self.assertEqual((self.drive.writes,self.drive.switches,self.drive.stops),(0,[],[]))
