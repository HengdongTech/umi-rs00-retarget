"""Idle configuration protocol tests using an in-memory receiver."""
import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from umi_replay.grippers import rs00_payload as cfg
from umi_replay.grippers import sync_034_payload as v2


class Receiver:
    def __init__(self):
        self.calls=[]
        self.values=np.zeros((2,10))
        self.reject=None

    def runtime_set_tool_d(self,a,packet):
        self.calls.append(a)
        if a==self.reject:
            return -1
        self.values[a]=np.float32(packet)
        return 0

    def get_sg_dict(self):
        return dict(arms=[{'set':{'tool_dyna':row.tolist()}} for row in self.values])

    def snapshot(self,*args):
        return dict(tool_dyna=self.values.tolist(),internal=self.values[:,cfg.DIAGNOSTIC].tolist(),
                    tool_kine=[[0.]*6,[0.]*6])


class TestPayload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config,cls.d=cfg.model()

    def setUp(self):
        self.r=Receiver()
        stack=contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.folder=Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(cfg,'snapshot',self.r.snapshot))
        stack.enter_context(patch.object(cfg,'fresh',return_value=10))
        stack.enter_context(patch.object(cfg.time,'sleep',return_value=None))

    def configure(self):
        with patch.object(cfg, 'require_rs00_plan'):
            cfg.apply_idle(self.r,None,self.r.snapshot(),self.d,self.folder)

    def test_changed_urdf_blocks_apply_before_connection(self):
        with patch.object(cfg.sys, 'argv', ['rs00_payload.py', 'apply-idle']), \
                patch.object(cfg, 'model') as recalculate, patch.object(cfg, 'link') as link:
            with self.assertRaisesRegex(RuntimeError, 'RS00'):
                cfg.main()
            recalculate.assert_not_called()
            link.assert_not_called()

    def test_direct_apply_rejects_active_model_before_any_write(self):
        with self.assertRaisesRegex(RuntimeError, 'RS00'):
            cfg.apply_idle(self.r, None, self.r.snapshot(), self.d, self.folder)
        self.assertEqual(self.r.calls, [])
        self.assertFalse(self.r.values.any())

    def test_offline_model_still_uses_legacy_urdf(self):
        from umi_replay.kinematics.robot_description import LEGACY_RS00_URDF, URDF
        self.assertNotEqual(URDF.resolve(), LEGACY_RS00_URDF.resolve())
        self.assertEqual(self.config['project_urdf_sha256'], cfg.URDF_DIGEST)
        np.testing.assert_array_equal(self.d[:, 0], [.965, .965])

    def test_apply_and_no_repeat(self):
        self.configure()
        self.configure()
        self.assertEqual(self.r.calls,[0,1])
        cfg.verify(self.r.snapshot(),self.d,np.zeros((2,6)))

    def test_no_overwrite(self):
        self.r.values[0,0]=.734
        with self.assertRaisesRegex(RuntimeError,'No overwrite'):
            self.configure()
        self.assertEqual(self.r.calls,[])

    def test_partial_failure(self):
        self.r.reject=1
        with self.assertRaisesRegex(RuntimeError,'ToolD failed'):
            self.configure()
        self.assertEqual(self.r.calls,[0,1,0])
        self.assertFalse(self.r.values.any())

    def test_reconcile_exact_left_readback(self):
        self.r.values[:]=np.float32(cfg.first_readback(self.d))
        self.configure()
        self.assertEqual(self.r.calls,[0,1])
        cfg.verify(self.r.snapshot(),self.d,np.zeros((2,6)))

    def test_recovery_rejected_right_restores_both(self):
        self.r.values[:]=np.float32(cfg.first_readback(self.d))
        self.r.reject=1
        with self.assertRaisesRegex(RuntimeError,'ToolD failed'):
            self.configure()
        self.assertFalse(self.r.values.any())

    def test_internal_disagreement(self):
        self.r.values[:]=self.d
        saved=self.r.snapshot()
        saved['internal'][1][2]=0.
        with self.assertRaisesRegex(RuntimeError,'Internal'):
            cfg.verify(saved,self.d,saved['tool_kine'])

    def test_change_mode_prevents_writes(self):
        with patch.object(cfg,'fresh',side_effect=RuntimeError('mode changed')):
            with self.assertRaisesRegex(RuntimeError,'mode changed'):
                self.configure()
        self.assertEqual(self.r.calls,[])


class TestV2Sync(unittest.TestCase):
    def setUp(self):
        self.r = Receiver()
        self.start = np.array(v2.plan.readings()[1]['measured'])
        self.original = np.array(json.loads(v2.BACKUP.read_text())['tool_dyna'])
        self.r.values[:] = self.original
        self.target = cfg.default_payload()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(cfg, 'snapshot', side_effect=lambda *a,**k:self.r.snapshot()))
        self.fresh = stack.enter_context(patch.object(cfg, 'fresh', return_value=5))
        stack.enter_context(patch.object(cfg.time, 'sleep'))
        stack.enter_context(patch.object(v2, 'check_tool_frames'))
        self.apex = stack.enter_context(patch.object(v2, 'check_apex'))

    def sync(self):
        v2.sync(self.r, self.folder, self.start, self.original, self.target)

    def test_complete_and_idempotent(self):
        self.sync()
        self.sync()
        self.assertEqual(self.r.calls, [0,1])
        self.assertTrue(v2.matches(self.r.values, self.target))
        self.assertTrue(all(c.kwargs['from_snapshot'] for c in self.fresh.call_args_list))
        self.assertTrue((self.folder/'after.json').exists())

    def test_restore_nonzero_previous_values_on_second_arm_rejection(self):
        self.r.reject = 1
        with self.assertRaisesRegex(RuntimeError, 'ToolD failed'):
            self.sync()
        self.assertEqual(self.r.calls, [0,1,0])
        self.assertTrue(v2.matches(self.r.values, self.original))
        self.assertTrue((self.folder/'restored.json').exists())

    def test_unexpected_original_blocks_both(self):
        self.r.values[1,8] = 0.
        with self.assertRaises(RuntimeError):
            self.sync()
        self.assertEqual(self.r.calls, [])

    def test_unknown_target_blocks_both(self):
        self.target[0,0] += .001
        with self.assertRaises(ValueError):
            self.sync()
        self.assertEqual(self.r.calls, [])

    def test_mode_change_blocks_both(self):
        self.fresh.side_effect = RuntimeError('mode changed')
        with self.assertRaises(RuntimeError):
            self.sync()
        self.assertEqual(self.r.calls, [])

    def test_apex_change_after_first_arm(self):
        self.apex.side_effect = [None, ValueError('Apex changed')]
        with self.assertRaises(ValueError):
            self.sync()
        self.assertEqual(self.r.calls, [0,0])
        self.assertTrue(v2.matches(self.r.values, self.original))

    def test_unknown_concurrent_values_are_not_overwritten(self):
        def interfere(robot, *args, **kwargs):
            if robot.calls:
                robot.values[1,1] += .5
            return robot.snapshot()
        with patch.object(cfg, 'snapshot', side_effect=interfere), self.assertRaises(RuntimeError):
            self.sync()
        self.assertEqual(self.r.calls, [0])
