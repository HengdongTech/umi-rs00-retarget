"""Skye v2.0 at the locked 034 start. Only sync the installed Apex RS00 profile.

No mode, motion, TCP, fault or persistent controller writes. By default offline.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

from umi_replay.grippers import rs00_payload as cfg
from umi_replay.planning import snapshot_034 as plan
from umi_replay.control.control_034 import check_tool_frames, check_v2_binding
from umi_replay.grippers.replay_payload import bundled_profile, default_payload
from umi_replay.kinematics.robot_description import V2_034_MODEL_SHA256, require_v2_034_model


BACKUP = cfg.BASE/'backup_v2_034_1798549779439332468/before.json'
BACKUP_HASH = '2af68a890e643a02824d87341c57b7b77ee97b02b5602a5843e285927d5ecb26'
APEX = Path.home()/'.tj_config/apex-core/generated/current/robot_control.yaml'
TCP = np.zeros((2, 6))


def inputs():
    q, _, _ = plan.build()
    target = default_payload()
    check_v2_binding(q, target, from_snapshot=True)
    result = subprocess.check_output([
        sys.executable, '-B', '-c',
        'import json; from umi_replay.kinematics import rs00_model, robot_description as rd; '
        'print(json.dumps(rs00_model.model_dynamics(rd.URDF)))'
    ], cwd=cfg.ROOT)
    computed = json.loads(result)
    profile = bundled_profile()
    if computed['urdf_sha256'] != V2_034_MODEL_SHA256 or profile['order'] != cfg.ORDER:
        raise ValueError('Unexpected model or field order')
    for side in ('left_tool','right_tool'):
        np.testing.assert_allclose(computed[side], profile['full_model'][side], rtol=0, atol=1e-11)
    raw = BACKUP.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BACKUP_HASH:
        raise ValueError('Backup changed')
    before = json.loads(raw)
    original = np.asarray(before['tool_dyna'])
    cfg.verify(before, original, TCP)
    check_apex(target)
    return q[0], original, target


def check_apex(target):
    params = yaml.safe_load(APEX.read_text())['/**']['ros__parameters']
    if (params['robot_ip'] != '6.6.7.190' or
            not np.array_equal([params['left_tool'], params['right_tool']], target)):
        raise ValueError('Apex and the RS00 profile differ')


def matches(reading, expected):
    # SDK precision 12, controller wire values are float32.
    return (np.shape(reading) == np.shape(expected) and
            np.allclose(reading, np.float32(expected), atol=5.1e-13, rtol=0))


def confirm(robot, start, expected, path):
    status = cfg.snapshot(robot, start, from_snapshot=True)
    cfg.save(path, status)
    cfg.verify(status, expected, TCP)
    if (not matches(status['tool_dyna'], expected)
            or not matches(status['internal'], expected[:, cfg.DIAGNOSTIC])):
        raise RuntimeError('Precision check failed')


def check_before_write(robot, start, expected):
    cfg.fresh(robot, start, from_snapshot=True)
    check_tool_frames(robot)
    if not matches(cfg.read_static(robot), expected):
        raise RuntimeError('Configuration changed before submission')


def sync(robot, folder, start, original, target):
    require_v2_034_model()
    if (not np.array_equal(target, default_payload()) or
            not np.array_equal(start, plan.readings()[1]['measured']) or
            not np.array_equal(original, json.loads(BACKUP.read_bytes())['tool_dyna'])):
        raise ValueError('Unrecognized sync request')
    if matches(cfg.read_static(robot), target):
        confirm(robot, start, target, folder/'unchanged.json')
        return
    confirm(robot, start, original, folder/'before.json')
    cfg.save(folder/'profile.json', bundled_profile())
    expected = original.copy()
    submitted = []
    try:
        for arm in (0, 1):
            require_v2_034_model()
            check_apex(target)
            check_before_write(robot, start, expected)
            submitted.append(arm)
            cfg.submit(robot, arm, target[arm], start, from_snapshot=True)
            expected[arm] = target[arm]
            confirm(robot, start, expected, folder/('left.json' if arm == 0 else 'after.json'))
    except BaseException:
        # Never reset to zero. Do not touch an unknown, unstable or active state.
        time.sleep(.15)
        for arm in reversed(submitted):
            live = cfg.read_static(robot)
            if live.shape != (2,10) or not matches(live[1-arm], expected[1-arm]):
                raise RuntimeError('Other arm changed. Manual inspection required.')
            if not matches(live[arm], original[arm]):
                if not matches(live[arm], target[arm]):
                    raise RuntimeError('Unexpected load. Manual inspection required.')
                confirm(robot, start, live, folder/f'rollback_check_{arm}.json')
                check_before_write(robot, start, live)
                cfg.submit(robot, arm, original[arm], start, from_snapshot=True)
            expected[arm] = original[arm]
        confirm(robot, start, original, folder/'restored.json')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--verify', action='store_true', help='空闲复核，不写入负载')
    modes.add_argument('--sync-idle', action='store_true', help='仅在匹配备份的空闲状态下同步左右 ToolD')
    args = parser.parse_args()
    start, original, target = inputs()
    print('原备份与目标质量 kg', original[:,0], target[:,0], flush=True)
    if not (args.verify or args.sync_idle):
        return
    folder = cfg.BASE / f'v2_034_{"sync" if args.sync_idle else "verify"}_{time.time_ns()}'
    print('记录目录', folder, flush=True)
    robot = cfg.link()
    try:
        if args.sync_idle:
            sync(robot, folder, start, original, target)
        else:
            confirm(robot, start, target, folder/'verified.json')
        print('两臂静态与内部负载已核对，ToolK 保持零偏置。未切换模式。')
    finally:
        try:
            robot.unlink()
        finally:
            robot.cleanup()


if __name__ == '__main__':
    main()
