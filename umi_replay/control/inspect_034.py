"""Idle-only checks for episode 034. Does not switch modes or command positions."""
from configparser import ConfigParser
import hashlib
import os
import sys
import time

import numpy as np

from umi_replay.control import controller as ctrl
from umi_replay.planning import snapshot_034 as snapshot
from umi_replay.grippers.replay_payload import stable_payload
from umi_replay.control.skye import GentoRobot, INI, check
from umi_replay.planning.plan_034 import DT, VMAX, AMAX, build, model_check

IDLE = (ctrl.IDLE,)*4
START_TOL = np.array([.25, .1, .1] + [.25]*14)
STILL_SPEED = np.full(16, 1.1)
STILL_SPEED.setflags(write=False)
SPEED_AXES = ('腰部俯仰', '腰部转动', *(f'{s}{i}' for s in 'LR' for i in range(1, 8)))
COMMAND_HASH = '357a36f3d0f1aef3044bfca3a7f3a8c5aed0e67f3b7ea7f6e55fe14eedc2bd98'


def verified_commands():
    q, ix, plan = build()
    if hashlib.sha256(q.tobytes()).hexdigest() != COMMAND_HASH:
        raise ValueError('Path differs from checked samples')
    return q, ix, plan


def configuration(robot, q, ix, plan):
    ctrl.check_parameters(robot)
    rc, subname = robot.param_get_string('R.BASIC.SubName')
    check(rc, 'controller model')
    print('Controller', subname)
    if subname != 'V3.0_M6SC-696-V4.0' or robot.get_controller_version() != '00040701':
        raise RuntimeError('Unexpected hardware model or version')
    cfg = ConfigParser(interpolation=None)
    with INI.open() as stream:
        cfg.read_file(stream)
    for i, part in enumerate(('R.L.L0', 'R.B.L0.BASIC', 'R.B.L1.BASIC')):
        for key in ('LimitNeg', 'LimitPos', 'VelMax', 'AccMax'):
            name = part+'.'+key
            rc, live = robot.param_get_float(name)
            check(rc, name)
            if not np.isclose(live, cfg.getfloat(part, key), atol=1e-5, rtol=0):
                raise RuntimeError(f'{name} differs from model')
            if (key == 'VelMax' and VMAX[i] >= .1*live) or (key == 'AccMax' and AMAX[i] >= .1*live):
                raise RuntimeError(f'{name} insufficient')
    model_check(robot, q, ix, plan)


def guard(rt, modes, target, tolerance, speed_limit=STILL_SPEED, *, from_snapshot=False):
    """Check steady modes, or an explicit raw (current, commanded) pair during a switch."""
    groups = [*rt['arms'], rt['body'], rt['lift'], rt['head']]
    for name, item, mode in zip(('left','right','waist','lift','head'), groups, (*modes, ctrl.IDLE), strict=True):
        state = item['state']
        pair = mode if isinstance(mode, tuple) else (mode, mode)
        if state['err'] or (state['cur'], state['cmd']) != pair:
            raise RuntimeError(f'{name} unexpected state {state}, expected {mode}')
    # The two trajectories were checked with different, fixed head positions.
    # Never infer a reference from the live feedback.
    head = np.asarray(rt['head']['fb_pos'])
    reference, head_tol = (snapshot.HEAD_DEG, snapshot.HEAD_TOL) if from_snapshot else ((0., 0.), .1)
    if head.shape != (2,) or not np.all(np.abs(head-reference) <= head_tol):
        raise RuntimeError(f'Unexpected head position {head}, expected {reference} ±{head_tol} deg')
    if (rt['body']['unused'] != [0.]*4 or rt['lift']['unused'] != [0.]):
        raise RuntimeError('Unexpected inactive waist/lift slots')
    left, right = [a['fb'] for a in rt['arms']]
    actual = np.array(rt['lift']['fb_pos'] + rt['body']['fb_pos'] + left['fb_pos'] + right['fb_pos'])
    speed = np.array(rt['body']['fb_vel'] + left['fb_vel'] + right['fb_vel'])
    if actual.shape != (17,) or speed.shape != (16,):
        raise RuntimeError(f'Invalid feedback dimensions: position {actual.shape}, speed {speed.shape}')
    if not np.all(abs(speed) <= speed_limit):
        j = int(np.flatnonzero(~(abs(speed) <= speed_limit))[0])
        limit = np.broadcast_to(speed_limit, speed.shape)[j]
        if not np.isfinite(speed[j]):
            raise RuntimeError(f'Invalid speed feedback {SPEED_AXES[j]} {speed[j]}')
        raise RuntimeError(f'{SPEED_AXES[j]} 反馈速度 {speed[j]:+.6f}°/s，程序允许 ±{limit:g}°/s，'
                           f'该轴位置偏差 {actual[j+1]-target[j+1]:+.6f}°，反馈帧 {rt["frame_serial"]}')
    if not np.all(abs(actual-target) <= tolerance):
        index = (abs(actual-target)/tolerance).argmax()
        raise RuntimeError(f'Tracking error axis {index} (lift, pitch, yaw, left, right), '
                           f'actual {actual[index]}, expected {target[index]} ±{tolerance[index]}')
    return actual, speed


def check_idle(robot, start, *, from_snapshot=False):
    for group, count in enumerate((7, 7, 3, 6, 2)):
        rc, errors = robot.get_servo_error_codes(group)
        check(rc, f'servo status {group}')
        if errors.splitlines() != [f'J{i}: 0x0000 - No error' for i in range(1, count+1)]:
            raise RuntimeError(f'Group {group} servo errors: {errors}')
    first = ctrl.feedback(robot)
    before, _ = guard(first, IDLE, start, START_TOL, from_snapshot=from_snapshot)
    static = robot.get_sg_dict()
    time.sleep(.12)
    latest = ctrl.feedback(robot, first['frame_serial'])
    measured, _ = guard(latest, IDLE, start, START_TOL, from_snapshot=from_snapshot)
    sg = robot.get_sg_dict()
    if (sg['frame_serial'] == static['frame_serial'] or abs(before[0]-measured[0]) > .05 or
            any(x['get']['low_speed_flag'] != 1 for x in (*sg['arms'], sg['body'])) or
            any(x['get']['traj_state'] != 0 for x in (*sg['arms'], sg['body'], sg['lift']))):
        raise RuntimeError('Cannot confirm idle')
    print('Idle position [mm, degrees]', measured.round(4))
    print('Drive error checks passed, max start error mm/deg',
          abs(measured[0]-start[0]), abs(measured[1:]-start[1:]).max())
    return np.array([arm['set']['tool_dyna'] for arm in sg['arms']])


def check_timing(robot, start, count=3000):
    serial = None
    elapsed = np.zeros(count)
    pos = np.zeros((count, 17))
    origin = time.monotonic() + DT
    for i in range(count):
        deadline = origin+i*DT
        wake = ctrl.wait_tick(deadline)
        if ctrl.operator_stop():
            raise RuntimeError('Idle check interrupted')
        frame = ctrl.feedback(robot, serial, fresh_by=deadline+ctrl.DEADLINE_S)
        serial = frame['frame_serial']
        pos[i], _ = guard(frame, IDLE, start, START_TOL)
        elapsed[i] = ctrl.check_deadline(deadline, wake, i*DT, 'idle feedback')
    print(f'Idle {count} samples, peak delay {elapsed.max()*1000:.3f} ms. '
          f'Lift excursion {np.ptp(pos[:,0]):.4f} mm')
    if np.ptp(pos[:, 0]) > .05:
        raise RuntimeError('Lift drift')


def drop_priority():
    flags = os.sched_getscheduler(0) & os.SCHED_RESET_ON_FORK
    os.sched_setscheduler(0, os.SCHED_OTHER | flags, os.sched_param(0))


def main():
    if not sys.stdin.isatty():
        raise RuntimeError('Needs a terminal for cancellation')
    q, ix, plan = verified_commands()
    robot = GentoRobot(precision=6)
    linked = realtime = False
    try:
        if robot.link(6, 6, 7, 190) < 0:
            raise RuntimeError('Link failed')
        linked = True
        configuration(robot, q, ix, plan)
        dynamics = check_idle(robot, q[0])
        print('Tool dynamics (static feedback)', dynamics)
        ctrl.request_realtime()
        realtime = True
        check_timing(robot, q[0])
        ctrl.verify_realtime()
        after = check_idle(robot, q[0])
        if not stable_payload(dynamics, after):
            print('BLOCKED: no stable positive tool mass for both arms. No motion.')
            return 2
        print('Idle checks complete. Verify tool calibration independently. No motion.')
        return 0
    finally:
        try:
            if linked:
                robot.unlink()
            robot.cleanup()
        finally:
            if realtime:
                drop_priority()


if __name__ == '__main__':
    raise SystemExit(main())
