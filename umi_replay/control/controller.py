"""Operator-gated Gento 4.7.1 arm position streaming. No gripper interface."""
import os
import re
import subprocess
from umi_replay.grippers.replay_payload import default_payload, require_payload, stable_payload
import select
import sys
import time

import numpy as np

from umi_replay.control.skye import GentoRobot, ROOT, LIFT, SEEDS, arm_params, check, solve, forward_tcp
from umi_replay.control.pacing import request_realtime, verify_realtime
from umi_replay.kinematics.robot_description import require_rs00_plan
from PYTHON_SDK.GentoRobot import FXObjMask, FXStateType, ROBOT_RT

IDLE = FXStateType.FX_STATE_IDLE
POSITION = FXStateType.FX_STATE_POSITION
ARMS = FXObjMask.OBJ_ARM0_FLAG | FXObjMask.OBJ_ARM1_FLAG
START_TOL = 0.25
TRACK_TOL = 0.75
MAX_COMMAND_SPEED = 7.0  # Degrees per second for the checked position plans.
DEADLINE_S = .005
FEEDBACK_POLL_S = .00025


def motion_feedback(raw, *, torques=False):
    """Copy SDK feedback once. Avoid formatting unrelated sensors on each tick."""
    rt = ROBOT_RT.from_buffer_copy(raw)

    def state(s):
        return dict(cur=s.m_CurState, cmd=s.m_CmdState, err=s.m_ERRCode)

    data = dict(
        frame_serial=rt.m_RT_FrameSerial,
        pdo_state=rt.m_DEVICE.m_DEVICE_FBK_Pdo_State[:3],
        arms=[dict(state=state(a.m_ARM_State),
                   fb=dict(fb_pos=a.m_ARM_OUT.m_ARM_FBK_Joint_Pos[:7],
                           fb_vel=a.m_ARM_OUT.m_ARM_FBK_Joint_Vel[:7],
                           cmd_pos=a.m_ARM_OUT.m_ARM_FBK_Joint_Cmd[:7],
                           input_pos=a.m_ARM_IN.m_ARM_CMD_Joint_Pos[:7]))
              for a in rt.m_ARMS],
        head=dict(state=state(rt.m_HEAD.m_HEAD_State),
                  fb_pos=rt.m_HEAD.m_HEAD_OUT.m_HEAD_FBK_Joint_Pos[:2]),
        body=dict(state=state(rt.m_BODY.m_BODY_State),
                  fb_vel=rt.m_BODY.m_BODY_OUT.m_BODY_FBK_Joint_Vel[:2],
                  unused=rt.m_BODY.m_BODY_OUT.m_BODY_FBK_Joint_Pos[2:],
                  fb_pos=rt.m_BODY.m_BODY_OUT.m_BODY_FBK_Joint_Pos[:2]),
        lift=dict(state=state(rt.m_LIFT.m_LIFT_State),
                  unused=rt.m_LIFT.m_LIFT_OUT.m_LIFT_FBK_Joint_Pos[1:],
                  fb_pos=rt.m_LIFT.m_LIFT_OUT.m_LIFT_FBK_Joint_Pos[:1]))
    if torques:
        for arm, packet in zip(data['arms'], rt.m_ARMS, strict=True):
            out = packet.m_ARM_OUT
            arm['fb'].update(fb_sensor=out.m_ARM_FBK_Joint_SensorTor[:7],
                             fb_ext_torque=out.m_ARM_FBK_Joint_ExternalTorEst[:7],
                             fb_gravity_torque=out.m_ARM_FBK_Joint_GravityTor[:7])
    return data


def check_parameters(robot):
    if robot.get_robot_type() != 'GentoSkye':
        raise RuntimeError('Controller is not GentoSkye')
    version = robot.get_controller_version()
    print('Controller version', version)
    if version[:6] != '000407' or robot.get_sdk_version() != '00040701':
        raise RuntimeError('Unexpected controller or SDK version')
    if [robot.get_ctrl_obj_dof(i) for i in range(5)] != [7, 7, 2, 2, 1]:
        raise RuntimeError('Unexpected number of joints')
    robot.kine_log_level(0)
    for a in (0, 1):
        check(robot.init_single_arm_config(a), f'arm {a} controller kinematics')
        expected = arm_params(a)
        for j, row in enumerate(expected['PNVA'][:7]):
            for key, value in zip(('LimitPos', 'LimitNeg', 'VelMax', 'AccMax'), row):
                name = f'R.A{a}.L{j}.BASIC.{key}'
                rc, live = robot.param_get_float(name)
                check(rc, name)
                if not np.isclose(live, value, atol=1e-4):
                    raise RuntimeError(f'{name} differs from plan: {live} vs {value}')
        for quadrant, row in zip(('PP', 'NP', 'NN', 'PN'), expected['BOUND']):
            for i, value in enumerate(row):
                name = f'R.A{a}.CTRL.BD67{quadrant}{i}'
                rc, live = robot.param_get_float(name)
                check(rc, name)
                if not np.isclose(live, value, atol=1e-5):
                    raise RuntimeError(f'Wrist limits differ at {name}')


def check_config(robot, poses, joints, seeds):
    check_parameters(robot)
    if seeds is None:
        if not np.allclose(forward_tcp(robot, joints), poses, atol=.001, rtol=0):
            raise RuntimeError('Live FK differs from the collision-checked path')
    elif not np.allclose(solve(robot, poses, seeds), joints, atol=.01, rtol=0):
        raise RuntimeError('Live IK differs from the collision-checked plan')


def checked_snapshot(raw, on_change):
    """Detect reads overlapping an SDK buffer update (RobotCtrl.cpp, DoRecv).

    Require adjacent matching copies. Check the earlier sample too, before
    accepting a newer one. Never retry a failed guard. Matching reads cannot
    rule out every producer race.
    """
    first, second = bytes(raw), bytes(raw)
    if first != second:
        third = bytes(raw)
        for candidate in ((first,) if second == third else (first, second, third)):
            interim = motion_feedback(candidate, torques=True)
            if interim['pdo_state'] != [2, 2, 2]:
                raise RuntimeError('Incomplete PDO during RT update')
            on_change(interim)
        if second != third:
            raise RuntimeError('SDK 反馈连续变化，未取得一致快照')
    return motion_feedback(second, torques=True)


def _read_feedback(robot, on_change=None):
    if robot.check_link_state() != 1:
        raise RuntimeError('SDK communication lost')
    raw = getattr(robot, 'rt', None)
    if raw is None:
        rt = robot.get_rt_dict()
    elif on_change is None:
        rt = motion_feedback(raw)
    else:
        rt = checked_snapshot(raw, on_change)
    if rt['pdo_state'] != [2, 2, 2]:
        raise RuntimeError(f"Incomplete feedback: PDO {rt['pdo_state']}")
    return rt


def feedback(robot, previous=None, *, fresh_by=None, on_change=None):
    rt = _read_feedback(robot, on_change)
    if rt['frame_serial'] != previous:
        return rt
    if fresh_by is None:
        raise RuntimeError(f'Stale feedback: repeated frame {previous}')

    # Only retry a repeated frame. The original cycle deadline still applies.
    while (remaining := fresh_by - time.monotonic()) > 0:
        time.sleep(min(FEEDBACK_POLL_S, remaining))
        if operator_stop():
            raise RuntimeError('Operator stopped while waiting for fresh feedback')
        if time.monotonic() >= fresh_by:
            break
        rt = _read_feedback(robot, on_change)
        if rt['frame_serial'] != previous and time.monotonic() < fresh_by:
            return rt
    raise RuntimeError(f'Stale feedback: no new frame after {previous} by cycle deadline')


def guard(rt, modes, target, tolerance, stationary=False):
    components = [*rt['arms'], rt['body'], rt['lift'], rt['head']]
    for component, expected in zip(components, [*modes, IDLE, IDLE, IDLE]):
        s = component['state']
        if s['err'] or s['cur'] != expected or s['cmd'] != expected:
            raise RuntimeError(f'Unexpected state or fault: {s}, expected {expected}')
    if not abs(rt['lift']['fb_pos'][0] - LIFT) <= 1.:
        raise RuntimeError('Lift must be at 659.942 ± 1 mm')
    for part in ('body', 'head'):
        if not np.all(np.abs(rt[part]['fb_pos'][:2]) <= .1):
            raise RuntimeError(f'{part} must be at zero within 0.1 degrees')
    actual = np.array([a['fb']['fb_pos'] for a in rt['arms']])
    speed = np.array([a['fb']['fb_vel'] for a in rt['arms']])
    if actual.shape != (2, 7) or not np.isfinite(actual).all():
        raise RuntimeError('Invalid arm feedback')
    check_error(actual, target, tolerance)
    if not np.all(np.abs(speed) <= (0.5 if stationary else 20.)):
        raise RuntimeError('Unexpected arm velocity')
    return actual


def check_error(actual, target, tolerance):
    error = np.abs(actual - target)
    if not np.all(error <= tolerance):
        a, j = np.unravel_index(error.argmax(), error.shape)
        raise RuntimeError(f'Joint error arm {a} J{j+1} {error[a,j]:.5f} > {tolerance} deg, '
                           f'target {target[a,j]:.5f}, measured {actual[a,j]:.5f}')


class Trace:
    """Allocate before enabling. Store host monotonic times in seconds."""
    def __init__(self, commands):
        n = len(commands)
        self.size = 0
        self.data = dict(target=commands, serial=np.zeros(n, dtype=np.int64),
                         read_s=np.zeros(n), sent_s=np.full((n, 2), np.nan))
        for key in ('fb_pos', 'fb_vel', 'cmd_pos', 'input_pos'):
            self.data[key] = np.full((n, 2, 7), np.nan)

    def record(self, index, rt, read_s):
        self.data['read_s'][index] = read_s
        self.data['serial'][index] = rt['frame_serial']
        for key in ('fb_pos', 'fb_vel', 'cmd_pos', 'input_pos'):
            for arm in (0, 1):
                self.data[key][index, arm] = rt['arms'][arm]['fb'][key]
        self.size = index + 1


def preflight(robot, start):
    for arm in (0, 1):
        rc, codes = robot.get_servo_error_codes(arm)
        check(rc, 'Read servo errors')
        if codes.splitlines() != [f'J{i}: 0x0000 - No error' for i in range(1, 8)]:
            raise RuntimeError(f'Arm {arm} unexpected servo status: {codes}')
    first = feedback(robot)
    time.sleep(.03)
    rt = feedback(robot, first['frame_serial'])
    print('Measured lift, torso and head', rt['lift']['fb_pos'][0],
          rt['body']['fb_pos'][:2], rt['head']['fb_pos'][:2])
    measured = np.array([a['fb']['fb_pos'] for a in rt['arms']])
    print('Measured arm joints (degrees)\n', measured)
    print('Required minus measured (degrees)\n', (start - measured).round(3))
    for frame in (first, rt):
        guard(frame, [IDLE, IDLE], start, START_TOL, stationary=True)


def operator_stop():
    return bool(select.select([sys.stdin], [], [], 0)[0])


def wait_tick(deadline):
    # Wake early so normal scheduler jitter is absorbed before sampling.
    remaining = deadline - time.monotonic()
    if remaining > .002:
        time.sleep(remaining - .002)
    while time.monotonic() < deadline:
        pass
    return time.monotonic()


def check_deadline(deadline, wake, tick, stage):
    late = time.monotonic() - deadline
    if late > DEADLINE_S:
        raise RuntimeError(f'Command deadline missed at {tick:.3f}s ({stage}), '
                           f'wake delay {(wake-deadline)*1000:.3f} ms, '
                           f'total delay {late*1000:.3f} ms')
    return late


def timing_check(robot, start, count=1000):
    """Check pacing with live feedback and motors idle before enabling either arm."""
    origin = time.monotonic()
    serial = None
    peak = 0.
    for i in range(1, count + 1):
        tick = i * .010
        deadline = origin + tick
        wake = wait_tick(deadline)
        if operator_stop():
            raise RuntimeError('Timing check cancelled before enabling position mode')
        rt = feedback(robot, serial, fresh_by=deadline + DEADLINE_S)
        serial = rt['frame_serial']
        guard(rt, [IDLE, IDLE], start, START_TOL, stationary=True)
        peak = max(peak, check_deadline(deadline, wake, tick, 'idle timing test'))
    print(f'Idle timing test: {count} cycles, peak delay {peak*1000:.3f} ms')


def stream(robot, ticks, commands, trace=None):
    """Fail closed on missed deadlines. Never skip ahead to catch up."""
    # Recheck after operator input, before entering the armed stop handler.
    require_rs00_plan()
    try:
        modes = [IDLE, IDLE]
        for arm in (0, 1):
            if operator_stop():
                raise RuntimeError('Operator stopped replay')
            check(robot.switch_to_position_mode(arm, 2000, 10., 10.), 'position mode')
            modes[arm] = POSITION
            time.sleep(.03)
            rt = feedback(robot)
            guard(rt, modes, commands[0], START_TOL, stationary=True)
        serial = rt['frame_serial']
        origin = time.monotonic() + .01
        peak_error = 0.
        for index, (tick, command) in enumerate(zip(ticks, commands)):
            deadline = origin + tick
            wake = wait_tick(deadline)
            if operator_stop():
                raise RuntimeError('Operator stopped replay')
            rt = feedback(robot, serial, fresh_by=deadline + DEADLINE_S)
            serial = rt['frame_serial']
            if trace is not None:
                trace.record(index, rt, time.monotonic())
            previous = commands[max(0, index-1)]
            actual = guard(rt, modes, previous, TRACK_TOL)
            peak_error = max(peak_error, np.max(np.abs(actual - previous)))
            if index:
                dt = tick - ticks[index-1]
                step = np.abs(command - previous)
                limit = MAX_COMMAND_SPEED * dt
                if not (np.isfinite(limit) and limit > 0 and np.all(step <= limit)):
                    raise RuntimeError(f'Command step {np.max(step):.5f} deg exceeds '
                                       f'the permitted {limit:.5f} deg at {tick:.3f}s')
            for arm in (0, 1):
                check_deadline(deadline, wake, tick, f'before arm {arm}')
                check(robot.runtime_set_joint_pos_cmd(arm, command[arm].tolist()),
                      f'arm {arm} position command')
                if trace is not None:
                    trace.data['sent_s'][index, arm] = time.monotonic()
            check_deadline(deadline, wake, tick, 'after arm 1')
            if index and index % 1500 == 0:
                print(f'Elapsed {tick:.1f} s, peak error vs last sent {peak_error:.3f} deg', flush=True)
        # Require steady final feedback before leaving position mode.
        settled = 0
        for _ in range(200):
            time.sleep(.01)
            if operator_stop():
                raise RuntimeError('Operator stopped replay')
            rt = feedback(robot, serial, fresh_by=time.monotonic() + DEADLINE_S)
            serial = rt['frame_serial']
            actual = guard(rt, modes, commands[-1], TRACK_TOL)
            speed = np.array([a['fb']['fb_vel'] for a in rt['arms']])
            if np.max(np.abs(actual - commands[-1])) < .2 and np.max(np.abs(speed)) < .5:
                settled += 1
                if settled == 10:
                    break
            else:
                settled = 0
        else:
            raise RuntimeError('Final position did not settle')
        for arm in (0, 1):
            check(robot.switch_to_idle(arm, 2000), 'return to idle')
        print(f'Both arms returned to idle. Peak error vs last sent {peak_error:.3f} deg.')
    except BaseException as error:
        stop_mask = robot.emergency_stop(ARMS)
        print(f'Replay aborted: {error}. Stop request mask {stop_mask:#x}. '
              'Verify physical stop immediately.', file=sys.stderr, flush=True)
        if stop_mask != ARMS:
            print('SDK stop request failed. Use the hardware emergency stop.', file=sys.stderr)
        time.sleep(.1)
        raise


def check_ports():
    ports = subprocess.check_output(['ss', '-H', '-uln'], text=True)
    if re.search(r':372[1-7]\b', ports):
        raise RuntimeError('SDK port in use. Do not take control.')


def read_internal(robot, check_frame):
    """临时选择空闲诊断通道，退出时恢复原设置。"""
    first = list(robot.get_rt_dict()['system_user_fbk']['types'])
    if 0 not in first:
        raise RuntimeError('No free diagnostic channel')
    channel = max(i for i, t in enumerate(first) if not t)
    serial = None
    values = []
    try:
        for code in (102, 202):
            check(robot.system_set_user_fbk_type(channel, code), 'select diagnostic feedback')
            samples = []
            for _ in range(3):
                time.sleep(.08)
                rt = robot.get_rt_dict()
                fb = rt['system_user_fbk']
                if rt['frame_serial'] == serial or fb['types'][channel] != code:
                    raise RuntimeError('Stale or missing diagnostic feedback')
                serial = rt['frame_serial']
                check_frame(feedback(robot))
                samples.append(fb['chn'][channel][:7])
            if not np.all(np.array(samples) == samples[0]):
                raise RuntimeError('Unstable payload signal')
            values.append(samples[0])
    finally:
        check(robot.system_set_user_fbk_type(channel, 0), 'restore diagnostic channel')
        time.sleep(.08)
        if robot.get_rt_dict()['system_user_fbk']['types'] != first:
            raise RuntimeError('Feedback channels were not restored')
    return np.array(values)


def verify_idle_payload(robot, expected, read_idle, check_frame):
    """在切换控制模式之前，比较静态参数、内部反馈及选定的负载。"""
    if expected is None:
        raise RuntimeError('缺少负载参数。')
    before = read_idle()
    internal = read_internal(robot, check_frame)
    after = read_idle()
    if not stable_payload(before, after):
        raise RuntimeError('Tool feedback missing or changing. Motors not enabled.')
    require_payload(expected, after, internal)
    last = feedback(robot)
    check_frame(last)
    return last['frame_serial']


def arm_payload_check(robot, start, expected):
    def read_idle():
        preflight(robot, start)
        return np.array([arm['set']['tool_dyna'] for arm in robot.get_sg_dict()['arms']])

    def check_frame(rt):
        guard(rt, [IDLE, IDLE], start, START_TOL, stationary=True)

    return verify_idle_payload(robot, expected, read_idle, check_frame)


def connected_run(ip, execute, poses, joints, ticks, commands, seeds=SEEDS, operation='REPLAY 000', *, expected=None):
    if execute:
        require_rs00_plan()
    if expected is None:
        expected = default_payload()
    check_ports()
    trace = None
    robot = GentoRobot(precision=6)
    print(f'Requesting SDK controller ownership at {ip}', flush=True)
    linked = False
    try:
        rc = robot.link(*ip.packed)
        if rc < 0:
            raise RuntimeError(f'SDK link failed ({rc})')
        linked = True
        check_config(robot, poses, joints, seeds)
        arm_payload_check(robot, commands[0], expected)
        if not execute:
            print('Controller checks passed. No motion commands sent.')
            return
        directory = ROOT / 'runs'
        directory.mkdir(exist_ok=True)
        path = directory / f"{operation.replace(' ', '_')}_{time.time_ns()}.npz"
        path.touch(exist_ok=False)
        trace = Trace(commands)
        # Only elevate this thread after SDK communication threads are running.
        request_realtime()
        timing_check(robot, commands[0], count=3000)
        verify_realtime()
        print('请现场核对所选 RS00 与实际安装一致、两侧夹爪固定全开且空载，'
              '确认全程净空、底盘固定、硬件急停可用。')
        print(f'Both arms will move for {ticks[-1]:.2f} s. Enter or Ctrl+C requests a software stop.')
        if input(f'Type {operation} to start: ') != operation:
            print('Cancelled before enabling position mode.')
            return
        arm_payload_check(robot, commands[0], expected)
        verify_realtime()
        stream(robot, ticks, commands, trace)
        time.sleep(.25)
        arm_payload_check(robot, commands[-1], expected)
    finally:
        try:
            if linked:
                robot.unlink()
            robot.cleanup()
        finally:
            if trace is not None:
                # Keep RealtimeKit's reset-on-fork bit when dropping priority.
                flags = os.sched_getscheduler(0) & os.SCHED_RESET_ON_FORK
                try:
                    os.sched_setscheduler(0, os.SCHED_OTHER | flags, os.sched_param(0))
                except OSError as exc:
                    print(f'Could not restore scheduling before exit: {exc}', file=sys.stderr)
                if trace.size:
                    np.savez(path, rs00_expected=expected, **{k: v[:trace.size] for k, v in trace.data.items()})
                    print('Motion log', path)
                else:
                    path.unlink()
