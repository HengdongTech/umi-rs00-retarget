"""Guarded Skye 034 controller. Defaults to offline plan checks with no SDK link."""
import argparse
from contextlib import nullcontext
from umi_replay.grippers import hands_034 as grip
import hashlib
import json
import select
import signal
import sys
import time

import numpy as np

from umi_replay.control import controller as ctrl
from umi_replay.planning import corrected_034 as revision
from umi_replay.planning import repeat_034 as repeat
from umi_replay.planning import snapshot_034 as snapshot
from umi_replay.grippers.replay_payload import (reference, validate_reference, add_payload_argument, selected_payload,
                            default_payload)
from umi_replay.control.controller import check_ports, require_payload
from umi_replay.control.inspect_034 import (configuration, check_idle, IDLE, START_TOL, STILL_SPEED, SPEED_AXES, guard,
                         verified_commands, drop_priority, COMMAND_HASH)
from umi_replay.planning.plan_034 import DT, VMAX, TRACK
from umi_replay.kinematics.robot_description import (require_rs00_plan, require_v2_034_model,
                               verify_v2_034_meshes, V2_034_MODEL_SHA256)
from umi_replay.validation.simulate_034 import GROUPS, MASK, MOVING, VEL_GUARD, WIDTH, pack, NAMES
from umi_replay.control.skye import GentoRobot, ROOT, check
from umi_replay.diagnostics.switch_trace_034 import SwitchTrace

# Same hardware and physical mounting as the checked Skye path. No tool writes.
END_TOL = np.array([.25] + [.1]*2 + [.2]*14)
ENTRY_TOL = np.minimum(VMAX*DT, START_TOL)
CALLS = ('left arm', 'right arm', 'waist', 'lift')
# Raw cur values from FXCommon.h, before the SDK maps transitions to a single enum.
TRANS_TO_POSITION, TRANS_TO_IDLE = 101, 109
SWITCH_TIMEOUT_S = 2.
CSP_READY_S = .250  # L1Robot.cpp waits this long *after* reaching POSITION.
CONFIRM_S = 3*DT

# Keep the entry check independent of idle and trajectory checks. The observed
# L2 sample has no measured recovery time, so retain the existing limit.
LEFT_ENTRY_SPEED = STILL_SPEED.copy()
LEFT_ENTRY_SPEED.setflags(write=False)


def switch_speed_profile(idx, enable, pair):
    """Use the actual state of this sample, including overlapping SDK copies."""
    if enable and idx == 0 and pair == (TRANS_TO_POSITION, ctrl.POSITION):
        return '左臂切入位置模式', LEFT_ENTRY_SPEED
    return '静止检查', STILL_SPEED


def selected_plan_hash(from_snapshot, corrected, from_end):
    if from_end:
        return repeat.HASH
    if corrected:
        return revision.HASH
    return snapshot.HASH if from_snapshot else COMMAND_HASH


def assert_plan(q, *, from_snapshot=False, corrected=False, from_end=False):
    if from_end and not corrected:
        raise ValueError('末帧起步仅适用于第 034 集换轴修正版。')
    if corrected:
        if not from_snapshot:
            raise ValueError('换轴修正版必须使用已验证的固定起点和头部姿态。')
        (repeat if from_end else revision).assert_path(q)
    elif from_snapshot:
        snapshot.assert_path(q)
    elif (q.shape != (17528, 17) or q.flags.writeable or
            hashlib.sha256(q.tobytes()).hexdigest() != COMMAND_HASH):
        raise ValueError('Only the checked immutable 034 path is allowed')
    if GROUPS != (0, 1, 3, 4) or MASK != 0x1b or DT != .01:
        raise RuntimeError('Unexpected group layout or command period')


def check_v2_binding(q, expected, *, from_snapshot=False, corrected=False, from_end=False):
    # Only the immutable, collision-checked RS00 stream and bundled tool profile.
    assert_plan(q, from_snapshot=from_snapshot, corrected=corrected, from_end=from_end)
    require_v2_034_model()
    if not np.array_equal(expected, default_payload()):
        raise RuntimeError('v2.0 第 034 集要求已核对的全开空载 RS00 参数。')
    if not from_snapshot and hashlib.sha256(q.astype('<f4').tobytes()).hexdigest() != (
            'ec2ac580a2059e7e892075f69ead1192e2f7794742008055cfdcf938e355c955'):
        raise RuntimeError('下发精度的轨迹与网格检查结果不一致。')


def check_tool_frames(robot):
    # The FK uses a local tool. An additional controller-side TCP would be unexpected.
    settings = [arm['set'] for arm in robot.get_sg_dict()['arms']]
    if not np.array_equal([s['tool_kine'] for s in settings], np.zeros((2, 6))):
        raise RuntimeError('控制器 ToolK 与已核对的零偏置不同。请核对腕部安装和工具坐标。')


def report_start(robot, pose, expected, *, from_snapshot=False, diagnose=False, corrected=False, from_end=False):
    """Log the initial readings even when the starting pose prevents the idle trial."""
    rt = ctrl.feedback(robot)
    arms = rt['arms']
    actual = np.array([*rt['lift']['fb_pos'], *rt['body']['fb_pos'],
                       *(x for a in arms for x in a['fb']['fb_pos'])])
    head = np.asarray(rt['head']['fb_pos'])
    settings = [arm['set'] for arm in robot.get_sg_dict()['arms']]
    static = np.asarray([s['tool_dyna'] for s in settings])
    if actual.shape != (17,) or head.shape != (2,) or static.shape != (2,10):
        raise RuntimeError('起点或两侧工具反馈数据不完整。')
    bad = np.flatnonzero(~(abs(actual-pose) <= ENTRY_TOL))
    report = dict(model_sha256=V2_034_MODEL_SHA256,
                  plan_sha256=selected_plan_hash(from_snapshot, corrected, from_end),
                  head_target_deg=snapshot.HEAD_DEG if from_snapshot else (0., 0.),
                  head_tolerance_deg=snapshot.HEAD_TOL if from_snapshot else .1,
                  frame=rt['frame_serial'], axes=NAMES, units=['mm']+['deg']*16,
                  measured=actual.tolist(), required_start=pose.tolist(),
                  tolerance=ENTRY_TOL.tolist(), head_deg=head.tolist(),
                  states=[g['state'] for g in (*arms, rt['body'], rt['lift'], rt['head'])],
                  tool_kine=[s['tool_kine'] for s in settings], tool_dyna=static.tolist(),
                  nominal_tool_dyna=expected.tolist())
    folder = ROOT/'runs'/'rs00'
    folder.mkdir(exist_ok=True, parents=True)
    path = folder/f'v2_start_034_{time.time_ns()}.json'
    with path.open('x') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print('第 034 集起点快照', path, flush=True)
    print('头部角度', head, '度。左右工具配置质量', static[:, 0], 'kg。')
    if any(state != dict(cur=0, cmd=0, err=0) for state in report['states']):
        for group, state in zip(('左臂','右臂','腰部','升降','头部'), report['states'], strict=True):
            print(f"{group} 当前状态 {state['cur']}，目标状态 {state['cmd']}，错误码 {state['err']}")
        print('控制器未全部处于无故障空闲状态。停止预检，不切换模式。')
    for i in bad:
        print(f'{NAMES[i]} 实际 {actual[i]:.5f}，要求 {pose[i]:.5f}，'
              f'差 {actual[i]-pose[i]:+.5f}，允许 ±{ENTRY_TOL[i]:g} {report["units"][i]}')
    mismatch = not np.allclose(static, expected, rtol=1e-5, atol=1e-6)
    if mismatch:
        print('控制器静态负载与 RS00 参考值不一致。程序不会写入负载。')
    if not len(bad):
        print('17 轴与所选过渡起点一致。')
    check_tool_frames(robot)
    try:
        guard(rt, IDLE, pose, ENTRY_TOL, from_snapshot=from_snapshot)
    except RuntimeError as error:
        issues = [str(error)]
        if len(bad):
            issues.append(f'过渡起点有 {len(bad)} 轴超差')
        if mismatch:
            issues.append('静态工具负载不匹配')
        raise RuntimeError('，'.join(issues)) from error
    if mismatch:
        if diagnose and from_snapshot:
            # A static echo alone cannot identify which load the controller uses.
            before = check_idle(robot, pose, from_snapshot=True)
            if not np.array_equal(before, static):
                raise RuntimeError('静态工具反馈有变化，取消内部诊断。')
            internal = ctrl.read_internal(
                robot, lambda rt: guard(rt, IDLE, pose, ENTRY_TOL, from_snapshot=True))
            after = check_idle(robot, pose, from_snapshot=True)
            if (not np.array_equal(before, after) or internal.shape != (2,7)
                    or not np.isfinite(internal).all()):
                raise RuntimeError('负载反馈有变化或无效。')
            check_tool_frames(robot)
            print('左右内部负载反馈（质量 kg、质心 mm、三个对角惯量 kg·m²）', internal)
            consistent = np.allclose(static[:, [0,1,2,3,4,7,9]], internal, rtol=1e-5, atol=1e-6)
            if consistent:
                print('控制器静态和内部反馈的 7 项读数一致。请核对控制器实际加载的 ToolD。')
            else:
                print('控制器静态和内部负载反馈不一致。请停机检查配置下发和通信状态。')
            print('Apex 的配置版本不能确认控制器已收到参数。重复预检不会同步负载。')
            with path.with_suffix('.diagnostic.json').open('x') as f:
                json.dump(dict(snapshot=path.name, internal=internal.tolist(),
                               static_matches_internal=bool(consistent)),
                          f, ensure_ascii=False, indent=2, allow_nan=False)
        raise RuntimeError('请核对两侧实际安装与控制器负载配置。')


def read_internal(robot, start):
    return ctrl.read_internal(robot, lambda rt: guard(rt, IDLE, start, START_TOL))


class Log:
    def __init__(self, q, *, from_snapshot=False, corrected=False, from_end=False):
        self.n = 0
        self.hands = None
        self.from_snapshot = from_snapshot
        self.corrected = corrected
        self.from_end = from_end
        self.data = dict(target=q, actual=np.full_like(q, np.nan),
                         speed_deg_s=np.full((len(q),16), np.nan),
                         serial=np.zeros(len(q), np.int64), read_s=np.zeros(len(q)),
                         submitted_s=np.full((len(q),4), np.nan))
        self.stopped = None
        self.stop_reason = ''
        self.phase = 'before_enable'
        self.switch_frames = SwitchTrace(len(GROUPS), DT, SWITCH_TIMEOUT_S, CSP_READY_S, CONFIRM_S)
        self.switch_overlaps = []
        self.idle_overlaps = 0
        self.after_stop = []
        self.after_stop_error = ''

    def check_idle_overlap(self, rt):
        self.idle_overlaps += 1
        guard(rt, IDLE, self.data['target'][0], START_TOL, from_snapshot=self.from_snapshot)

    def record(self, i, rt, stamp, actual, speed):
        data = self.data
        data['actual'][i] = actual
        data['speed_deg_s'][i] = speed
        data['serial'][i] = rt['frame_serial']
        data['read_s'][i] = stamp
        self.n = i+1
        if i >= 5:
            dt = stamp - data['read_s'][i-5]
            if not 0 < dt <= .06 or abs(actual[0]-data['actual'][i-5,0]) > 20.*dt:
                raise RuntimeError('Lift rate or feedback interval out of bounds')

    def save(self, path, complete, expected):
        # Encode the copied frames after leaving the control loop. Position rows
        # retain their original meaning, even when a mode switch failed first.
        switches = np.asarray([
            json.dumps(dict(group_id=gid, enabling=enable, read_s=stamp, elapsed_s=elapsed,
                            feedback=rt), separators=(',', ':'), default=str)
            for gid, enable, stamp, elapsed, rt in self.switch_frames], dtype=str)
        np.savez(path, grippers=(self.hands is not None), rs00_expected=expected, complete=complete, group_order=GROUPS, stop_response=str(self.stopped),
                 switch_overlap_indices=np.asarray(self.switch_overlaps, dtype=np.int64),
                 after_stop_json=np.asarray([json.dumps(r,separators=(',', ':')) for r in self.after_stop],dtype=str),
                 after_stop_error=self.after_stop_error,
                 switch_frames_json=switches, last_phase=self.phase, stop_reason=self.stop_reason,
                 plan_sha256=selected_plan_hash(self.from_snapshot, self.corrected, self.from_end),
                 revision=repeat.REVISION if self.from_end else revision.REVISION if self.corrected else 'original',
                 head_target_deg=snapshot.HEAD_DEG if self.from_snapshot else (0.,0.),
                 **{k:v[:self.n] for k,v in self.data.items()})


def check_cancel():
    if ctrl.operator_stop():
        raise RuntimeError('Operator cancelled')


def read(robot, serial, deadline, on_change=None):
    check_cancel()
    rt = ctrl.feedback(robot, serial, fresh_by=deadline+ctrl.DEADLINE_S, on_change=on_change)
    if serial is not None and not 0 < ((rt['frame_serial']-serial) & 0xffffffff) < 0x80000000:
        raise RuntimeError('Non-advancing feedback counter')
    return rt


def verify_entry(robot, pose, serial, *, from_snapshot=False):
    deadline = time.monotonic()
    rt = read(robot, serial, deadline)
    guard(rt, IDLE, pose, ENTRY_TOL, from_snapshot=from_snapshot)
    check_cancel()
    ctrl.check_deadline(deadline, deadline, 0., 'entry')
    return rt['frame_serial']


def transition(robot, modes, idx, enable, pose, serial, *, from_snapshot=False, log=None):
    """Monitor the whole robot while one group changes mode. No position packets."""
    gid = GROUPS[idx]
    if log is not None:
        log.phase = ('enable ' if enable else 'idle ') + CALLS[idx]
    source, dest = (ctrl.IDLE, ctrl.POSITION) if enable else (ctrl.POSITION, ctrl.IDLE)
    if modes[idx] != source:
        raise RuntimeError(f'Wrong source mode for {CALLS[idx]}')
    changing = TRANS_TO_POSITION if enable else TRANS_TO_IDLE
    phases = ((source,source), (source,dest), (changing,dest), (dest,dest))
    phase = 0
    confirmed = None
    settle = CONFIRM_S + (CSP_READY_S if enable else 0.)

    def check_sample(rt, stamp, overlap):
        nonlocal phase
        if log is not None:
            if overlap:
                log.switch_overlaps.append(len(log.switch_frames))
            log.switch_frames.record(gid, enable, stamp, stamp-origin, rt)
        state = (*rt['arms'], rt['body'], rt['lift'])[idx]['state']
        pair = (state['cur'], state['cmd'])
        if pair not in phases[phase:]:
            raise RuntimeError(f'{CALLS[idx]} unexpected transition {state}')
        phase = phases.index(pair)
        expected = modes.copy()
        expected[idx] = phases[phase]
        stage, limits = switch_speed_profile(idx, enable, pair)
        try:
            guard(rt, expected, pose, ENTRY_TOL if enable else END_TOL, limits,
                  from_snapshot=from_snapshot)
        except RuntimeError as exc:
            raise RuntimeError(f'{stage}，{CALLS[idx]} 状态 {pair}，请求后 {(stamp-origin)*1000:.3f} ms，'
                               f'{exc}') from exc
        return pair

    def check_overlap(rt):
        check_sample(rt, time.monotonic(), True)

    # Caller checked cancellation just before the first request. After one
    # request even a failed SDK return may mean partial submission.
    if any(modes):
        check_cancel()
    origin = time.monotonic()
    if enable:
        check(robot.switch_to_position_mode(gid, 0, 10., 10.), 'position '+CALLS[idx])
    else:
        check(robot.switch_to_idle(gid, 0), 'idle '+CALLS[idx])
    ctrl.check_deadline(origin, origin, 0., 'switch '+CALLS[idx])
    tick_no = 0
    while True:
        tick_no += 1
        deadline = origin + tick_no*DT
        wake = ctrl.wait_tick(deadline)
        rt = read(robot, serial, deadline, check_overlap)
        stamp = time.monotonic()
        pair = check_sample(rt, stamp, False)
        serial = rt['frame_serial']
        if log is not None and log.hands is not None:
            log.hands.pulse(grip.PRIME if enable else len(log.data['target'])-1)
        ctrl.check_deadline(deadline, wake, tick_no*DT, 'feedback '+CALLS[idx])
        if confirmed is None:
            if stamp - origin > SWITCH_TIMEOUT_S:
                raise RuntimeError(f'{CALLS[idx]} switch timed out')
            if pair == (dest,dest):
                confirmed = stamp
        elif stamp - confirmed >= settle:
            modes[idx] = dest
            return serial


def tick(robot, log, i, serial, origin, *, shadow=False):
    q = log.data['target']
    at = i*DT
    deadline = origin + at
    wake = ctrl.wait_tick(deadline)
    rt = read(robot, serial, deadline, log.check_idle_overlap if shadow else None)
    stamp = time.monotonic()
    target = q[max(i-1, 0)]
    if shadow:
        actual, speed = guard(rt, IDLE, q[0], START_TOL, from_snapshot=log.from_snapshot)
    else:
        actual, speed = guard(rt, MOVING, target, TRACK if i else ENTRY_TOL, VEL_GUARD,
                              from_snapshot=log.from_snapshot)
    log.record(i, rt, stamp, actual, speed)
    if not np.all(abs(q[i]-target) <= VMAX*DT):
        raise RuntimeError('Command step out of bounds')
    if log.hands is not None:
        log.hands.pulse(grip.WATCH if shadow else i)
    packets = pack(q[i])
    for j, (gid, width, packet) in enumerate(zip(GROUPS, WIDTH, packets, strict=True)):
        if len(packet) != width:
            raise ValueError('Invalid SDK packet')
        check_cancel()
        ctrl.check_deadline(deadline, wake, at, CALLS[j])
        if not shadow:
            check(robot.runtime_set_joint_pos_cmd(gid, packet), 'position '+CALLS[j])
            log.data['submitted_s'][i,j] = time.monotonic()
    late = ctrl.check_deadline(deadline, wake, at, 'cycle end')
    return rt['frame_serial'], late


def idle_loop(robot, q, count=3000, *, from_snapshot=False, corrected=False, from_end=False, hands=None):
    assert_plan(q, from_snapshot=from_snapshot, corrected=corrected, from_end=from_end)
    log = Log(q, from_snapshot=from_snapshot, corrected=corrected, from_end=from_end)
    log.hands = hands
    if hands is not None:
        hands.wait_off()
    serial = None
    origin = time.monotonic()+DT
    peak = 0.
    for i in range(count):
        serial, late = tick(robot, log, i, serial, origin, shadow=True)
        peak = max(peak, late)
    if (np.ptp(log.data['actual'][:count,0]) > .05 or
            np.isfinite(log.data['submitted_s']).any()):
        raise RuntimeError('Idle check failed')
    print(f'Idle loop: {count} ticks, peak {peak*1000:.3f} ms, 0 position submissions', flush=True)
    print(f'空闲预检期间 SDK 相邻副本不同 {log.idle_overlaps} 次，均已额外核对。',flush=True)
    return peak


def prepare_hands(robot, log, serial):
    # Any failure here stops the USB tools. All body groups are still idle.
    hands = log.hands
    log.phase = 'gripper start'
    try:
        hands.wait_off()
        origin = time.monotonic()
        for n in range(1,901):
            deadline = origin + n*DT
            wake = ctrl.wait_tick(deadline)
            rt = read(robot,serial,deadline)
            serial = rt['frame_serial']
            guard(rt,IDLE,log.data['target'][0],ENTRY_TOL,from_snapshot=True)
            check_cancel()
            ctrl.check_deadline(deadline,wake,n*DT,'gripper prepare')
            ready = hands.pulse(grip.PRIME)
            ctrl.check_deadline(deadline,wake,n*DT,'gripper prepare end')
            if ready:
                check_cancel()
                return serial
        raise RuntimeError('夹爪准备超时，未切换机身模式')
    except BaseException as error:
        hands.request_stop()
        log.stop_reason = str(error)
        raise


def observe_after_stop(robot, log):
    """Use the original post-stop wait only. Never delay either stop request.

    These samples reflect a stop in progress, not an uninterrupted enable.
    Read the SDK memory directly. Never issue a new query on a failing link.
    """
    end = time.monotonic()+.1
    try:
        raw = getattr(robot,'rt',None)
        if isinstance(raw,ctrl.ROBOT_RT):
            previous = None
            while time.monotonic() < end and len(log.after_stop) < 256:
                data = bytes(raw)
                if data == bytes(raw):
                    frame = ctrl.ROBOT_RT.from_buffer_copy(data).m_RT_FrameSerial
                    if frame != previous:
                        log.after_stop.append(dict(read_s=time.monotonic(),
                                                   feedback=ctrl.motion_feedback(data,torques=True)))
                        previous = frame
                time.sleep(.0004)
    except Exception as err:
        log.after_stop_error = str(err)
    time.sleep(max(0.,end-time.monotonic()))


def _run_stream(robot, log, expected, *, rs00_v2=False):
    q = log.data['target']
    measured = log.from_snapshot
    if log.hands is not None and not (rs00_v2 and log.corrected and log.from_end and measured):
        raise ValueError('双爪模式只支持换轴修正版末帧起步')
    if measured and not rs00_v2:
        raise ValueError('快照过渡仅适用于 Skye v2.0 + RS00。')
    assert_plan(q, from_snapshot=measured, corrected=log.corrected, from_end=log.from_end)
    # A valid command hash and matching payload do not identify the active URDF.
    if rs00_v2:
        check_v2_binding(q, expected, from_snapshot=measured, corrected=log.corrected, from_end=log.from_end)
        check_tool_frames(robot)
        if not log.corrected:
            raise RuntimeError('原导出夹爪方向有误，禁止使能旧版第 034 集。')
    else:
        require_rs00_plan()
    previous = payload_check(robot, q, expected, from_snapshot=measured)
    if rs00_v2:
        check_tool_frames(robot)
    ctrl.verify_realtime()
    modes = list(IDLE)
    serial = verify_entry(robot, q[0], previous, from_snapshot=measured)
    if log.hands is not None:
        serial = prepare_hands(robot,log,serial)
    try:
        for k in range(4):
            serial = transition(robot, modes, k, True, q[0], serial, from_snapshot=measured, log=log)
        log.phase = 'trajectory'
        origin = time.monotonic()+DT
        for i in range(len(q)):
            serial, _ = tick(robot, log, i, serial, origin)
        # Fully stopped at the final pose for the last 100 ms of a 1 s hold.
        data = log.data
        if (not np.all(abs(data['actual'][-10:]-q[-1]) <= END_TOL) or
                not np.all(abs(data['speed_deg_s'][-10:]) < .5) or
                np.ptp(data['actual'][-10:,0]) > .05):
            raise RuntimeError('Final hold not settled')
        for k in reversed(range(4)):
            serial = transition(robot, modes, k, False, q[-1], serial, from_snapshot=measured, log=log)
        log.phase = 'idle'
    except BaseException as error:
        # The returned mask indicates request submission. It cannot confirm braking.
        try:
            log.stopped = robot.emergency_stop(MASK)
        finally:
            if log.hands is not None:
                log.hands.request_stop()
                print('已请求双爪独立停止，请立即核实夹爪状态。',file=sys.stderr,flush=True)
            log.stop_reason = f'{type(error).__name__} {error}'
            print(f'全身回放中止。阶段 {log.phase}，已记录 {log.n} 个轨迹周期。'
                  f'SDK 停止请求返回 {log.stopped}，预期 27。请立即确认实际停止，'
                  '如仍在动请使用硬件急停。', file=sys.stderr, flush=True)
            observe_after_stop(robot, log)
        raise
    if log.hands is not None:
        log.hands.finish()


def payload_check(robot, q, expected, *, from_snapshot=False):
    return ctrl.verify_idle_payload(
        robot, expected, lambda: check_idle(robot, q[0], from_snapshot=from_snapshot),
        lambda rt: guard(rt, IDLE, q[0], START_TOL, from_snapshot=from_snapshot))


def operator_start(*, grippers=False):
    if not sys.stdin.isatty() or ctrl.operator_stop():
        return False
    phrase = 'SKYE 034 RS00' if grippers else 'SKYE 034'
    print(f'仅限现场操作员。90 秒内输入 {phrase} 并回车启动，其他输入取消。', flush=True)
    if not select.select([sys.stdin], [], [], 90.)[0]:
        return False
    return sys.stdin.readline() == phrase+'\n' and not ctrl.operator_stop()


def connected(q, ix, plan, *, execute, expected, rs00_v2=False, from_snapshot=False, corrected=False, from_end=False, hands=None):
    if hands is not None and not (from_end and from_snapshot and corrected and rs00_v2):
        raise ValueError('双爪模式只支持修正版末帧起步')
    if from_snapshot and not rs00_v2:
        raise ValueError('快照过渡仅适用于 Skye v2.0 + RS00。')
    assert_plan(q, from_snapshot=from_snapshot, corrected=corrected, from_end=from_end)
    if rs00_v2:
        check_v2_binding(q, expected, from_snapshot=from_snapshot, corrected=corrected, from_end=from_end)
        verify_v2_034_meshes()
        if corrected:
            profile = repeat if from_end else revision
            profile.check_targets(ix, plan['poses_m'])
        elif execute:
            raise RuntimeError('原导出夹爪方向有误，禁止使能旧版第 034 集。')
        if not sys.stdout.isatty():
            raise RuntimeError('请在现场交互终端运行。')
    elif execute:
        require_rs00_plan()
    if not sys.stdin.isatty():
        raise RuntimeError('Interactive terminal required')
    if execute and expected is None:
        raise RuntimeError('缺少本次回放的负载参数')
    check_ports()
    robot = GentoRobot(precision=6)
    linked = realtime = complete = False
    log = None
    path = None
    try:
        if robot.link(6, 6, 7, 190) < 0:
            raise RuntimeError('Link failed')
        linked = True
        if rs00_v2:
            from umi_replay.grippers.rs00_payload import identify
            time.sleep(.25)
            identify(robot)
            report_start(robot, q[0], expected, from_snapshot=from_snapshot, diagnose=not execute,
                         corrected=corrected, from_end=from_end)
        configuration(robot, q, ix, plan)
        check_idle(robot, q[0], from_snapshot=from_snapshot)
        ctrl.request_realtime()
        realtime = True
        print('开始 30 秒空闲预检。' + ('请等启动提示出现后再输入。' if execute else '本次不会使能。'), flush=True)
        idle_loop(robot, q, from_snapshot=from_snapshot, corrected=corrected, from_end=from_end, hands=hands)
        ctrl.verify_realtime()
        previous = payload_check(robot, q, expected, from_snapshot=from_snapshot)
        if rs00_v2:
            check_tool_frames(robot)
        verify_entry(robot, q[0], previous, from_snapshot=from_snapshot)
        if hands is not None:
            left,right = hands.wait_off()
            print(f'两侧夹爪均未使能，左开度 {left:.2%}，右开度 {right:.2%}。')
        l2 = SPEED_AXES.index('L2')
        print(f'空闲预检不覆盖使能瞬态。L2 静止限值为 ±{STILL_SPEED[l2]:g}°/s，'
              f'切入位置模式时为 ±{LEFT_ENTRY_SPEED[l2]:g}°/s，任一帧超限即中止。')
        if not execute:
            print('预检通过。未切换模式，未发送位置指令。')
            return
        path = ROOT/'runs'/f'WHOLE_034_{time.time_ns()}.npz'
        path.parent.mkdir(exist_ok=True)
        path.touch(exist_ok=False)
        log = Log(q, from_snapshot=from_snapshot, corrected=corrected, from_end=from_end)
        log.hands = hands
        if rs00_v2:
            print('Skye v2.0，千觉 RS00。请核对转接件、相机、安装方向及每侧 0.965 kg '
                  '标称负载的质心与惯量。确认升降与腰部已调试，头部保持预检姿态。')
        if corrected:
            if from_end:
                print('从修正版末帧起步，低速过渡 35.87 秒，停稳 1 秒，回放正片一次后保持 1 秒。')
            else:
                print('第 034 集换轴修正版，起点为 21:56 实测姿态。')
            print('请核对两腕与下图左栏 180° 一致。', profile.OUT/'mount_now.png')
            print('以底盘正前方视角核对镜头相对腕轴的位置。仅凭指尖朝下无法确认安装角。'
                  '任一侧不同或不确定，请取消。右夹爪最低约为底座坐标系 Z 712 mm，请核对桌面和线缆。')
        lo, hi = q[:,:3].min(0), q[:,:3].max(0)
        print(f'低速第 034 集，全程 {(len(q)-1)*DT:.2f} 秒。将控制双臂、腰部、升降。'
              f'升降约 {lo[0]:.1f} 至 {hi[0]:.1f} 毫米，腰部俯仰 {lo[1]:+.2f}° 至 {hi[1]:+.2f}°，'
              f'转动 {lo[2]:+.2f}° 至 {hi[2]:+.2f}°。\n'
              '请现场核对所选负载与实际安装一致、制动、底盘固定、全程净空和硬件急停。'
              '运动中回车或 Ctrl+C 请求停止。紧急情况请立即使用硬件急停。')
        if hands is not None:
            print('同步开合试跑，仅限空载无接触。两爪须已解除固定、周围无人员及物体。'
                  '确认后机身先保持空闲，双爪约 5 秒张开，到位后再开始全身回放。'
                  '右爪最小目标 6.62%。USB 夹爪不在机身 SDK 停止掩码内，须能独立急停。'
                  '沿用已核对的全开空载标称负载，开合时惯量有变化。')
        else:
            print('本次双爪须固定全开且空载，不发送夹爪指令。')
        if not operator_start(grippers=hands is not None):
            print('Cancelled before enabling')
            return
        print('已收到现场启动输入。复核反馈后进入低速运动。', flush=True)
        _run_stream(robot, log, expected, rs00_v2=rs00_v2)
        time.sleep(.25)
        payload_check(robot, q[-1:], expected, from_snapshot=from_snapshot)
        complete = True
        print('034 finished. All four groups idle. Drives checked.')
    finally:
        try:
            if linked:
                robot.unlink()
            robot.cleanup()
        finally:
            try:
                if realtime:
                    drop_priority()
            finally:
                if log is not None:
                    log.save(path, complete, expected)
                    print('Session log', path)


def interrupted(signum, frame):
    raise KeyboardInterrupt('Terminal closed or interrupted')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--rs00-v2', action='store_true', help='Skye v2.0 机身和两侧千觉 RS00，限第 034 集')
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument('--from-snapshot', action='store_true',
                       help='旧版 20:22 实测起点，仅供离线和空闲对照')
    paths.add_argument('--corrected', action='store_true',
                       help='第 034 集换轴修正版，使用 2026-12-29 21:56 的实测起点')
    parser.add_argument('--from-end', action='store_true',
                        help='从修正版的末帧起步，过渡到首帧后仅播放一次。要求 --rs00-v2 --corrected')
    parser.add_argument('--grippers', action='store_true',
                        help='仅限 --rs00-v2 --corrected --from-end 的 RS00 空载双爪随动')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--compare-controller', action='store_true',
                       help='仅离线比较 20:44 控制器存档与 RS00 模型的重力项，不连接设备')
    modes.add_argument('--inspect',action='store_true', help='live idle feedback, no actuation')
    modes.add_argument('--execute',action='store_true', help='operator-gated physical 034 trial')
    add_payload_argument(parser)
    args = parser.parse_args()
    if args.grippers and not args.from_end:
        parser.error('--grippers 要求同时指定 --rs00-v2 --corrected --from-end')
    if args.from_end and not (args.rs00_v2 and args.corrected):
        parser.error('--from-end 要求同时指定 --rs00-v2 --corrected')
    if args.compare_controller:
        if args.calibration or args.rs00_v2 or args.from_snapshot or args.corrected:
            parser.error('--compare-controller 仅独立运行，使用固定的第 034 集实测起点方案')
        # Keep Pinocchio and the native controller libraries in separate processes.
        import subprocess
        return subprocess.run([sys.executable, '-B', '-m', 'umi_replay.diagnostics.compare_034_payload']).returncode
    measured = args.from_snapshot or args.corrected
    if measured and not args.rs00_v2:
        parser.error('实测起点要求同时指定 --rs00-v2')
    if args.execute and not args.corrected:
        parser.error('原导出夹爪方向有误，已禁止旧轨迹使能。修正版请先用 --rs00-v2 --corrected --inspect。')
    expected = selected_payload(parser, args)
    if args.from_end:
        print('第 034 集换轴修正版，从上次修正版末帧起步。头部保持', snapshot.HEAD_DEG, '度。')
        q, ix, plan = repeat.build()
    elif args.corrected:
        print('第 034 集换轴修正版，使用 2026-12-29 21:56 实测起点。头部保持', snapshot.HEAD_DEG, '度。')
        q, ix, plan = revision.build()
    elif args.from_snapshot:
        print('使用 2026-12-29 20:22 实测起点。头部保持', snapshot.HEAD_DEG, '度，允许 ±0.01°。')
        q, ix, plan = snapshot.build()
    else:
        print('使用第 000 集历史终点作为过渡起点。头部保持零位。')
        q, ix, plan = verified_commands()
    assert_plan(q, from_snapshot=measured, corrected=args.corrected, from_end=args.from_end)
    if args.grippers:
        from umi_replay.grippers.openings_034 import schedule
        targets = schedule()
        print('双爪随动，左、右最小开度', targets.min(0), '。仅限现场空载测试。')
    if args.inspect or args.execute:
        try:
            if args.rs00_v2:
                for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGQUIT):
                    signal.signal(sig, interrupted)
                print('连接 SDK 并检查起点和负载。请保持终端打开，确认其他控制客户端已退出。', flush=True)
            if args.grippers:
                if not sys.stdin.isatty() or not sys.stdout.isatty():
                    raise RuntimeError('请在现场交互终端运行')
                check_ports()
            with (grip.session(args.execute) if args.grippers else nullcontext()) as hands:
                connected(q, ix, plan, execute=args.execute, expected=expected, hands=hands,
                          rs00_v2=args.rs00_v2, from_snapshot=measured, corrected=args.corrected,
                          from_end=args.from_end)
        except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
            print('BLOCKED:', error, file=sys.stderr)
            return 2
    else:
        if args.rs00_v2:
            check_v2_binding(q, expected, from_snapshot=measured, corrected=args.corrected, from_end=args.from_end)
            verify_v2_034_meshes()
            print('已核对 Skye v2.0、RS00、碰撞网格和第 034 集完整指令。')
        print('Checked fixed 17-axis plan offline. No SDK link.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
