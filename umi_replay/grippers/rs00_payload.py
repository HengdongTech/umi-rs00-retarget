"""Skye tool dynamics only. No mode switching, TCP, position or fault writes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from umi_replay.control import controller
from umi_replay.control.control_034 import ENTRY_TOL, check_ports
from umi_replay.grippers.replay_payload import bundled_profile, default_payload
from umi_replay.control.inspect_034 import IDLE, START_TOL, check_idle, guard
from umi_replay.planning.plan_034 import inputs
from umi_replay.kinematics.robot_description import require_rs00_plan
from umi_replay.control.skye import ROOT, GentoRobot, check

BASE = ROOT/'runs/rs00'
ROBOT = 'V3.0_M6SC-696-V4.0'
ADDRESS = (6,6,7,190)
VERSION = '00040701'
URDF_DIGEST = '7e867dc3e1cc9baa8cd89bb2b148c9fd23808e2b094daaf4015f6cadc980e223'
DIAGNOSTIC = [0,1,2,3,4,7,9]
ORDER = ['mass_kg','cx_mm','cy_mm','cz_mm','Ixx','Ixy','Ixz','Iyy','Iyz','Izz']


def save(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as fp:
        json.dump(data,fp,ensure_ascii=False,indent=2,allow_nan=False)
        fp.flush()
        os.fsync(fp.fileno())


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def fresh(r, start, serial=None, *, from_snapshot=False):
    rt = controller.feedback(r, serial)
    guard(rt, IDLE, start, ENTRY_TOL if from_snapshot else START_TOL,
          from_snapshot=from_snapshot)
    return rt['frame_serial']


def identify(r):
    if (r.get_controller_version()!=VERSION or r.get_sdk_version()!=VERSION or
        r.get_robot_type()!='GentoSkye' or [r.get_ctrl_obj_dof(g) for g in range(5)]!=[7,7,2,2,1]):
        raise RuntimeError('Unexpected hardware or SDK')
    rc, model = r.param_get_string('R.BASIC.SubName')
    check(rc,'submodel')
    if model!=ROBOT:
        raise RuntimeError('Unexpected Skye model')
    arms=[]
    for a in (0,1):
        rc, t=r.param_get_int(f'R.A{a}.BASIC.Type')
        check(rc,'arm type')
        if t != 1017:
            raise RuntimeError(f'Arm {a} type {t}')
        props={'type':t}
        for field, target in [('A',0.),('Alpha',90.),('D',95.),('Theta',90.)]:
            key=f'R.A{a}.FLANGE.{field}'
            rc, value=r.param_get_float(key)
            check(rc,key)
            if abs(value-target)>1.e-6 or not np.isfinite(value):
                raise RuntimeError(f'Unexpected {key} {value}')
            props[field]=value
        arms.append(props)
    return arms


def snapshot(r, start, *, from_snapshot=False):
    arms=identify(r)
    dyn=check_idle(r,start,from_snapshot=from_snapshot)
    sg0=r.get_sg_dict()
    internal=controller.read_internal(
        r, lambda rt: guard(rt, IDLE, start, ENTRY_TOL if from_snapshot else START_TOL,
                            from_snapshot=from_snapshot))
    latest=check_idle(r,start,from_snapshot=from_snapshot)
    sg1=r.get_sg_dict()
    kine=lambda sg: [a['set']['tool_kine'] for a in sg['arms']]
    if (not np.array_equal(dyn,latest) or kine(sg0)!=kine(sg1) or
            sg0['frame_serial']==sg1['frame_serial'] or not np.isfinite(internal).all()):
        raise RuntimeError('Unstable tool feedback')
    result=dict(utc=timestamp(), controller=ROBOT, sdk=VERSION, robot_ip='6.6.7.190',
                flange=arms, order=ORDER, inertia='kg m^2 about SDK flange origin',
                tool_dyna=dyn.tolist(), tool_kine=kine(sg1), internal=internal.tolist(),
                rt_serial=fresh(r,start,from_snapshot=from_snapshot), sg_serial=sg1['frame_serial'])
    print('ToolD', result['tool_dyna'], 'internal', result['internal'],
          'ToolK', result['tool_kine'], 'flanges', arms,flush=True)
    return result


def link():
    check_ports()
    r=GentoRobot(precision=12)
    if r.link(*ADDRESS)<0:
        r.cleanup()
        raise RuntimeError('Link failed')
    time.sleep(.25)
    return r


def model():
    # Keep Pinocchio and the Gento SDK in different processes.
    raw=subprocess.check_output([sys.executable, '-c',
        'import json; from umi_replay.kinematics import rs00_model; print(json.dumps(rs00_model.model_dynamics()))'],cwd=ROOT)
    config=json.loads(raw)
    if config['urdf_sha256']!=URDF_DIGEST or config['robot']!=ROBOT or config['mount']!='RS00':
        raise ValueError('Unexpected installed model')
    # 仅复算历史 RS00 模型。写入前另行核对当前 URDF。
    profile = bundled_profile()
    if profile['project_urdf_sha256'] != config['urdf_sha256'] or profile['order'] != ORDER:
        raise ValueError('历史 RS00 URDF 或负载字段顺序不匹配。')
    for side in ('left_tool', 'right_tool'):
        np.testing.assert_allclose(config[side], profile['full_model'][side], rtol=0., atol=1.e-8)
    return profile, default_payload()


def first_readback(target):
    # Only the observed intermediate state of this particular installation.
    intermediate=np.zeros_like(target)
    intermediate[0]=target[0]
    intermediate[0,8]=.000005789405
    return intermediate


def same(x,y):
    return np.shape(x)==np.shape(y) and np.allclose(x,y,atol=1.e-8,rtol=2.e-6)


def verify(saved, target, original_tcp):
    if not same(saved['tool_dyna'],target):
        raise RuntimeError('Static dynamics mismatch')
    if not same(saved['internal'],target[:,DIAGNOSTIC]):
        raise RuntimeError('Internal dynamics mismatch')
    if not np.array_equal(saved['tool_kine'],original_tcp):
        raise RuntimeError('Unexpected change to TCP')


def read_static(r):
    sg=r.get_sg_dict()
    return np.array([a['set']['tool_dyna'] for a in sg['arms']])


def submit(r, a, values, start, *, from_snapshot=False):
    previous=fresh(r,start,from_snapshot=from_snapshot)
    check(r.runtime_set_tool_d(a,values.tolist()),f'arm {a} ToolD')
    # A queue return code does not certify delivery. Require a stable echo.
    matched=0
    for _ in range(30):
        time.sleep(.03)
        previous=fresh(r,start,previous,from_snapshot=from_snapshot)
        matched=matched+1 if same(read_static(r)[a],values) else 0
        if matched==3:
            return
    raise RuntimeError(f'Arm {a} did not echo the expected dynamic parameters')


def apply_idle(r,start,old,target,folder):
    require_rs00_plan()
    original=np.array(old['tool_dyna'])
    tcp=old['tool_kine']
    if same(original,target):
        verify(old,target,tcp)
        print('Already configured. No write.')
        return
    recovering = same(original,first_readback(target))
    if recovering:
        verify(old,first_readback(target),np.zeros((2,6)))
    elif (np.any(original) or np.any(old['internal']) or np.any(tcp)):
        raise RuntimeError('Existing configuration differs from the zero-load snapshot. No overwrite.')
    expected=original.copy()
    rollback=np.zeros_like(original)
    touched=[]
    try:
        for a in (0,1):
            if not same(read_static(r),expected):
                raise RuntimeError('Concurrent dynamics change')
            touched.append(a)
            submit(r,a,target[a],start)
            expected[a]=target[a]
        actual=snapshot(r,start)
        save(folder/'after.json',actual)
        verify(actual,target,tcp)
    except BaseException:
        print('Configuration failed. Checking whether idle rollback is possible.',flush=True)
        # Never change a value owned by another writer or write while moving.
        time.sleep(.12)
        for a in reversed(touched):
            fresh(r,start)
            live=read_static(r)[a]
            if same(live,rollback[a]):
                continue
            if not (same(live,target[a]) or (recovering and same(live,original[a]))):
                raise RuntimeError(f'Unexpected arm {a} parameters; stopped before rollback')
            submit(r,a,rollback[a],start)
        restored=snapshot(r,start)
        save(folder/'restored.json',restored)
        verify(restored,rollback,tcp)
        print('Original settings confirmed.')
        raise
    print('ToolD verified on both arms. ToolK unchanged.',flush=True)


def inspect_034(target):
    """Compare the live idle robot to the planned start and configured model only."""
    from umi_replay.control import control_034 as trial

    if not sys.stdin.isatty():
        raise RuntimeError('Interactive terminal required for cancellation')
    q, ix, plan = trial.verified_commands()
    trial.assert_plan(q)
    folder = BASE / f'inspect_034_{time.time_ns()}'
    print('Inspection folder', folder, flush=True)
    r = link()
    try:
        trial.configuration(r, q, ix, plan)
        for stage in ('before','after'):
            current = snapshot(r, q[0])
            save(folder / f'{stage}.json', current)
            verify(current, target, np.zeros((2,6)))
            trial.require_payload(target, np.array(current['tool_dyna']), np.array(current['internal']))
            trial.verify_entry(r, q[0], current['rt_serial'])
            if stage == 'before':
                controller.request_realtime()
                try:
                    peak = trial.idle_loop(r, q, count=3000)
                    controller.verify_realtime()
                finally:
                    trial.drop_priority()
    finally:
        try:
            r.unlink()
        finally:
            r.cleanup()
    save(folder / 'summary.json', dict(utc=timestamp(), episode='034',
         check='Idle feedback and model readback only', command_sha256=trial.COMMAND_HASH,
         samples=3000, peak_delay_ms=1000*peak, model_match=True,
         installation_calibration_verified=False, mode_requests=0, position_submissions=0))
    print('Idle checks complete. Model match only. No mode or position commands.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['backup','model','apply-idle','verify','inspect-034'])
    args=parser.parse_args()
    if args.operation == 'apply-idle':
        require_rs00_plan()
    if args.operation!='backup':
        config,target=model()
        print(json.dumps(config,ensure_ascii=False),flush=True)
        if args.operation=='model':
            return
        if args.operation=='inspect-034':
            return inspect_034(target)
    start=inputs()[0][0]
    r=link()
    try:
        saved=snapshot(r,start)
        folder=BASE/f'{args.operation}_{time.time_ns()}'
        path=folder/'before.json'
        save(path,saved)
        print('Backed up',path,flush=True)
        if args.operation=='apply-idle':
            save(folder/'model.json',config)
            apply_idle(r,start,saved,target,folder)
        elif args.operation=='verify':
            verify(saved,target,np.zeros((2,6)))
            print('Verified static and internal dynamics on fresh connection.')
    finally:
        r.unlink()
        r.cleanup()


if __name__=='__main__':
    main()
