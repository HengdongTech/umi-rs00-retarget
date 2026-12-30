"""Offline low-speed command plan exclusively for the verified 000 to 034 path."""
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import maximum_filter1d, gaussian_filter1d

from umi_replay.control.skye import ROOT, TOOL, check, offline
from umi_replay.control.replay import check_limits
from umi_replay.grippers.replay_payload import default_payload, PROFILE_SHA256
from umi_replay.validation.verify_whole_body_sdk import read_limits, verify, sdk_fk

OUT = ROOT / 'prepared/whole_body'
DT = .010
SCALE = np.r_[1000., np.full(16, 180./np.pi)]
# All streams use [mm, degrees x 16]. These are trial limits, not manufacturer limits.
VMAX = np.array([9., 2.4, 2.4] + [4.5]*14)
AMAX = np.array([50., 15., 15.] + [30.]*14)
TRACK = np.array([2., .5, .5] + [.75]*14)
HOLD = 100


def frozen(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected input {path}')
    with np.load(BytesIO(data), allow_pickle=False) as src:
        return dict(src)


def inputs():
    raw = frozen(ROOT / 'gento-neck-replay-10/ep_034.npz',
                 '3e7f94a2fe26d9042d96d67a90cfa6c0611ab83681020be71ae6a62f0a8ab727')
    plan = frozen(OUT / 'ep_034.npz',
                  '2209d0b26372b86e26c33cccdadf044ca8fddfd2c511349ddd8e9cc76017bbb4')
    bridge = frozen(OUT / 'bridges/000_to_034.npz',
                    'f9d6203856f71f2864ee66ea63d8d5465b1fecdcf49bc0d062548c94b9c48284')['q_si']
    np.testing.assert_array_equal(bridge[1], plan['q_si'][0])
    np.testing.assert_array_equal(plan['poses_m'], np.concatenate(
        (raw['base_T_tcp_state_m'][:1], raw['base_T_tcp_action_m'])))
    np.testing.assert_array_equal(plan['recorded_opening_lr'], np.vstack(
        (raw['state20'][:1], raw['action20']))[:, [9, 19]])
    np.testing.assert_array_equal(plan['source_s'], np.r_[raw['state_time_s'][0], raw['action_target_time_s']])
    if plan['q_si'].shape != (282, 17) or bridge.shape != (2, 17):
        raise ValueError('Shape mismatch')
    return bridge*SCALE, plan


def time_path(q):
    # Each knot must occur on a command tick. Increase intervals around fast
    # segments until the refitted clamped spline meets both derivative caps.
    n = np.maximum(8., np.max(np.abs(np.diff(q, axis=0)) / (VMAX*DT), axis=1))
    n = np.ceil(1.08*gaussian_filter1d(maximum_filter1d(n, 3), .8))
    for _ in range(20):
        ix = np.r_[0, np.cumsum(n.astype(int))]
        s = CubicSpline(ix*DT, q, bc_type='clamped')
        # Acceleration is linear in each segment. Bound |v| at each start,
        # end and every interior zero of the linear acceleration.
        a = s(ix*DT, 2)
        v = s(ix*DT, 1)
        dt = (n*DT)[:, None]
        da = np.diff(a, axis=0)
        crit = np.clip(np.divide(-a[:-1], da, out=np.zeros_like(da), where=da != 0), 0., 1.)
        vc = v[:-1] + dt*crit*(a[:-1] + da*crit/2)
        vp = np.maximum.reduce((abs(v[:-1]), abs(v[1:]), abs(vc)))
        ap = np.maximum(abs(a[:-1]), abs(a[1:]))
        ratio = np.maximum((vp / VMAX).max(axis=1), np.sqrt((ap / AMAX).max(axis=1)))
        if ratio.max() <= .995:
            result = s(np.arange(ix[-1]+1)*DT)
            np.testing.assert_allclose(result[ix], q, atol=1e-9, rtol=0)
            result[ix] = q
            return result, ix
        n = np.ceil(n * np.maximum(1., maximum_filter1d(ratio, 3)*1.03))
    raise ValueError('Cannot meet speed/acceleration limits')


def build():
    bridge, plan = inputs()
    return timed_path(bridge, plan, np.minimum(VMAX, 3.5))


def timed_path(bridge, plan, cap):
    if not np.all((cap > 0.) & (cap <= VMAX)):
        raise ValueError('Invalid transition limits')
    np.testing.assert_array_equal(bridge[1], plan['q_si'][0]*SCALE)
    q, ix = time_path(plan['q_si'] * SCALE)
    delta = bridge[1] - bridge[0]
    steps = int(np.ceil(np.max(1.875 * abs(delta) / cap) / DT))
    u = (np.arange(steps+1) / steps)[:, None]
    transition = bridge[0] + delta * u**3 * (10 - 15*u + 6*u**2)
    cmds = np.vstack((transition[:-1], np.tile(q[0], (HOLD, 1)), q, np.tile(q[-1], (HOLD, 1))))
    ix += steps + HOLD
    np.testing.assert_array_equal(cmds[ix], plan['q_si'] * SCALE)
    # Verify finite differences also after rounding for the SDK float wire format.
    for values in (cmds, cmds.astype(np.float32).astype(float)):
        v = np.diff(values, axis=0, prepend=values[:1])/DT
        a = np.diff(v, axis=0, prepend=v[:1])/DT
        if not (np.all(abs(v) <= VMAX) and np.all(abs(a) <= AMAX)):
            raise ValueError(f'Command derivative violation {abs(v).max(0)}, {abs(a).max(0)}')
        limits, _ = read_limits()
        if not np.all((limits[:, 0] <= values) & (values <= limits[:, 1])):
            raise ValueError('Command outside SDK range')
        check_limits(*(x[:, 3:].reshape(-1, 2, 7) for x in (values, v, a)), speed_limit=4.5)
    lag = abs(cmds[14:]-cmds[:-14]).max(axis=0)
    if not np.all(lag < TRACK*.90):
        raise ValueError(f'150 ms lag scenario failed {lag}')
    print(f'Approach {steps*DT:.2f}s + hold {HOLD*DT:.2f}s, episode {(ix[-1]-ix[0])*DT:.2f}s, '
          f'final hold {HOLD*DT:.2f}s, total {(len(cmds)-1)*DT:.2f}s')
    print('Peak speed and 150 ms lag scenario [lift mm, waist deg, arms deg]')
    for x in (abs(v).max(0), lag):
        print(np.round([x[0], max(x[1:3]), max(x[3:])], 4))
    cmds.setflags(write=False)
    return cmds, ix, plan


def model_check(robot, cmds, ix, plan):
    for arm in (0, 1):
        check(robot.set_tool(arm, TOOL.tolist()), 'local RS00 transform')
    print(verify(robot, cmds[ix]/SCALE, plan['poses_m'], *read_limits()))
    # Verify the actual float wire format against the targets too.
    print(verify(robot, cmds[ix].astype(np.float32)/SCALE, plan['poses_m'], *read_limits()))


def validate_path(cmds, ix, plan, output):
    robot = offline()
    try:
        model_check(robot, cmds, ix, plan)
        tcp = sdk_fk(robot, cmds)
        speeds = np.linalg.norm(np.diff(tcp[:, :, :3, 3], axis=0), axis=-1) / DT
        print('Sampled peak TCP speed m/s', speeds.max(axis=0))
        if not np.all(speeds < .20):
            raise ValueError('Excessive TCP speed')
    finally:
        robot.cleanup()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / output.name
        np.savez(path, q_si=cmds.astype(np.float32)/SCALE)
        subprocess.run([sys.executable, '-m', 'umi_replay.validation.verify_whole_body_mesh',
                        '--transition', '--dense', str(path)], check=True)
    np.savez_compressed(output, rs00_expected=default_payload(), rs00_profile_sha256=PROFILE_SHA256,
                        command_mm_deg=cmds, knot_indices=ix,
                        recorded_opening_lr=plan['recorded_opening_lr'], source_s=plan['source_s'],
                        time_s=np.arange(len(cmds))*DT)
    print('Checked command SHA256', hashlib.sha256(cmds.tobytes()).hexdigest())
    return cmds, ix, plan


def validate():
    return validate_path(*build(), OUT/'timed_034.npz')


if __name__ == '__main__':
    validate()
