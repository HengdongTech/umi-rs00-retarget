"""Offline packet and feedback rehearsal. No SDK link, position mode or motor commands."""
import csv
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from umi_replay.control import controller as ctrl
from umi_replay.control.inspect_034 import guard, verified_commands
from umi_replay.planning.plan_034 import DT, OUT, SCALE, TRACK, VMAX
from umi_replay.control.skye import ROOT

GROUPS = (0, 1, 3, 4)
WIDTH = (7, 7, 6, 2)
MASK = ctrl.ARMS | ctrl.FXObjMask.OBJ_BODY_FLAG | ctrl.FXObjMask.OBJ_LIFT_FLAG
MOVING = (ctrl.POSITION,)*4
VEL_GUARD = np.array([8., 8.] + [20.]*14)
NAMES = ['lift', 'pitch', 'yaw'] + [f'{s}{j+1}' for s in 'LR' for j in range(7)]


def pack(q):
    if q.shape != (17,) or not np.isfinite(q).all():
        raise ValueError('Invalid position vector')
    return (q[3:10].tolist(), q[10:17].tolist(), [*q[1:3], 0., 0., 0., 0.], [q[0], 0.])


class OfflineBus:
    """Capture simulated groups as floats, require all four before committing a tick."""
    def __init__(self, count, reject=None):
        self.reject = reject
        self.stop_mask = 0
        self.count = 0
        self.frames = np.full((count, 17), np.nan, dtype=np.float32)

    def collect(self, packets):
        decoded = []
        for gid, width, packet in zip(GROUPS, WIDTH, packets, strict=True):
            if self.reject == (self.count, gid):
                raise RuntimeError(f'Synthetic rejection at group {gid}')
            if len(packet) != width:
                raise ValueError('Incorrect slot count')
            decoded.append(packet)
        left, right, body, lift = decoded
        if any(body[2:]+lift[1:]):
            raise ValueError('Non-zero unused positions')
        self.frames[self.count] = lift[:1]+body[:2]+left+right
        self.count += 1


def frame(q, dq, index):
    def state(mode):
        return dict(cur=mode, cmd=mode, err=0)
    arms = [dict(state=state(ctrl.POSITION), fb=dict(fb_pos=q[j:j+7].tolist(),
                                                  fb_vel=dq[j:j+7].tolist())) for j in (3, 10)]
    return dict(frame_serial=index*10, pdo_state=[2,2,2], arms=arms,
                head=dict(state=state(ctrl.IDLE), fb_pos=[0.,0.]),
                body=dict(state=state(ctrl.POSITION), fb_pos=q[1:3].tolist(),
                          fb_vel=dq[1:3].tolist(), unused=[0.]*4),
                lift=dict(state=state(ctrl.POSITION), fb_pos=q[:1].tolist(), unused=[0.]))


def rehearse(bus, q, feedback):
    peak = np.zeros(17)
    try:
        if len(feedback) != len(q):
            raise ValueError('Missing feedback')
        for i, cmd in enumerate(q):
            prev = q[max(0,i-1)]
            if not np.all(abs(cmd-prev) <= VMAX*DT):
                raise RuntimeError('Excessive command step')
            dq = (feedback[i]-feedback[max(0,i-1)])/DT
            rt = frame(feedback[i], dq, i)
            actual, _ = guard(rt, MOVING, prev, TRACK, VEL_GUARD)
            if i >= 5 and abs(actual[0]-feedback[i-5,0]) > 20.*DT*5:
                raise RuntimeError('Lift overspeed')
            peak = np.maximum(peak, abs(actual-prev))
            bus.collect(pack(cmd))
        if not np.all(abs(feedback[-10:]-q[-1]) <= np.r_[.5, [.2]*16]):
            raise RuntimeError('Did not settle')
        np.testing.assert_array_equal(bus.frames, q.astype(np.float32))
    except BaseException:
        bus.stop_mask = MASK
        raise
    return peak


def simulated_lags():
    path = ROOT/'runs/REPLAY_000_1798192076793522894.csv'
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if [row['joint'] for row in rows] != NAMES[3:]:
        raise ValueError('Invalid historical joint order')
    # No lift or waist telemetry from 000. The following 3 delays are assumed.
    return np.array([150., 120., 120.] + [float(r['effective_lag_ms']) for r in rows])


def delayed(q, ms):
    times = np.arange(len(q))*DT
    return np.column_stack([np.interp(times - shift/1000., times, joint)
                            for shift, joint in zip(ms, q.T, strict=True)])


def main():
    q, ix, _ = verified_commands()
    wire = q.astype(np.float32).astype(float)
    est = simulated_lags()
    mixed = delayed(wire, est)
    rows = []
    for name, delays, fb in (('estimated_arms_assumed_torso', est, mixed),
                             ('assumed_all_150ms', np.full(17, 150.), delayed(wire, [150.]*17))):
        bus = OfflineBus(len(q))
        peak = rehearse(bus, q, fb)
        print('OFFLINE', name, bus.count, 'ticks,', bus.count*4, 'group packets',
              'peak deviations', [peak[0], max(peak[1:3]), max(peak[3:])], flush=True)
        for j, joint in enumerate(NAMES):
            rows.append([name, joint, delays[j], 'mm' if j == 0 else 'deg', peak[j], TRACK[j]])
    with TemporaryDirectory() as temp:
        path = temp+'/mixed_delay_034.npz'
        np.savez(path, q_si=mixed/SCALE)
        subprocess.run([sys.executable, '-m', 'umi_replay.validation.verify_whole_body_mesh',
                        '--transition', '--dense', path], check=True)
    with (OUT/'simulation_034.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scenario','joint','modeled_lag_ms','unit','peak_error_vs_previous','trial_guard'])
        w.writerows(rows)
    print('Offline simulation only. No physical timing, load or stop was tested.')


if __name__ == '__main__':
    main()
